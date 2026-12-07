"""Provere sa fiksiranim backendom; bez učitavanja modela i bez treninga."""

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from wrist_fracture.experiments.configuration import initial_plan, load_yaml, search_stage, augmentation_pairs
from wrist_fracture.experiments.evaluation import froc_curve, match_detections
from wrist_fracture.experiments.runner import ExperimentRunner, read_registry, validate_backend, without_albumentations


@unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'Ultralytics nije instaliran; koristi requirements-training.txt.')
class BackendTests(unittest.TestCase):
    def setUp(self):
        self.config_root = Path(__file__).resolve().parents[1] / 'configs/experiments'
        self.plan = initial_plan(self.config_root, 'synthetic')

    def test_all_search_parameters_and_disabled_albumentations(self):
        search = load_yaml(self.config_root / 'search.yaml')
        candidates = sum(self.plan.values(), [])
        for stage in ('D1', 'D2', 'D3', 'D4'):
            candidates += search_stage(stage, self.plan['A'][1], search)
        candidates += augmentation_pairs(self.plan['A'], search)
        for config in candidates:
            validate_backend(config['train'])
        from ultralytics.data.augment import Albumentations
        original = Albumentations.__init__
        with without_albumentations():
            transform = Albumentations()
            self.assertIsNone(transform.transform)
            self.assertEqual(transform.p, 0)
            labels = {'image': 'synthetic'}
            self.assertIs(transform(labels), labels)
        self.assertIs(Albumentations.__init__, original)

    def test_matching_and_froc_include_negative_images(self):
        records = [
            {'image': 'positive', 'projection': 'AP', 'truth': [[0, 0, 1, 1]],
             'boxes': [[0, 0, 1, 1], [0, 0, 1, 1]], 'scores': [.9, .8]},
            {'image': 'negative', 'projection': 'LAT', 'truth': [],
             'boxes': [[0, 0, .1, .1]], 'scores': [.7]},
        ]
        matches = match_detections(records)
        self.assertEqual(matches.kind.tolist(), ['TP', 'FP', 'FP'])
        curve = froc_curve(records, thresholds=[.5, .85, .95])
        self.assertEqual(curve.fp_per_image.tolist(), [1., 0., 0.])
        self.assertEqual(curve.sensitivity.tolist(), [1., 1., 0.])

    def test_runner_status_and_resume_dispatch_without_training(self):
        import ultralytics

        for failure, expected in [(RuntimeError('synthetic'), 'failed'), (KeyboardInterrupt(), 'interrupted')]:
            with self.subTest(status=expected), TemporaryDirectory() as temporary:
                root = Path(temporary)
                data = root / 'data.yaml'
                data.touch()
                runner = ExperimentRunner(root / 'runs', {'D100': data})
                config = self.plan['A'][0]
                fake_model = MagicMock()
                fake_model.train.side_effect = failure
                with patch.object(ultralytics, 'YOLO', return_value=fake_model), \
                     patch('torch.cuda.is_available', return_value=True), \
                     patch('torch.cuda.reset_peak_memory_stats'), \
                     patch('torch.cuda.max_memory_allocated', return_value=123), \
                     patch('wrist_fracture.experiments.runner.hardware_info', return_value={}), \
                     patch('wrist_fracture.experiments.runner.validate_dataset_binding'), \
                     patch('wrist_fracture.experiments.runner.without_albumentations', return_value=nullcontext()):
                    with self.assertRaises(type(failure)):
                        runner.run(config, execute=True)
                    state = read_registry(runner.root).iloc[0]
                    self.assertEqual(state.status, expected)
                    self.assertFalse((runner.root / '.runner.lock').exists())
                    self.assertNotIn('resume', fake_model.train.call_args.kwargs)
                    checkpoint = runner.root / config['id'] / 'train/weights/last.pt'
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint.touch()
                    with patch('wrist_fracture.experiments.runner.prepare_resume', return_value=checkpoint) as prepare:
                        with self.assertRaises(type(failure)):
                            runner.run(config, execute=True)
                        prepare.assert_called_once()
                    self.assertEqual(fake_model.train.call_args.kwargs['resume'], str(checkpoint))


if __name__ == '__main__':
    unittest.main()
