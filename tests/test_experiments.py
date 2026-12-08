"""Sintetičke provere; nijedan test ne pokreće trening."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch
import yaml

from wrist_fracture.experiments.configuration import (
    augmentation_pairs, configuration_id, initial_plan, load_yaml, search_stage, select_best, transfer,
)
from wrist_fracture.experiments.datasets import dataset_identity, prepare_subsets, validate_dataset_binding
from wrist_fracture.experiments.environment import prepare_paths
from wrist_fracture.experiments.evaluation import freeze_selection, pareto_front, stratified_summary
from wrist_fracture.experiments.runner import ExperimentRunner, prepare_resume, read_registry, summarize_history

CONFIG_ROOT = Path(__file__).resolve().parents[1] / 'configs' / 'experiments'


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan = initial_plan(CONFIG_ROOT, 'synthetic-dataset')
        self.config = self.plan['A'][0]

    def fixture(self):
        rows = []
        for index in range(12):
            split = 'train' if index < 8 else ('val' if index < 10 else 'test')
            stem = f'image{index}'
            for folder, extension in [('images', 'png'), ('labels', 'txt')]:
                destination = self.root / 'dataset' / folder / split / f'{stem}.{extension}'
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b'')
            rows.append({'patient_id': str(index), 'filestem': stem, 'split': split,
                         'fracture_boxes': index % 2, 'png_sha256': str(index),
                         'projection': 1, 'source': 'old-machine'})
        manifest = pd.DataFrame(rows)
        manifest.to_csv(self.root / 'dataset' / 'manifest.csv', index=False)
        (self.root / 'dataset' / 'data.yaml').write_text('names: {0: fracture}')
        return manifest

    def test_plan_and_augmentation(self):
        self.assertEqual({name: len(configs) for name, configs in self.plan.items()}, {'A': 3, 'B': 9, 'C': 6})
        configs = sum(self.plan.values(), [])
        self.assertEqual(len({config['id'] for config in configs}), 18)
        for config in configs:
            self.assertEqual(config['train']['batch'], 32)
            self.assertEqual(config['train']['epochs'], 30)
            self.assertEqual(config['train']['patience'], 7)
            self.assertEqual(config['train']['mosaic'], 0)
        search = load_yaml(CONFIG_ROOT / 'search.yaml')
        best = self.plan['A'][1]
        self.assertEqual(len(search_stage('D1', best, search)), 6)
        self.assertEqual(len(search_stage('D2', best, search)), 6)
        updated = deepcopy(best)
        updated['train']['lr0'] = .005
        self.assertTrue(all(config['train']['lr0'] == .005 for config in search_stage('D3', updated, search)))
        self.assertEqual(len(transfer(best)), 2)
        pairs = augmentation_pairs([best], search)
        self.assertEqual(pairs[0]['id'], best['id'])
        self.assertEqual(pairs[1]['train']['degrees'], 10)
        self.assertEqual(pairs[1]['train']['cutmix'], 0)

    def test_new_budget_identity_and_inheritance(self):
        configs = sum(self.plan.values(), [])
        search = load_yaml(CONFIG_ROOT / 'search.yaml')
        for stage in ('D1', 'D2', 'D3', 'D4'):
            configs += search_stage(stage, self.plan['A'][1], search)
        configs += transfer(self.config)
        configs += augmentation_pairs(self.plan['A'], search)
        for config in configs:
            self.assertEqual(
                tuple(config['train'][key] for key in ('epochs', 'patience', 'batch', 'amp', 'workers')),
                (30, 7, 32, True, 2),
            )
            previous = deepcopy(config)
            previous['train'].update(epochs=100, patience=20, batch=16)
            self.assertNotEqual(config['id'], configuration_id(previous))
        self.assertEqual(self.config['train']['imgsz'], 640)
        runner = ExperimentRunner(self.root / 'runs', {})
        old = deepcopy(self.config)
        old['train'].update(epochs=100, patience=20, batch=16)
        old['id'] = configuration_id(old)
        old_dir = runner.register(old)
        runner._state(old_dir, {'id': old['id'], 'status': 'completed'})
        state = runner.run(self.config)
        self.assertEqual(state['status'], 'pending')
        self.assertNotEqual(old_dir, runner.root / self.config['id'])

    def test_subsets_nested_reproducible_portable(self):
        manifest = self.fixture()
        counts = {'D25': 2, 'D50': 4, 'D75': 6, 'D100': 8}
        first = prepare_subsets(self.root / 'dataset', self.root / 'first', counts=counts)
        second = prepare_subsets(self.root / 'dataset', self.root / 'second', counts=counts)
        previous, validation = set(), None
        for name, count in counts.items():
            config = yaml.safe_load(first[name].read_text())
            paths = set(Path(config['train']).read_text().splitlines())
            self.assertEqual(len(paths), count)
            self.assertTrue(previous <= paths)
            previous = paths
            validation_paths = Path(config['val']).read_text()
            self.assertTrue(validation is None or validation == validation_paths)
            validation = validation_paths
            alternate = yaml.safe_load(second[name].read_text())
            self.assertEqual(paths, set(Path(alternate['train']).read_text().splitlines()))
        self.assertEqual(dataset_identity(manifest), dataset_identity(manifest.assign(source='new-machine')))
        changed = manifest.copy()
        changed.loc[0, 'png_sha256'] = 'changed'
        self.assertNotEqual(dataset_identity(manifest), dataset_identity(changed))
        with self.assertRaises(ValueError):
            prepare_subsets(self.root / 'dataset', self.root / 'bad')

    def test_missing_paths_and_leakage(self):
        manifest = self.fixture()
        manifest.loc[8, 'patient_id'] = '0'
        manifest.to_csv(self.root / 'dataset' / 'manifest.csv', index=False)
        with self.assertRaises(ValueError):
            prepare_subsets(self.root / 'dataset', self.root / 'bad', counts={'D100': 8})
        with self.assertRaises(FileNotFoundError):
            prepare_paths(self.root / 'missing', self.root / 'out')

    def test_identity_does_not_depend_on_platform_newlines(self):
        manifest = self.fixture()
        with patch('os.linesep', '\r\n'):
            windows_identity = dataset_identity(manifest)
        with patch('os.linesep', '\n'):
            linux_identity = dataset_identity(manifest)
        self.assertEqual(windows_identity, linux_identity)

    def test_binding_rejects_changed_lists_and_annotations(self):
        manifest = self.fixture()
        root = self.root / 'dataset'
        configs = prepare_subsets(root, self.root / 'subsets', counts={'D100': 8})
        config = deepcopy(self.config)
        config['dataset_id'] = dataset_identity(manifest, root)
        validate_dataset_binding(configs['D100'], config)
        listing = self.root / 'subsets/D100_train.txt'
        original = listing.read_text()
        listing.write_text('different.png')
        with self.assertRaises(ValueError):
            validate_dataset_binding(configs['D100'], config)
        listing.write_text(original)
        label = root / 'labels/train/image0.txt'
        label.write_text('0 .5 .5 .2 .2')
        with self.assertRaises(ValueError):
            validate_dataset_binding(configs['D100'], config)

    def test_copy_and_missing_image(self):
        self.fixture()
        copied, output = prepare_paths(self.root / 'dataset', self.root / 'out',
                                       local_dataset=self.root / 'copied')
        self.assertTrue((copied / 'manifest.csv').is_file())
        self.assertTrue(output.is_dir())
        (copied / 'images/train/image0.png').unlink()
        with self.assertRaises(FileNotFoundError):
            prepare_subsets(copied, self.root / 'subsets', counts={'D100': 8})

    def test_merge_registry_prefers_completed_and_rejects_conflicts(self):
        from wrist_fracture.experiments.runner import merge_registries

        record = {'id': 'same', 'status': 'completed', 'updated': '2026-01-01',
                  'map50_95': .5, 'f1': .6, 'recall': .7}
        first, second = self.root / 'first.csv', self.root / 'second.csv'
        pd.DataFrame([record]).to_csv(first, index=False)
        pd.DataFrame([record | {'status': 'running', 'updated': '2026-01-02'}]).to_csv(second, index=False)
        merged = merge_registries([first, second], self.root / 'merged.csv')
        self.assertEqual(merged.iloc[0].status, 'completed')
        pd.DataFrame([record | {'map50_95': .9}]).to_csv(second, index=False)
        with self.assertRaises(ValueError):
            merge_registries([first, second], self.root / 'merged.csv')

    def test_dry_run_skip_and_tamper(self):
        runner = ExperimentRunner(self.root, {})
        state = runner.run(self.config)
        self.assertEqual(state['status'], 'pending')
        self.assertEqual(len(read_registry(self.root)), 1)
        state['status'] = 'completed'
        runner._state(self.root / self.config['id'], state)
        with patch.object(runner, '_execute', side_effect=AssertionError('Trening nije dozvoljen')):
            self.assertEqual(runner.run(self.config, execute=True)['status'], 'completed')
        changed = deepcopy(self.config)
        changed['train']['lr0'] = .1
        with self.assertRaises(ValueError):
            runner.run(changed)
        self.assertFalse((self.root / '.runner.lock').exists())

    def test_lock_and_selection(self):
        (self.root / '.runner.lock').touch()
        with self.assertRaises(RuntimeError):
            ExperimentRunner(self.root, {}).run(self.config)
        candidates = self.plan['A']
        records = [{'id': config['id'], 'status': 'completed', 'map50_95': .5,
                    'f1': .6 + index * .01, 'recall': .7} for index, config in enumerate(candidates)]
        self.assertEqual(select_best(candidates, pd.DataFrame(records))['id'], candidates[-1]['id'])
        records[-1]['status'] = 'failed'
        with self.assertRaises(ValueError):
            select_best(candidates, pd.DataFrame(records))
        selection = self.root / 'selection.json'
        freeze_selection(candidates, selection, 'Validacioni rezultati.')
        with self.assertRaises(FileExistsError):
            freeze_selection(candidates, selection, 'Drugi izbor.')

    def test_resume_validity_and_relocation(self):
        directory = self.root / 'train'
        (directory / 'weights').mkdir(parents=True)
        checkpoint = directory / 'weights' / 'last.pt'
        saved = {'epoch': 3, 'optimizer': {'state': {}, 'param_groups': []}, 'ema': torch.nn.Linear(1, 1),
                 'train_args': self.config['train'] | {'data': 'old/data.yaml'}}
        torch.save(saved, checkpoint)
        result = prepare_resume(checkpoint, self.config, self.root / 'new.yaml', directory)
        relocated = torch.load(result, weights_only=False)
        self.assertEqual(relocated['epoch'], 3)
        self.assertEqual(relocated['train_args']['data'], str(self.root / 'new.yaml'))
        self.assertEqual(torch.load(checkpoint, weights_only=False)['train_args']['data'], 'old/data.yaml')
        for key, old_value in [('epochs', 100), ('patience', 20), ('batch', 16)]:
            with self.subTest(mismatched_parameter=key):
                incompatible = deepcopy(saved)
                incompatible['train_args'][key] = old_value
                torch.save(incompatible, checkpoint)
                with self.assertRaisesRegex(ValueError, key):
                    prepare_resume(checkpoint, self.config, self.root / 'new.yaml', directory)
        finished = deepcopy(saved)
        finished['epoch'] = 29
        torch.save(finished, checkpoint)
        with self.assertRaises(ValueError):
            prepare_resume(checkpoint, self.config, self.root / 'new.yaml', directory)
        saved['optimizer'] = None
        torch.save(saved, checkpoint)
        with self.assertRaises(ValueError):
            prepare_resume(checkpoint, self.config, self.root / 'new.yaml', directory)
        checkpoint.write_bytes(b'corrupted')
        with self.assertRaises(Exception):
            prepare_resume(checkpoint, self.config, self.root / 'new.yaml', directory)

    def test_history_and_pareto(self):
        history = pd.DataFrame({'epoch': [1, 2], 'time': [10, 21],
                                'metrics/mAP50-95(B)': [.4, .3], 'metrics/mAP50(B)': [.7, .6],
                                'metrics/precision(B)': [.8, .5], 'metrics/recall(B)': [.6, .4],
                                'train/box_loss': [1., .9], 'val/box_loss': [1.1, 1.2]})
        history.to_csv(self.root / 'history.csv', index=False)
        summary = summarize_history(self.root / 'history.csv')
        self.assertEqual(summary['best_epoch'], 1)
        self.assertAlmostEqual(summary['f1'], 2 * .8 * .6 / 1.4)
        frame = pd.DataFrame({'map50_95': [.5, .4, .6], 'latency_ms': [10, 20, 15]})
        self.assertEqual(pareto_front(frame).index.tolist(), [0, 2])

    def test_projection_mapping(self):
        matches = pd.DataFrame({'projection': ['1', '2'], 'kind': ['TP', 'FN'], 'area': [.001, .1]})
        self.assertNotIn('view', stratified_summary(matches))
        with self.assertRaises(ValueError):
            stratified_summary(matches, projection_mapping={'1': 'AP'})


if __name__ == '__main__':
    unittest.main()
