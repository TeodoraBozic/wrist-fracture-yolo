"""Preparation invariants on synthetic images; no research data in unit tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from wrist_fracture.data.eda import AnnotationAudit
from wrist_fracture.data.image_eda import index_images, ImageStore
from wrist_fracture.data.preparation import (
    assert_no_leakage, clean_annotations, export_yolo, identical_source_links,
    patient_split, preparation_inventory, split_statistics, to_uint8, validate_dataset,
)


def box(stem='image0', line=1, **values):
    return dict(filestem=stem, member=f'{stem}.txt', line=line, class_id=3,
                class_name='fracture', cx=.5, cy=.5, width=.2, height=.3,
                area=.06, valid=True) | values


def audit_for(boxes, stems):
    return AnnotationAudit({0: 'text', 3: 'fracture'}, pd.DataFrame({
        'filestem': stems, 'parse_ok': True}), pd.DataFrame(boxes),
        pd.DataFrame(columns=['filestem', 'member', 'line', 'issue', 'raw']))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        raw = self.root / 'raw'
        raw.mkdir()
        for i in range(6):
            array = (np.arange(80).reshape(8, 10) * 700 + i * 300).astype(np.uint16)
            Image.fromarray(array).save(raw / f'image{i}.png')
        index, issues = index_images([raw])
        meta = pd.DataFrame({'filestem': [f'image{i}' for i in range(6)],
                             'patient_id': [f'{i:04}' for i in range(6)],
                             'projection': 1, 'age': 10})
        audit = audit_for([box(), box('image2'), box('image4')], list(meta.filestem))
        cleaned, _ = clean_annotations(audit)
        inventory = preparation_inventory(meta, audit, index, issues, cleaned)
        # Fixed synthetic split ensures both positive and negative images per set.
        inventory['split'] = ['train', 'train', 'val', 'val', 'test', 'test']
        inventory['leakage_group'] = inventory.patient_id
        return inventory, cleaned

    def test_full_range_conversion_is_monotonic_and_bounded(self):
        original = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        before = original.copy()
        converted = to_uint8(original)
        self.assertEqual(converted.dtype, np.uint8)
        self.assertEqual(converted.shape, original.shape)
        self.assertEqual((converted.min(), converted.max()), (0, 255))
        self.assertEqual(len(np.unique(converted)), 256)
        self.assertTrue((np.diff(converted.ravel().astype(int)) >= 0).all())
        self.assertLessEqual(np.abs(original.astype(int) - converted.astype(int) * 257).max(), 128)
        np.testing.assert_array_equal(before, original)
        for invalid in (original.astype(np.float64), original.astype(np.uint8), original[:, :, None]):
            with self.assertRaises(ValueError):
                to_uint8(invalid)

    def test_cleaning_filters_remaps_deduplicates_and_logs(self):
        audit = audit_for([box(), box(line=2), box('text', class_name='text', class_id=0),
                           box('bad', cx=float('nan')), box('outside', cx=0),
                           box('edge', cx=.0999999, height=.2)], ['image0'])
        cleaned, issues = clean_annotations(audit)
        self.assertEqual(set(cleaned.filestem), {'image0', 'edge'})
        self.assertEqual(set(cleaned.class_id), {0})
        self.assertEqual(issues.action.value_counts().to_dict(), {
            'removed_invalid': 2, 'corrected_within_1e-6': 1, 'removed_duplicate': 1})
        edge = cleaned.loc[cleaned.filestem.eq('edge')].iloc[0]
        self.assertGreaterEqual(edge.cx - edge.width / 2, 0)

    def test_split_is_order_independent_and_balances_image_status(self):
        rows = []
        for patient in range(200):
            for image in range(1 + patient % 6):
                rows.append({'filestem': f'{patient}_{image}', 'patient_id': f'{patient:04}',
                             'has_fracture': (patient + image) % 3 != 0, 'fracture_boxes': 1})
        frame = pd.DataFrame(rows)
        result = patient_split(frame)
        pd.testing.assert_frame_equal(result, patient_split(frame.sample(frac=1, random_state=2)))
        self.assertEqual(len(result), len(frame))
        self.assertEqual(result.groupby('patient_id').split.nunique().max(), 1)
        stats = split_statistics(result)
        self.assertLess(np.abs(stats.image_fraction.to_numpy() - [.7, .15, .15]).max(), .01)
        self.assertLess(np.abs(stats.positive_fraction - frame.has_fracture.mean()).max(), .02)

    def test_duplicate_sources_connect_patients_and_leakage_is_rejected(self):
        frame = pd.DataFrame({'filestem': list('abcdef'), 'patient_id': list('abcdef'),
                              'has_fracture': [True, False] * 3})
        links = pd.DataFrame({'patient_id': ['a', 'b'], 'source_sha256': ['same', 'same']})
        result = patient_split(frame, duplicate_links=links)
        self.assertEqual(result.set_index('patient_id').loc['a', 'split'],
                         result.set_index('patient_id').loc['b', 'split'])
        leaking = result.copy()
        leaking.loc[leaking.patient_id.eq('b'), 'split'] = 'test' if result.iloc[0].split != 'test' else 'val'
        with self.assertRaises(ValueError):
            assert_no_leakage(leaking)

    def test_zip_duplicate_candidates_require_matching_sha256(self):
        source = self.root / 'source.png'
        Image.fromarray(np.arange(12, dtype=np.uint16).reshape(3, 4)).save(source)
        other = self.root / 'other.png'
        Image.fromarray(np.full((3, 4), 12345, dtype=np.uint16)).save(other)
        archive = self.root / 'images_part1.zip'
        with ZipFile(archive, 'w') as target:
            target.write(source, 'a.png')
            target.write(source, 'b.png')
            target.write(other, 'c.png')
        index, _ = index_images([archive])
        index['patient_id'] = ['a', 'b', 'c']
        # Artificially force a CRC/size collision: SHA-256 must still reject c.
        index['crc'] = 1
        index['bytes'] = 100
        links = identical_source_links(index)
        self.assertEqual(set(links.filestem), {'a', 'b'})

    def test_pixel_hash_leakage_and_missing_splits_are_rejected(self):
        frame = pd.DataFrame({'filestem': list('abc'), 'patient_id': list('abc'),
                              'split': ['train', 'val', 'test'],
                              'pixel_sha256': ['identical', 'identical', 'different']})
        with self.assertRaisesRegex(ValueError, 'pixel_sha256'):
            assert_no_leakage(frame)
        with self.assertRaises(ValueError):
            assert_no_leakage(frame.drop(columns='pixel_sha256').iloc[:2])

    def test_inventory_rejects_unknown_labels_missing_patients_or_images(self):
        inventory, cleaned = self.fixture()
        index = inventory.drop(columns=['patient_id', 'projection', 'age', 'fracture_boxes',
                                        'has_fracture', 'split', 'leakage_group'])
        meta = inventory[['filestem', 'patient_id', 'projection', 'age']].copy()
        audit = audit_for(cleaned.to_dict('records'), list(meta.filestem))
        audit.files.loc[0, 'parse_ok'] = False
        with self.assertRaises(ValueError):
            preparation_inventory(meta, audit, index, pd.DataFrame(), cleaned)
        audit.files['parse_ok'] = True
        meta.loc[0, 'patient_id'] = None
        with self.assertRaises(ValueError):
            preparation_inventory(meta, audit, index, pd.DataFrame(), cleaned)
        meta.loc[0, 'patient_id'] = '0000'
        with self.assertRaises(ValueError):
            preparation_inventory(meta, audit, index.iloc[1:], pd.DataFrame(), cleaned)

    def test_export_resume_repair_and_independent_validation(self):
        inventory, cleaned = self.fixture()
        originals = {p: p.read_bytes() for p in (self.root / 'raw').glob('*.png')}
        destination = self.root / 'processed'
        manifest, report = export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        self.assertTrue(report['valid'])
        self.assertEqual((report['images'], report['boxes'], report['negative_images']), (6, 3, 3))
        config = yaml.safe_load((destination / 'data.yaml').read_text())
        self.assertEqual(config['names'], {0: 'fracture'})
        self.assertEqual(config['val'], 'images/val')
        self.assertEqual((destination / 'labels/train/image1.txt').read_bytes(), b'')
        with patch.object(ImageStore, 'decode', side_effect=AssertionError('Should resume')):
            repeated, _ = export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        pd.testing.assert_frame_equal(manifest, repeated)
        png = destination / 'images/train/image0.png'
        png.write_bytes(b'corrupt')
        with self.assertRaises(Exception):
            validate_dataset(destination, manifest, cleaned)
        repaired, _ = export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        self.assertEqual(manifest.png_sha256.tolist(), repaired.png_sha256.tolist())
        label = destination / 'labels/train/image0.txt'
        label.write_text('1 0.5 0.5 0.2 0.3\n')
        with self.assertRaises(ValueError):
            validate_dataset(destination, repaired, cleaned)
        export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        (destination / 'labels/train/extra.txt').write_text('')
        with self.assertRaises(ValueError):
            validate_dataset(destination, repaired, cleaned)
        for p, content in originals.items():
            self.assertEqual(p.read_bytes(), content)

    def test_export_refuses_foreign_output_recipe_changes_and_unsafe_paths(self):
        inventory, cleaned = self.fixture()
        destination = self.root / 'processed'
        destination.mkdir()
        (destination / 'unrelated.txt').write_text('keep')
        with self.assertRaises(ValueError):
            export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        self.assertEqual((destination / 'unrelated.txt').read_text(), 'keep')
        destination = self.root / 'owned'
        export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        with self.assertRaises(ValueError):
            export_yolo(inventory, cleaned, destination, source_fingerprints=[], seed=9)
        inventory.loc[0, 'filestem'] = '../escape'
        with self.assertRaises(ValueError):
            export_yolo(inventory, cleaned, self.root / 'unsafe', source_fingerprints=[])

    def test_parallel_and_single_worker_outputs_are_identical(self):
        inventory, cleaned = self.fixture()
        single, _ = export_yolo(inventory, cleaned, self.root / 'single',
                                source_fingerprints=[], workers=1)
        parallel, _ = export_yolo(inventory, cleaned, self.root / 'parallel',
                                  source_fingerprints=[], workers=4)
        pd.testing.assert_frame_equal(single, parallel)
        for path in (self.root / 'single/labels').rglob('*.txt'):
            counterpart = self.root / 'parallel/labels' / path.relative_to(self.root / 'single/labels')
            self.assertEqual(path.read_bytes(), counterpart.read_bytes())

    def test_interrupted_export_keeps_checkpoint_and_has_no_published_yaml(self):
        inventory, cleaned = self.fixture()
        destination = self.root / 'processed'
        real_decode = ImageStore.decode
        calls = []

        def interrupted(store, row):
            calls.append(row['filestem'])
            if len(calls) == 2:
                raise KeyboardInterrupt('test interruption')
            return real_decode(store, row)

        with patch.object(ImageStore, 'decode', new=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        self.assertTrue((destination / '.checkpoints/image0.json').is_file())
        self.assertFalse((destination / 'data.yaml').exists())
        self.assertFalse((destination / '.preparation.lock').exists())
        _, report = export_yolo(inventory, cleaned, destination, source_fingerprints=[])
        self.assertTrue(report['valid'])

    def test_identical_converted_pixels_across_splits_prevent_publication(self):
        inventory, cleaned = self.fixture()
        source = self.root / 'raw'
        (source / 'image2.png').write_bytes((source / 'image0.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Data leakage'):
            export_yolo(inventory, cleaned, self.root / 'processed', source_fingerprints=[])
        self.assertFalse((self.root / 'processed/data.yaml').exists())


if __name__ == '__main__':
    unittest.main()
