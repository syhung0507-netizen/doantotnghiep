"""Use synthetic camera frames only; never label or export real user images."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from label_pcb_scratch import ScratchStore, export_confirmed, read_csv, sha, write_csv


class ScratchChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.baseline = self.root/'baseline'
        self.baseline.mkdir()
        self.output = self.root/'exports'
        self.output.mkdir()
        self.labels = self.root/'draft/labels.csv'
        self.review = self.root/'review.csv'
        self.old, self.new = [], []
        for i in range(74):
            folder = self.root/'camera'/f'capture_{i:03}'
            folder.mkdir(parents=True)
            path = folder/f'PCB_20260101_120000_{i:06}.bmp'
            image = Image.new('L', (32, 24), i)
            image.save(path)
            pixel = hashlib.sha256(image.tobytes()).hexdigest()
            report = folder/'report.json'
            report.write_text(json.dumps(dict(source_path=str(path), snapshot=dict(
                width=32, height=24, frame_length=32*24, pixel_type=17301505,
                pixel_bytes_sha256=pixel))), encoding='utf-8')
            if i < 66:
                target = self.baseline/'images'/path.name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(path.read_bytes())
                self.old.append(dict(image_id=f'OLD_{i:02}', label='NO_SCRATCH',
                    label_basis='synthetic_test_only', source_path=str(path),
                    report_path=str(report), capture_id=folder.name, source_sha256=sha(path),
                    decoded_pixel_sha256=pixel, dataset_path=str(target.relative_to(self.baseline)),
                    dataset_sha256=sha(target)))
            else:
                self.new.append(dict(review_id=f'NEW_{i-65:02}', filename=path.name,
                    source_path=str(path), report_path=str(report), capture_id=folder.name,
                    file_sha256=sha(path), pixel_sha256=pixel,
                    physical_board_group='GROUP_A' if i < 72 else ('GROUP_B' if i == 72 else 'GROUP_C'),
                    group_status='USER_CONFIRMED'))
        write_csv(self.baseline/'labels.csv', self.old, list(self.old[0]))
        write_csv(self.review, self.new, list(self.new[0]))

    def store(self):
        store = ScratchStore(self.review, self.labels)
        self.addCleanup(store.close)
        return store

    def export(self, store):
        return export_confirmed(self.baseline, [dict(r) for r in store.rows],
            store.csv_path, store.last_hash, store.review, store.review_hash, self.output)

    def assign_test_labels(self, store):
        for i in range(8):
            store.assign(i, 'SCRATCH' if i < 3 else 'NO_SCRATCH')

    def test_draft_starts_blank_resumes_and_edits_without_dataset(self):
        store = self.store()
        self.assertTrue(all(not r['label'] for r in store.rows))
        store.assign(0, 'SCRATCH')
        store.close()
        again = self.store()
        self.assertEqual(again.rows[0]['label'], 'SCRATCH')
        again.assign(0, 'NO_SCRATCH')
        self.assertEqual(read_csv(self.labels)[0]['label'], 'NO_SCRATCH')
        self.assertEqual(list(self.output.iterdir()), [])

    def test_incomplete_draft_and_external_csv_change_cannot_export(self):
        store = self.store()
        with self.assertRaisesRegex(ValueError, '8 nhãn'):
            self.export(store)
        self.assign_test_labels(store)
        self.labels.write_bytes(self.labels.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError, 'CSV nhãn'):
            self.export(store)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_confirmed_export_has_74_images_groups_and_unchanged_inputs(self):
        store = self.store()
        self.assign_test_labels(store)
        baseline_hash = sha(self.baseline/'labels.csv')
        result = self.export(store)
        self.assertEqual(result['total_images'], 74)
        self.assertEqual(result['label_counts'], {'SCRATCH': 3, 'NO_SCRATCH': 71})
        self.assertEqual(result['new_physical_group_counts'], {'GROUP_A': 6, 'GROUP_B': 1, 'GROUP_C': 1})
        dataset = Path(result['dataset'])
        for row in read_csv(dataset/'labels.csv'):
            self.assertEqual(sha(dataset/row['dataset_path']), row['source_sha256'])
        self.assertEqual(sha(self.baseline/'labels.csv'), baseline_hash)

    def test_exact_duplicate_pixels_stop_before_new_dataset(self):
        entry = self.new[0]
        original = Path(self.old[0]['source_path'])
        Path(entry['source_path']).write_bytes(original.read_bytes())
        entry['file_sha256'] = sha(original)
        entry['pixel_sha256'] = self.old[0]['decoded_pixel_sha256']
        report_path = Path(entry['report_path'])
        report = json.loads(report_path.read_text(encoding='utf-8'))
        report['snapshot']['pixel_bytes_sha256'] = entry['pixel_sha256']
        report_path.write_text(json.dumps(report), encoding='utf-8')
        self.review.unlink()  # Own synthetic fixture only.
        write_csv(self.review, self.new, list(self.new[0]))
        store = self.store()
        self.assign_test_labels(store)
        with self.assertRaisesRegex(ValueError, 'trùng file/pixel'):
            self.export(store)
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
