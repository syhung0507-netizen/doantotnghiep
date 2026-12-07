"""Camera-free checks: python -B -X utf8 src/test_bridge_without_orb_checks.py"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import test_bridge_without_orb as experiment


def roi_document(image_path, shape):
    ids = experiment.pair_scope()['required_roi_ids']
    boxes = [dict(id=i, x=20+(n % 8)*65, y=60+(n//8)*80, width=18, height=18)
             for n, i in enumerate(ids)]
    return dict(schema_version=1, operation=experiment.ROI_OPERATION,
                coordinate_space='experimental_pcb_crop_pixels', source_image=str(image_path.resolve()),
                image_width=shape[1], image_height=shape[0], origin='top_left', units='pixels',
                x_axis='right', y_axis='down', rois=boxes)


class ExperimentChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='pcb_crop_rois_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for owner, name in ((cv2, 'ORB_create'), (experiment.detector, 'technical_scope'),
                            (experiment.capture, 'validate_coordinate_reference')):
            guard = patch.object(owner, name, side_effect=AssertionError('No ORB/reference/old ROI loading'))
            guard.start()
            self.addCleanup(guard.stop)

    def save_input(self, image):
        path = self.root/'input.png'
        experiment.write_image(path, image)
        return path

    def blocked(self, path, mode='cropped', roi_path=None):
        with patch.object(experiment.detector, 'analyze_aligned_pair', side_effect=AssertionError('No solder ROIs, no analysis')):
            output, report = experiment.run(path, self.root/'results', mode, roi_path)
        self.assertEqual(report['executed_pair_count'], 0)
        self.assertEqual(report['pair_counts']['insufficient_data'], 29)
        self.assertFalse(report['reference_image_used'])
        self.assertFalse(report['old_roi_coordinates_used'])
        self.assertIsNone(report['automatic_quality_verdict'])
        self.assertTrue((output/'report.md').is_file())
        return output, report

    def test_no_roi_is_not_replaced_by_old_coordinates_even_at_old_size(self):
        _, report = self.blocked(self.save_input(np.zeros((2258, 2258, 3), np.uint8)))
        self.assertIn('SOLDER_ROIS_NOT_DEFINED', report['reason'])

    def test_no_outline_never_analyzes_background(self):
        output, report = self.blocked(self.save_input(np.zeros((600, 800, 3), np.uint8)), 'camera')
        self.assertIn('PCB_OUTLINE_NOT_FOUND', report['reason'])
        self.assertFalse((output/'pcb_crop.png').exists())

    def test_camera_crop_keeps_native_scale_without_reference_warp(self):
        image = np.full((600, 800, 3), 30, np.uint8)
        image[160:421, 200:561] = 180
        output, report = self.blocked(self.save_input(image), 'camera')
        self.assertTrue(report['outline_detection']['success'])
        board = experiment.read_image(output/'pcb_crop.png')
        self.assertLess(abs(board.shape[1]-361), 5)
        self.assertLess(abs(board.shape[0]-261), 5)
        self.assertFalse(report['detector_input_transform']['resized'])
        self.assertFalse(report['detector_input_transform']['perspective_warp_used'])

    def test_separate_crop_rois_run_exactly_retained_29_pairs(self):
        image = np.full((450, 600, 3), 30, np.uint8)
        path = self.root/'input.png'
        document = roi_document(path, image.shape)
        for box in document['rois']:
            x, y = box['x'], box['y']
            image[y:y+18, x:x+18] = 200
        self.save_input(image)
        jp = self.root/'crop_rois.json'
        experiment.detector.json_write(jp, document)
        analyze = experiment.detector.analyze_aligned_pair
        with patch.object(experiment.detector, 'analyze_aligned_pair', wraps=analyze) as spy:
            output, report = experiment.run(path, self.root/'results', 'cropped', jp)
        self.assertEqual(spy.call_count, 29)
        self.assertEqual(report['executed_pair_count'], 29)
        self.assertEqual(report['experimental_roi_count'], 31)
        self.assertEqual(report['excluded_roi_ids'], [30, 31, 32])
        self.assertEqual(report['context_only_roi_ids'], [33, 34])
        self.assertFalse(report['orb_registration']['performed'])
        self.assertTrue(all(not set(r['roi_ids']).intersection([30, 31, 32]) for r in report['pairs']))
        self.assertTrue(all(r['status'] == experiment.detector.pair_state(r['methods']) for r in report['pairs']))
        self.assertEqual(report['protocol']['optical_config'], experiment.detector.optical.CONFIG)
        saved = json.loads((output/'experiment_rois.json').read_text(encoding='utf-8'))
        self.assertEqual(Path(saved['source_image']), (output/'pcb_crop.png').resolve())
        experiment.validate_crop_rois(saved, output/'pcb_crop.png', image.shape, experiment.pair_scope()['required_roi_ids'])

    def test_same_dimensions_but_another_crop_is_rejected(self):
        path = self.save_input(np.zeros((450, 600, 3), np.uint8))
        document = roi_document(self.root/'another.png', (450, 600, 3))
        jp = self.root/'wrong.json'
        experiment.detector.json_write(jp, document)
        _, report = self.blocked(path, roi_path=jp)
        self.assertIn('ROI_SOURCE_MISMATCH', report['reason'])

    def test_incomplete_rois_stop_analysis(self):
        path = self.save_input(np.zeros((450, 600, 3), np.uint8))
        document = roi_document(path, (450, 600, 3))
        document['rois'].pop()
        jp = self.root/'missing.json'
        experiment.detector.json_write(jp, document)
        _, report = self.blocked(path, roi_path=jp)
        self.assertIn('SOLDER_ROIS_MISSING', report['reason'])

    def test_unreadable_roi_json_still_writes_failure_report(self):
        path = self.save_input(np.zeros((450, 600, 3), np.uint8))
        jp = self.root/'bad.json'
        jp.write_text('{invalid', encoding='utf-8')
        _, report = self.blocked(path, roi_path=jp)
        self.assertIn('EXPERIMENT_ROI_READ_ERROR', report['reason'])

    def test_coincident_roi_centers_stop_before_analysis(self):
        path = self.save_input(np.zeros((450, 600, 3), np.uint8))
        document = roi_document(path, (450, 600, 3))
        document['rois'][1].update(x=document['rois'][0]['x'], y=document['rois'][0]['y'])
        jp = self.root/'coincident.json'
        experiment.detector.json_write(jp, document)
        _, report = self.blocked(path, roi_path=jp)
        self.assertIn('ROI_PAIR_GEOMETRY_INVALID', report['reason'])

    def test_main_roi_schema_excluded_ids_and_invalid_boxes_rejected(self):
        path = self.root/'crop.png'
        for change in ('schema', 'excluded', 'bounds', 'duplicate'):
            document = roi_document(path, (450, 600, 3))
            if change == 'schema':
                document['coordinate_space'] = 'full_resolution_aligned_image'
            elif change == 'excluded':
                document['rois'][0]['id'] = 30
            elif change == 'bounds':
                document['rois'][0]['x'] = 599
            else:
                document['rois'][1]['id'] = document['rois'][0]['id']
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.validate_crop_rois(document, path, (450, 600, 3), experiment.pair_scope()['required_roi_ids'])

    def test_selection_maps_display_to_native_pixels(self):
        with patch.object(cv2, 'namedWindow'), patch.object(cv2, 'selectROI', return_value=(60, 60, 12, 12)), patch.object(cv2, 'destroyAllWindows'):
            doc = experiment.select_crop_rois(np.zeros((1000, 2000, 3), np.uint8), self.root/'crop.png', [1], 'opencv')
        self.assertEqual(doc['rois'], [dict(id=1, x=100, y=100, width=20, height=20)])

    def test_cancel_selection_preserves_partial_file_and_reports_missing(self):
        path = self.save_input(np.zeros((450, 600, 3), np.uint8))
        with patch.object(cv2, 'namedWindow'), patch.object(cv2, 'selectROI', return_value=(0, 0, 0, 0)), patch.object(cv2, 'destroyAllWindows'), \
             patch.object(experiment.detector, 'analyze_aligned_pair', side_effect=AssertionError('Must stop')):
            output, report = experiment.run(path, self.root/'results', 'cropped', select_rois=True, roi_backend='opencv')
        self.assertTrue((output/'experiment_rois.json').is_file())
        self.assertEqual(report['executed_pair_count'], 0)
        self.assertIn('SOLDER_ROIS_MISSING', report['reason'])

    def test_gui_backend_failure_is_reported_and_falls_back(self):
        document = roi_document(self.root/'crop.png', (450, 600, 3))
        with patch.object(experiment, '_select_crop_rois_tk', side_effect=RuntimeError('Tk initialization failed')), \
             patch.object(experiment, '_select_crop_rois_opencv', return_value=document):
            actual = experiment.select_crop_rois(np.zeros((450, 600, 3), np.uint8), self.root/'crop.png', [1])
        self.assertEqual(actual['gui_backend'], 'opencv')
        self.assertIn('Tk initialization failed', actual['gui_fallback_errors'][0])

    def test_all_gui_backends_fail_preserves_crop_and_failure_report(self):
        path = self.save_input(np.zeros((450, 600, 3), np.uint8))
        with patch.object(experiment, '_select_crop_rois_tk', side_effect=RuntimeError('Tk failed')), \
             patch.object(experiment, '_select_crop_rois_opencv', side_effect=cv2.error('OpenCV GUI failed')):
            output, report = experiment.run(path, self.root/'results', 'cropped', select_rois=True)
        self.assertIn('ROI_GUI_ERROR', report['reason'])
        self.assertEqual(report['executed_pair_count'], 0)
        self.assertTrue((output/'pcb_crop.png').is_file())
        self.assertTrue((output/'gui_error.txt').is_file())
        self.assertTrue((output/'report.md').is_file())

    def test_missing_image_raises_explicit_path_error(self):
        with self.assertRaisesRegex(FileNotFoundError, 'does not exist'):
            experiment.run(self.root/'not_here.bmp', self.root/'results')

    def test_experimental_outer_fallback_recovers_crop_without_weakening_checks(self):
        image = np.full((600, 800, 3), 30, np.uint8)
        image[160:421, 200:561] = 180
        path = self.save_input(image)
        with patch.object(experiment, 'detect_outline', return_value=({}, dict(success=False, reason='Ambiguous inner rectangles'))):
            output, report = self.blocked(path, 'camera')
        geometry = report['outline_detection']
        self.assertTrue(geometry['success'])
        self.assertTrue(geometry['metrics']['accepted'])
        self.assertEqual(geometry['source'], 'experiment_outer_hough')
        self.assertIn('initial_outline_diagnostics', geometry)
        self.assertTrue((output/'pcb_crop.png').is_file())


if __name__ == '__main__':
    unittest.main(verbosity=2)
