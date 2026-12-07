"""Regression checks for exterior jig fasteners and fail-closed SIFT logging."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from build_bridge_v2_candidates import mounting_holes, align_by_mounting_holes
from pcb_mobilenet_inspection import PcbMobileNetInspector, InspectionError, AlignmentVerificationError


ROOT = Path(__file__).resolve().parents[1]
JIG = ROOT/'results/mobilenet_camera_inspection/20261110_104933_029923_9e90d6d2/PCB_20261110_104933_031458.bmp'
OLD_CAPTURE = ROOT/'results/mobilenet_camera_inspection/20261103_210907_933292_d6d83593/PCB_20261103_210907_934325.bmp'


class NoInference:
    metadata = {'test_only': True}
    calls = 0

    def predict(self, crops):
        self.calls += 1
        raise AssertionError('A failed alignment must never reach inference')


class JigAlignmentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = NoInference()
        cls.inspector = PcbMobileNetInspector(predictor=cls.predictor)

    def test_exterior_jig_fasteners_are_not_selected(self):
        image = cv2.imread(str(JIG), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(image)
        holes, details = mounting_holes(image)
        actual_pcb_holes = np.array([[1127.76, 705.44], [2996.65, 661.44],
                                    [3067.12, 2539.21], [1169.70, 2599.45]])
        np.testing.assert_allclose(holes, actual_pcb_holes, atol=2)
        self.assertTrue(all('pcb_search_polygon_xy' in d for d in details))

    def test_jig_sift_failure_is_logged_and_never_reaches_crops_or_model(self):
        self.predictor.calls = 0
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(InspectionError) as caught:
                self.inspector.inspect(JIG, output)
            self.assertEqual(caught.exception.stage, 'alignment')
            report = json.loads((output/'report.json').read_text(encoding='utf-8'))
            metrics = report['alignment_verification']
            self.assertFalse(metrics['passed'])
            self.assertEqual(metrics['thresholds'], dict(min_supported_matches=12,
                min_support_fraction=.45, max_supported_distance_px=20, max_median_supported_error_px=12))
            self.assertGreater(metrics['supported_matches'], 0)
            self.assertLess(metrics['support_fraction'], .45)
            self.assertGreater(metrics['median_supported_error_px'], 12)
            self.assertFalse(report['success'])
            self.assertEqual(report['executed_roi_count'], 0)
            self.assertIsNone(report['counts'])
            self.assertEqual(report['predictions'], [])
            self.assertFalse((output/'crops').exists())
            self.assertEqual(self.predictor.calls, 0)

    def test_old_successful_capture_still_passes_unchanged_sift_check(self):
        source = cv2.imread(str(OLD_CAPTURE), cv2.IMREAD_GRAYSCALE)
        aligned, _, registration = align_by_mounting_holes(source,
            self.inspector.reference, self.inspector.holes)
        metrics = self.inspector.verify_alignment(aligned)
        self.assertTrue(metrics['passed'])
        old = json.loads((OLD_CAPTURE.parent/'report.json').read_text(encoding='utf-8'))
        np.testing.assert_allclose(registration['source_hole_centers_xy'],
                                   old['registration']['source_hole_centers_xy'], atol=.01)
        np.testing.assert_allclose(self.inspector.holes,
                                   old['registration']['reference_hole_centers_xy'], atol=.01)

    def test_no_descriptors_logs_zero_matches_and_null_median(self):
        with self.assertRaises(AlignmentVerificationError) as caught:
            self.inspector.verify_alignment(np.full_like(self.inspector.reference, 255))
        metrics = caught.exception.metrics
        self.assertEqual(metrics['matches'], 0)
        self.assertEqual(metrics['support_fraction'], 0.)
        self.assertIsNone(metrics['median_supported_error_px'])
        self.assertFalse(metrics['passed'])

    def test_bright_corner_holes_are_retained_inside_board_bounding_polygon(self):
        for capture_id in ['20261103_121145_327725_b5432857',
                           '20261103_121322_924847_b1913047',
                           '20261103_121359_467164_44a06b05',
                           '20261103_205532_040538_b58d1619']:
            with self.subTest(capture=capture_id):
                folder = ROOT/'results/mobilenet_camera_inspection'/capture_id
                old = json.loads((folder/'report.json').read_text(encoding='utf-8'))
                source = cv2.imread(old['source_path'], cv2.IMREAD_GRAYSCALE)
                holes, _ = mounting_holes(source)
                np.testing.assert_allclose(holes, old['registration']['source_hole_centers_xy'], atol=.01)


if __name__ == '__main__':
    unittest.main()
