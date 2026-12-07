"""Geometry controls for the independent fallback, without user-image writes."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from pcb_scratch_fallback_opencv import FallbackConfig, merge_short_gaps, is_parallel_bundle, detect_fallback
from pcb_scratch_opencv import RegistrationError


def segment(index, a, b):
    return dict(candidate_id=index, points=[a, b], length_original_px=float(np.linalg.norm(np.array(b)-a)),
                width_original_px=2., reasons=[], accepted=False)


class FallbackChecks(unittest.TestCase):
    def test_only_short_collinear_gaps_are_joined(self):
        a = segment(1, [0., 0.], [40., 0.])
        b = segment(2, [45., 0.], [85., 0.])
        joined = merge_short_gaps(copy.deepcopy([a, b]), 1., FallbackConfig())
        self.assertEqual(len(joined), 1)
        self.assertEqual(joined[0]['length_original_px'], 85.)
        self.assertEqual(joined[0]['observed_length'], 80.)
        b['points'] = [[60., 0.], [100., 0.]]
        self.assertEqual(len(merge_short_gaps([a, b], 1., FallbackConfig())), 2)

    def test_parallel_periodic_tracks_are_rejected_but_single_line_is_not(self):
        items = [segment(i, [0., float(i*12)], [120., float(i*12)]) for i in range(4)]
        self.assertTrue(is_parallel_bundle(items[0], items, 1., FallbackConfig()))
        self.assertFalse(is_parallel_bundle(items[0], items[:1], 1., FallbackConfig()))

    def test_missing_pcb_region_cannot_produce_clean_verdict(self):
        with patch('pcb_scratch_fallback_opencv.mounting_holes', side_effect=ValueError('no reliable board')):
            with self.assertRaises(RegistrationError):
                detect_fallback(np.zeros((100, 100), np.uint8))


if __name__ == '__main__':
    unittest.main()
