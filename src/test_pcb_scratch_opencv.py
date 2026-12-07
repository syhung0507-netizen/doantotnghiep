"""Synthetic geometry controls, never changes or labels user photographs."""

import unittest

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig, component_geometry, directional_support, longest_skeleton_path, ridge_profile
from evaluate_pcb_scratch_opencv import evaluate_localization


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        self.config = ScratchConfig()

    def geometry(self, mask):
        return component_geometry(mask, mask > 0, self.config)

    def test_long_thin_line_can_pass_but_round_dust_and_blocks_cannot(self):
        line = np.zeros((160, 260), np.uint8)
        cv2.line(line, (30, 80), (230, 80), 1, 3)
        self.assertTrue(self.geometry(line)['accepted'])
        for radius in (2, 5, 12):
            spot = np.zeros_like(line)
            cv2.circle(spot, (130, 80), radius, 1, -1)
            self.assertFalse(self.geometry(spot)['accepted'])
        block = np.zeros_like(line)
        cv2.rectangle(block, (80, 60), (160, 95), 1, -1)
        self.assertFalse(self.geometry(block)['accepted'])

    def test_slightly_curved_thin_path_is_not_forced_to_be_perfectly_straight(self):
        line = np.zeros((200, 300), np.uint8)
        points = np.array([[25, 100], [70, 92], [120, 89], [180, 94], [265, 110]])
        cv2.polylines(line, [points], False, 1, 3)
        geometry = self.geometry(line)
        self.assertTrue(geometry['accepted'], geometry)
        path = longest_skeleton_path(line)
        self.assertGreater(len(path), 150)

    def test_small_isolated_particles_do_not_survive_directional_support(self):
        raw = np.zeros((180, 300), np.uint8)
        for x in range(30, 280, 30):
            cv2.circle(raw, (x, 80), 2, 1, -1)
        supported = directional_support(raw, self.config)
        self.assertEqual(np.count_nonzero(supported), 0)

    def test_short_gaps_can_be_joined_but_need_real_observed_support(self):
        raw = np.zeros((180, 320), np.uint8)
        for start in range(20, 270, 32):
            cv2.line(raw, (start, 80), (start+25, 80), 1, 3)
        supported = directional_support(raw, self.config)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(supported, 8)
        largest = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        component = (labels == largest).astype(np.uint8)
        geometry = component_geometry(component, raw > 0, self.config)
        self.assertTrue(geometry['accepted'], geometry)
        self.assertGreater(geometry['observed_support'], .4)

    def test_copper_step_edge_is_not_a_two_sided_ridge(self):
        points = np.float32([[100, y] for y in range(20, 180)])
        step = np.full((200, 220), 80, np.uint8)
        step[:, 100:] = 160
        self.assertLess(ridge_profile(step, points, 3., self.config)['two_sided_ridge_fraction'], .1)
        bright = np.full_like(step, 80)
        cv2.line(bright, (100, 10), (100, 190), 180, 3)
        self.assertGreater(ridge_profile(bright, points, 3., self.config)['two_sided_ridge_fraction'], .9)
        dark = np.full_like(step, 160)
        cv2.line(dark, (100, 10), (100, 190), 40, 3)
        self.assertGreater(ridge_profile(dark, points, 3., self.config)['two_sided_ridge_fraction'], .9)

    def test_sparse_aligned_dust_does_not_have_continuous_ridge_support(self):
        image = np.full((180, 320), 80, np.uint8)
        for x in range(20, 290, 10):
            cv2.circle(image, (x, 80), 2, 180, -1)
        points = [[x, 80] for x in range(20, 290)]
        profile = ridge_profile(image, points, 3., self.config)
        self.assertLess(profile['two_sided_ridge_fraction'], self.config.min_two_sided_fraction)

    def test_localization_uses_original_pixels_after_scaling_and_translation(self):
        homography = np.array([[.5, 0, 20], [0, .5, 30], [0, 0, 1.]])
        original_points = [[120, 100], [300, 100]]
        canonical = cv2.perspectiveTransform(np.float32(original_points)[None], homography)[0]
        accepted = np.zeros((300, 400), np.uint8)
        cv2.polylines(accepted, [np.rint(canonical).astype(np.int32)], False, 1, 1)
        result = dict(accepted_mask=accepted, homography=homography,
                      detections=[dict(polyline_original=original_points)])
        entry = dict(polylines=[dict(points=original_points)])
        metrics = evaluate_localization(result, entry, (480, 640), tolerance=2.)
        self.assertEqual(metrics['detected_gt_polylines'], 1)
        self.assertEqual(metrics['matched_predictions'], 1)
        self.assertEqual(metrics['gt_line_coverages'], [1.])


if __name__ == '__main__':
    unittest.main()
