"""Offline integrity checks for the experimental bridge-only hole detector."""
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import pcb_bridge_hole_alignment as proposed
from build_bridge_v2_candidates import mounting_holes as old_holes

ROOT=Path(__file__).resolve().parents[1]


def photo(name):
    paths=list((ROOT/'results/mobilenet_camera_inspection').rglob(name))
    if len(paths)!=1:
        raise ValueError(f'Expected one exact source: {name}')
    return cv2.imread(str(paths[0]),0)


class HoleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(4)
        cls.problem=photo('PCB_20261117_163213_860755.bmp')
        cls.good=photo('PCB_20261116_163405_719480.bmp')

    def test_wrong_bottom_right_coarse_center_is_not_reused(self):
        previous,old=old_holes(self.problem)
        centers,details=proposed.mounting_holes(self.problem)
        self.assertEqual(old[2]['fitted_ring_contours'],0)
        self.assertGreater(np.linalg.norm(centers[2]-previous[2]),40)
        self.assertLess(np.linalg.norm(centers[2]-[3870,2720]),12)
        self.assertTrue(all(d['center_validated'] and not d['raw_hough_used'] for d in details))

    def test_proven_clean_frame_centers_are_preserved(self):
        old,_=old_holes(self.good)
        centers,details=proposed.mounting_holes(self.good)
        np.testing.assert_array_equal(centers,old)
        self.assertTrue(all(d['confidence']['preserved_verified_legacy_center'] for d in details))

    def test_four_hough_proposals_without_ring_evidence_are_rejected(self):
        coarse,details=old_holes(self.good)
        with patch.object(proposed,'legacy_holes',return_value=(coarse,details)), \
                patch.object(proposed,'_rings',return_value=([],np.eye(3))):
            with self.assertRaises(proposed.HoleValidationError):
                proposed.mounting_holes(self.good)

    def test_blank_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            proposed.mounting_holes(np.zeros((1000,1400),np.uint8))

    def test_missing_anchor_cannot_compute_homography(self):
        with patch.object(proposed,'mounting_holes',side_effect=proposed.HoleValidationError('missing',{})), \
                patch.object(proposed.cv2,'getPerspectiveTransform') as H:
            with self.assertRaises(proposed.HoleValidationError):
                proposed.align_by_mounting_holes(self.good,np.zeros((2467,2467),np.uint8),np.zeros((4,2),np.float32))
            H.assert_not_called()

    def test_incomplete_or_unverified_result_cannot_compute_homography(self):
        for points,details in [(np.zeros((3,2),np.float32),[{}]*3),
                               (np.zeros((4,2),np.float32),[dict(center_validated=False)]*4)]:
            with patch.object(proposed,'mounting_holes',return_value=(points,details)), \
                    patch.object(proposed.cv2,'getPerspectiveTransform') as H:
                with self.assertRaises(proposed.HoleValidationError):
                    proposed.align_by_mounting_holes(self.good,np.zeros((2467,2467),np.uint8),np.zeros((4,2),np.float32))
                H.assert_not_called()

    def test_input_pixels_are_unchanged(self):
        original=self.problem.copy()
        proposed.mounting_holes(self.problem)
        np.testing.assert_array_equal(self.problem,original)

    @staticmethod
    def inner_observation(level,center=(200.,200.),radius=80.,coverage=1.,residual=.5):
        return dict(center_xy=list(center),radius=radius,radius_axes_px=[radius,radius],
                    ellipse_angle_degrees=0.,angular_coverage=coverage,p90_radial_error_px=residual,
                    proposal=f'isophote_{level}')

    def synthetic_ring(self):
        image=np.full((500,500),20,np.uint8)
        cv2.circle(image,(200,200),130,230,-1)
        cv2.circle(image,(200,200),80,20,-1)
        return image

    def certify(self,observations):
        return proposed._stable_inner_candidates(self.synthetic_ring(),observations,
                                                  np.diag([.001,.001,1.]),0)

    def test_stable_inner_ellipse_needs_no_outer_contour(self):
        observations=[self.inner_observation(t) for t in (64,96,128)]
        found=self.certify(observations)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0]['validation_method'],'stable_inner_ellipse')
        self.assertIsNone(found[0]['outer'])
        self.assertEqual(found[0]['thresholds'],[64,96,128])

    def test_duplicates_of_one_threshold_do_not_count_as_stability(self):
        self.assertFalse(self.certify([self.inner_observation(128)]*8))

    def test_two_thresholds_are_insufficient(self):
        self.assertFalse(self.certify([self.inner_observation(t) for t in (96,128)]))

    def test_moving_centers_are_rejected(self):
        self.assertFalse(self.certify([self.inner_observation(64,(200,200)),
                                      self.inner_observation(96,(210,200)),
                                      self.inner_observation(128,(200,210))]))

    def test_outer_edge_polarity_is_not_accepted_as_inner(self):
        self.assertFalse(self.certify([self.inner_observation(t,radius=130) for t in (64,96,128)]))

    def test_short_arc_is_not_promoted_to_stable_full_inner(self):
        self.assertFalse(self.certify([self.inner_observation(t,coverage=.65) for t in (64,96,128)]))

    def test_high_fit_error_is_rejected(self):
        self.assertFalse(self.certify([self.inner_observation(t,residual=5) for t in (64,96,128)]))

    def test_changing_ellipse_axes_cannot_hide_behind_constant_mean_radius(self):
        observations=[self.inner_observation(t) for t in (64,96,128)]
        for row,axes in zip(observations,([74,86],[80,80],[86,74])):
            row['radius_axes_px']=axes
        self.assertFalse(self.certify(observations))

    def test_real_regression_is_recovered_from_stable_inner_boundaries(self):
        image=photo('PCB_20261110_112641_830945.bmp')
        centers,details=proposed.mounting_holes(image)
        self.assertEqual(centers.shape,(4,2))
        for index in (2,3):
            evidence=details[index]['confidence']['selected_evidence']
            self.assertEqual(evidence['validation_method'],'stable_inner_ellipse')
            self.assertGreaterEqual(len(evidence['thresholds']),3)
            self.assertLessEqual(evidence['center_spread_max_px'],evidence['center_spread_bound_px'])
            self.assertFalse(details[index]['raw_hough_used'])


if __name__=='__main__':
    unittest.main()
