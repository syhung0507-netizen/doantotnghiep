"""Functional controls for clean-profile comparison; no user-data writes."""
import unittest

import cv2
import numpy as np

from pcb_scratch_clean_profile_experiment import compare_clean_profile


class CleanProfileChecks(unittest.TestCase):
    def setUp(self):
        self.query=np.full((400,400),100,np.uint8)
        cv2.line(self.query,(200,40),(200,360),180,3)
        self.candidate=dict(polyline_canonical=[[200.,60.],[200.,340.]],width_px=3.)

    def check(self,clean):
        return compare_clean_profile(self.query,clean,self.candidate,0.,0.)['remove_as_clean_structure']

    def test_same_clean_ridge_is_removed_with_gain_and_offset(self):
        clean=np.clip(self.query.astype(float)*.7+20,0,255).astype(np.uint8)
        self.assertTrue(self.check(clean))

    def test_novel_line_on_flat_clean_background_is_kept(self):
        self.assertFalse(self.check(np.full_like(self.query,100)))

    def test_clean_step_is_not_enough_to_explain_a_thin_ridge(self):
        clean=np.full_like(self.query,80);clean[:,200:]=180
        self.assertFalse(self.check(clean))

    def test_opposite_polarity_is_not_treated_as_the_same_profile(self):
        clean=np.full_like(self.query,100);cv2.line(clean,(200,40),(200,360),20,3)
        self.assertFalse(self.check(clean))


if __name__=='__main__':unittest.main()
