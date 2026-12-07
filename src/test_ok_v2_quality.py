"""Meaningful boundary checks for crop quality screening (no class labels)."""
import unittest

from build_ok_v2_aligned_crops import evaluate


class QualityChecks(unittest.TestCase):
    def setUp(self):
        self.baseline=dict(median=80,p90=150,p95=180,clipped_fraction=.001,
                           bright_fraction=.01,normalized_laplacian_variance=100)
        self.local=[dict(shift_px=0,gradient_correlation=.9,dx_px=0,dy_px=0)]*2
        self.roi=dict(source_to_crop_affine=[[1,0,0],[0,1,0]],
                      pad_centers_xy=[[60,60],[160,60]],pad_envelope_radii_px=[40,40],
                      crop_size=dict(width=221,height=121))

    def check(self,**updates):
        metrics={**self.baseline,**updates}
        return evaluate(metrics,self.baseline,self.local,1.,self.roi)[0]

    def test_unchanged_quality_passes(self):
        self.assertEqual(self.check(),[])

    def test_blur_and_dark_are_distinct(self):
        self.assertEqual(self.check(normalized_laplacian_variance=20),['blur'])
        self.assertEqual(self.check(median=25,p90=55),['underexposure'])

    def test_glints_already_in_reference_are_not_new_glare(self):
        self.assertEqual(self.check(clipped_fraction=.01),[])
        self.assertEqual(self.check(clipped_fraction=.15),['strong_reflection'])

    def test_pad_outside_tight_crop_is_flagged_below_global_shift_limit(self):
        self.roi['pad_centers_xy']=[[60,42],[160,42]]
        self.roi['crop_size']['height']=85
        self.local=[dict(shift_px=3,gradient_correlation=.9,dx_px=0,dy_px=3)]*2
        self.assertIn('misalignment',self.check())

    def test_incomplete_source_coverage_is_flagged(self):
        flags,_=evaluate(self.baseline,self.baseline,self.local,.95,self.roi)
        self.assertIn('incomplete_coverage',flags)


if __name__=='__main__':
    unittest.main()
