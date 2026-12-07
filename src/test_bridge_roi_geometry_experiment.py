import copy,unittest,hashlib
from unittest.mock import Mock
import cv2
import numpy as np
from pcb_bridge_roi_geometry_experiment import ROIGeometryExperiment


class GeometryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(4);cls.e=ROIGeometryExperiment()
        valid=np.full(cls.e.reference.shape,255,np.uint8)
        cls.rows=[cls.e.check_roi(cls.e.reference,valid,cls.e.ref_gradient,r) for r in cls.e.rois]

    def complete_control(self):
        return dict(geometry_passed=True,mobilenet_allowed=True,registration=dict(all_four_centers_verified=True),
                    aligned_pixel_sha256=hashlib.sha256(self.e.reference.tobytes()).hexdigest(),
                    diagnostic_sift=dict(passed=False),roi_results=copy.deepcopy(self.rows))

    def test_identity_reference_checks_all_43_local_regions(self):
        self.assertEqual(len(self.rows),43);self.assertTrue(all(r['passed'] for r in self.rows))

    def test_one_bad_roi_blocks_model_even_if_old_summary_says_allowed(self):
        r=self.complete_control();r['roi_results'][0]['passed']=False;p=Mock()
        with self.assertRaises(ValueError):self.e.predict_if_verified(r,self.e.reference,p)
        p.predict.assert_not_called()

    def test_duplicate_roi_ids_block_model(self):
        r=self.complete_control();r['roi_results'][0]['roi_id']=r['roi_results'][1]['roi_id'];p=Mock()
        with self.assertRaises(ValueError):self.e.predict_if_verified(r,self.e.reference,p)
        p.predict.assert_not_called()

    def test_unverified_holes_block_model(self):
        r=self.complete_control();r['registration']['all_four_centers_verified']=False;p=Mock()
        with self.assertRaises(ValueError):self.e.predict_if_verified(r,self.e.reference,p)
        p.predict.assert_not_called()

    def test_all_geometry_passes_without_global_sift_veto_and_crops_are_unchanged(self):
        # Synthetic permission packet exercises the gate; NOT a camera result.
        r=self.complete_control();p=Mock();p.predict.return_value=[]
        self.e.predict_if_verified(r,self.e.reference,p)
        from build_ok_v2_aligned_crops import crop_with_roi
        crops=p.predict.call_args[0][0];self.assertEqual(len(crops),43)
        for a,roi in zip(crops,self.e.rois):np.testing.assert_array_equal(a,crop_with_roi(self.e.reference,roi))

    def test_blank_camera_frame_is_refused_at_holes(self):
        r,a=self.e.inspect_geometry(np.zeros((1000,1400),np.uint8))
        self.assertFalse(r['mobilenet_allowed']);self.assertEqual(r['stage'],'holes');self.assertIsNone(a)

    def test_another_frame_cannot_reuse_a_successful_geometry_packet(self):
        r=self.complete_control();image=self.e.reference.copy();image[100,100]^=1;p=Mock()
        with self.assertRaises(ValueError):self.e.predict_if_verified(r,image,p)
        p.predict.assert_not_called()

    def test_large_local_displacement_is_not_certified(self):
        from build_ok_v2_aligned_crops import gradient
        a=cv2.warpAffine(self.e.reference,np.float32([[1,0,40],[0,1,0]]),self.e.reference.shape[::-1],borderValue=255)
        valid=np.full(a.shape,255,np.uint8);g=gradient(a)
        rows=[self.e.check_roi(a,valid,g,r) for r in self.e.rois]
        self.assertFalse(all(r['passed'] for r in rows))

    def test_wrong_board_orientation_cannot_pass_all_local_checks(self):
        from build_ok_v2_aligned_crops import gradient
        a=cv2.rotate(self.e.reference,cv2.ROTATE_180)
        valid=np.full(a.shape,255,np.uint8);g=gradient(a)
        rows=[self.e.check_roi(a,valid,g,r) for r in self.e.rois]
        self.assertFalse(all(r['passed'] for r in rows))


if __name__=='__main__':unittest.main()
