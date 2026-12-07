"""State/noise invariants of the local-mask experiment."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig, ScratchDetector
from pcb_scratch_local_mask_experiment import LocalMaskDetector, LocalMaskConfig


class LocalMaskChecks(unittest.TestCase):
    def detector(self):
        detector=LocalMaskDetector.__new__(LocalMaskDetector)
        detector.config=ScratchConfig()
        detector.structure_mask=np.zeros((100,100),bool)
        detector.structure_mask[:,:50]=True
        detector.board_mask=np.ones((100,100),np.uint8)
        detector.freeze_original_mask()
        return detector

    def test_noise_estimation_support_cannot_expand_with_opening(self):
        detector=self.detector()
        image=np.random.default_rng(42).integers(50,180,(100,100),dtype=np.uint8)
        before=detector.noise_sigma(image)
        detector.structure_mask[:]=False
        self.assertEqual(before,detector.noise_sigma(image))

    def test_original_mask_is_restored_when_second_detection_raises(self):
        detector=self.detector();old=detector.structure_mask.copy()
        first=dict(aligned=np.zeros((100,100),np.uint8),homography=np.eye(3),registration={})
        opening=np.zeros((100,100),bool);opening[20,20]=True
        with patch.object(ScratchDetector,'detect',side_effect=[first,RuntimeError('second pass failed')]):
            with patch.object(detector,'local_opening',return_value=(opening,[])):
                with self.assertRaises(RuntimeError):detector.detect_local_mask(first['aligned'])
        np.testing.assert_array_equal(detector.structure_mask,old)
        np.testing.assert_array_equal(detector.fixed_structure_mask,old)

    def test_native_anchors_open_only_a_crossing_corridor_without_old_raw_support(self):
        detector=LocalMaskDetector.__new__(LocalMaskDetector)
        detector.config=ScratchConfig()
        clean=np.full((600,600),100,np.uint8);clean[:,250:350]=180
        original=clean.copy();cv2.line(original,(100,150),(500,450),220,3)
        saved=original.copy()
        detector.normal_template=cv2.resize(clean,(1536,1536))
        detector.template_noise=0.
        detector.board_mask=np.ones((1536,1536),np.uint8)
        detector.structure_mask=np.zeros((1536,1536),bool);detector.structure_mask[:,640:896]=True
        detector.freeze_original_mask()
        baseline=dict(homography=np.diag([2.56,2.56,1.]),aligned=cv2.resize(original,(1536,1536)),
            raw_mask=np.zeros((1536,1536),np.uint8),noise_sigma_original=0.,
            registration=dict(feature_search_crop_original=[0,0,600,600]))
        proposal=SimpleNamespace(detect=lambda image:(np.float32([[[100,150,500,450]]]),np.float32([[2.]]),None,None))
        with patch('pcb_scratch_local_mask_experiment.cv2.createLineSegmentDetector',return_value=proposal):
            raw_opening,_=detector.local_opening(original,baseline,LocalMaskConfig(anchor_evidence='raw_anomaly'))
            native_opening,_=detector.local_opening(original,baseline,LocalMaskConfig(anchor_evidence='native_ridge'))
        self.assertFalse(raw_opening.any())
        self.assertTrue(native_opening.any())
        self.assertFalse(np.any(native_opening & ~detector.fixed_structure_mask))
        self.assertLessEqual(np.count_nonzero(native_opening),.05*np.count_nonzero(detector.fixed_structure_mask))
        np.testing.assert_array_equal(original,saved)


if __name__=='__main__':unittest.main()
