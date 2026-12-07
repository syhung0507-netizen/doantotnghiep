"""Verify complete removal of structural maps, while preserving other guards."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig
from pcb_scratch_no_structure_experiment import NoStructureMaskDetector
from evaluate_pcb_scratch_no_structure import validate_source_delta


class NoStructureChecks(unittest.TestCase):
    def test_detect_diff_is_limited_to_structure_removal(self):
        diff=validate_source_delta()
        self.assertIn('valid = self.board_mask > 0',diff)

    def test_calibration_never_builds_structural_edges_or_map(self):
        detector=NoStructureMaskDetector.__new__(NoStructureMaskDetector)
        detector.config=ScratchConfig(canvas=256)
        clean=np.full((256,256),100,np.uint8)
        with patch('cv2.Canny',side_effect=AssertionError('Structural edge map forbidden')):
            detector.calibrate([clean,clean.copy()])
        self.assertFalse(hasattr(detector,'structure_mask'))
        self.assertEqual(detector.board_mask[0,0],0)
        self.assertEqual(detector.board_mask[100,100],255)
        self.assertEqual(detector.noise_sigma(clean),0.)

    def test_detection_works_with_no_structure_attribute_and_keeps_board_guard(self):
        detector=NoStructureMaskDetector.__new__(NoStructureMaskDetector)
        detector.config=ScratchConfig(canvas=256)
        image=np.full((256,256),100,np.uint8)
        detector.calibrate([image,image.copy()])
        alignment=(image,np.eye(3),dict(feature_search_crop_original=[0,0,256,256]))
        with patch('cv2.Canny',side_effect=AssertionError('Structural edge map forbidden')):
            result=detector.detect(image,alignment=alignment)
        self.assertFalse(hasattr(detector,'structure_mask'))
        self.assertNotIn('structure_mask',result)
        self.assertEqual(result['detections'],[])
        self.assertFalse(result['raw_mask'][:60].any())


if __name__=='__main__':unittest.main()
