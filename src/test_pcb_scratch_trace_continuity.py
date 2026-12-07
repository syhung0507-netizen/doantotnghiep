"""Controls for continuity and conservative artwork/design exclusions."""
import unittest
import cv2
import numpy as np
from pcb_scratch_trace_continuity import build_design_reference,detect_trace_interruptions


class ContinuityChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean=np.full((1536,1536),80,np.uint8)
        for x in [300,380,460,540]:cls.clean[100:1400,x:x+40]=140
        cv2.putText(cls.clean,'L298N',(470,840),cv2.FONT_HERSHEY_SIMPLEX,3,240,8)
        cv2.circle(cls.clean,(320,1100),9,40,-1)
        cls.design=build_design_reference(cls.clean)

    def test_intact_tracks_have_no_accepted_interruption(self):
        result=detect_trace_interruptions(self.clean,np.eye(3),self.design)
        self.assertEqual(len(result['detections']),0)

    def test_transverse_line_has_interruption_evidence(self):
        image=self.clean.copy();cv2.line(image,(280,500),(600,500),225,3)
        result=detect_trace_interruptions(image,np.eye(3),self.design)
        self.assertTrue(result['events']['event_mask'][490:510,300:580].any())
        self.assertTrue(result['detections'])

    def test_print_occlusion_is_excluded(self):
        image=self.clean.copy();cv2.line(image,(470,780),(1100,780),225,3)
        result=detect_trace_interruptions(image,np.eye(3),self.design)
        self.assertFalse(result['events']['event_mask'][700:890,470:1100].any())
        self.assertTrue(self.design['artwork'][780,800])

    def test_normal_via_is_excluded_from_track_events(self):
        self.assertTrue(self.design['via'][1100,320])
        result=detect_trace_interruptions(self.clean,np.eye(3),self.design)
        self.assertFalse(result['events']['event_mask'][1100,320])

    def test_existing_design_gap_is_not_missing_copper(self):
        clean=self.clean.copy();clean[1180:1192,300:340]=80
        design=build_design_reference(clean)
        result=detect_trace_interruptions(clean,np.eye(3),design)
        self.assertFalse(result['events']['event_mask'][1185,320])


if __name__=='__main__':unittest.main()
