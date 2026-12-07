"""Controls for continuity and conservative artwork/design exclusions."""
import unittest
import cv2
import numpy as np
from pcb_scratch_trace_continuity_unknown import build_design_reference,detect_trace_interruptions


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

    def test_direction_width_geometry_is_unchanged(self):
        from pcb_scratch_trace_continuity import build_design_reference as old
        legacy=old(self.clean)
        for key in ['material','skeleton','tx','ty','width','distance','valid']:
            np.testing.assert_array_equal(self.design[key],legacy[key])

    def test_unknown_is_retained_and_never_predicted(self):
        result=detect_trace_interruptions(self.clean,np.eye(3),self.design)
        unknown=self.design['unknown']
        self.assertTrue(unknown.any())
        self.assertTrue((self.design['observation_state'][unknown]==2).all())
        self.assertFalse(result['accepted_mask'][unknown].any())
        self.assertTrue((result['events']['unknown_context'][unknown]>0).all())

    def test_visible_fragments_stop_at_unknown(self):
        from pcb_scratch_trace_continuity_unknown import visible_fragments
        parts=visible_fragments(np.float32([[500,620],[500,1020]]),self.design['unknown'],17)
        self.assertEqual(len(parts),2)
        for part in parts:
            xy=np.rint(part).astype(int)
            self.assertFalse(self.design['unknown'][xy[:,1],xy[:,0]].any())

    def test_flanks_can_skip_unknown_without_using_hidden_pixels(self):
        from pcb_scratch_trace_continuity_unknown import continuity_events
        image=self.clean.copy();cv2.line(image,(440,650),(600,650),225,3)
        result=continuity_events(image,self.design)
        self.assertTrue(result['visible_flank_search'][650,480])
        self.assertTrue(result['event_mask'][650,480])
        self.assertFalse(result['event_mask'][self.design['unknown']].any())

    def test_geometry_cache_does_not_reuse_query_evidence(self):
        from pcb_scratch_trace_continuity_unknown import continuity_events
        continuity_events(self.clean,self.design)
        image=self.clean.copy();cv2.line(image,(280,500),(600,500),225,3)
        cached=continuity_events(image,self.design)
        self.design.pop('_visible_flank_geometry_cache',None)
        fresh=continuity_events(image,self.design)
        for key in ['event_mask','event_response','unknown_context','ridge']:
            np.testing.assert_array_equal(cached[key],fresh[key])


if __name__=='__main__':unittest.main()
