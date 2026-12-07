"""Synthetic controls for localized UNKNOWN and non-breaking scratch evidence."""
import unittest
import cv2
import numpy as np
from pcb_scratch_local_unknown_deformation import build_local_reference,continuity_events,detect_trace_interruptions


class LocalUnknownChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(4)
        cls.clean=np.full((1536,1536),80,np.uint8)
        for x in [300,380,460,540]:cls.clean[100:1400,x:x+40]=140
        cls.ink=np.zeros_like(cls.clean)
        cv2.putText(cls.ink,'L298N',(470,840),cv2.FONT_HERSHEY_SIMPLEX,3,255,8)
        cls.clean[cls.ink>0]=240
        cls.pads=[dict(id='SYNTHETIC_PAD',center=[320,350],radius=15)]
        cls.design=build_local_reference(cls.clean,cls.clean,cls.pads)

    def test_solder_core_is_unknown(self):
        self.assertTrue(self.design['unknown'][350,320])

    def test_nearby_visible_track_remains_available(self):
        self.assertFalse(self.design['unknown'][390,320])
        self.assertTrue(self.design['valid'][390,320])

    def test_ink_mask_tracks_strokes_not_whole_box(self):
        self.assertGreater(float(self.design['unknown'][self.ink>0].mean()),.9)
        self.assertFalse(self.design['unknown'][780,1100])

    def test_glare_cannot_escape_pad_envelope(self):
        yy,xx=np.indices(self.clean.shape)
        self.assertFalse(np.any(self.design['unknown_glare']&((xx-320)**2+(yy-350)**2>25**2)))

    def test_non_breaking_bright_line_generates_local_deformation(self):
        image=self.clean.copy();cv2.line(image,(280,500),(600,500),220,3)
        events=continuity_events(image,self.design)
        self.assertTrue(self.design['material'][500,320])
        self.assertTrue(events['local_deformation_mask'][500,320])

    def test_no_conclusion_inside_unknown(self):
        result=detect_trace_interruptions(self.clean,np.eye(3),self.design)
        self.assertFalse(result['accepted_mask'][self.design['unknown']].any())
        self.assertFalse(result['events']['event_mask'][self.design['unknown']].any())

    def test_ordinary_step_edge_cannot_be_confirmed(self):
        from pcb_scratch_local_unknown_deformation import confirm_transverse_ridge,ContinuityConfig
        image=np.full((1536,1536),80,np.float32);image[:,500:]=180
        design=dict(unknown=np.zeros(image.shape,bool),valid=np.ones(image.shape,bool),
            tx=np.ones(image.shape,np.float32),ty=np.zeros(image.shape,np.float32))
        item=dict(candidate_id='STEP',width_px=2,polyline_canonical=[[500,400],[500,700]])
        decision=confirm_transverse_ridge(image,design,item,0,ContinuityConfig())
        self.assertTrue(decision['removed'])
        self.assertIn('ordinary_edge_or_insufficient_two_sided_ridge',decision['reasons'])

    def test_thicker_query_printing_remains_unknown(self):
        image=self.clean.copy();ink=np.zeros_like(image)
        cv2.putText(ink,'L298N',(470,840),cv2.FONT_HERSHEY_SIMPLEX,3,255,16)
        image[ink>0]=240
        design=build_local_reference(self.clean,image,self.pads)
        self.assertGreater(float(design['unknown'][ink>0].mean()),.95)


if __name__=='__main__':unittest.main()
