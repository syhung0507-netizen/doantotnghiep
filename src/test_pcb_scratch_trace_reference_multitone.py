"""Single-image controls: on-trace, parallel-near-edge and crossing scratches."""
import unittest
import cv2
import numpy as np

from pcb_scratch_trace_reference_multitone import (TraceReferenceConfig,TraceReferenceError,
    analyze_trace_reference,detect_trace_anomaly_lines)


def board():
    image=np.full((512,512),80,np.uint8)
    for x in [90,220,350]:image[75:437,x:x+60]=140
    return image


class TraceReferenceChecks(unittest.TestCase):
    def detect(self,image,H=None):
        config=TraceReferenceConfig(analysis_scale=1.)
        model=analyze_trace_reference(image,config)
        roi=np.zeros(image.shape,bool);roi[60:-60,60:-60]=True
        result=detect_trace_anomaly_lines(model['score'],model['noise'],np.eye(3) if H is None else H,roi,config)
        return model,result

    def test_on_trace_parallel_near_edge_and_crossing_ridges_can_be_detected(self):
        examples=[((120,140),(120,350),(120,240)),((147,140),(147,350),(147,240)),((75,250),(430,250),(250,250))]
        for a,b,point in examples:
            image=board();cv2.line(image,a,b,220,3)
            model,result=self.detect(image)
            self.assertGreater(float(model['score'][point[1],point[0]]),3.,(a,b))
            self.assertTrue(result['detections'],(a,b))
            near=cv2.dilate(result['accepted_mask'],np.ones((13,13),np.uint8))
            self.assertGreater(near[point[1],point[0]],0,(a,b))

    def test_dark_on_trace_line_is_also_an_anomaly(self):
        image=board();cv2.line(image,(120,140),(120,350),35,3)
        model,result=self.detect(image)
        self.assertGreater(float(model['score'][240,120]),3.)
        self.assertTrue(result['detections'])

    def test_trace_surface_is_included_in_reference_context(self):
        model,_=self.detect(board())
        self.assertTrue(model['trace_surfaces'].any())
        # Context may exclude an unreliable material unit, but should include
        # the tested track surface and its immediate neighboring background.
        self.assertTrue(model['context'][250,120])
        self.assertTrue(model['context'][250,75])

    def test_unstructured_image_has_no_clean_verdict(self):
        with self.assertRaises(TraceReferenceError):analyze_trace_reference(np.full((512,512),100,np.uint8),TraceReferenceConfig(analysis_scale=1.))

    def test_repeated_normal_edge_halo_is_a_reference_not_a_scratch(self):
        image=board()
        for x in [90,149,220,279,350,409]:cv2.line(image,(x,100),(x,410),180,3)
        model=analyze_trace_reference(image,TraceReferenceConfig(analysis_scale=1.))
        normal_score=float(np.median(model['score'][160:350,90]))
        self.assertLess(normal_score,3.)
        changed=image.copy();cv2.line(changed,(120,160),(120,350),225,3)
        model=analyze_trace_reference(changed,TraceReferenceConfig(analysis_scale=1.))
        self.assertGreater(float(model['score'][250,120]),3.)

    def test_original_coordinate_roundtrip(self):
        image=board();cv2.line(image,(120,140),(120,350),220,3)
        H=np.array([[1.5,0,20],[0,1.5,30],[0,0,1.]])
        _,result=self.detect(image,H)
        self.assertTrue(result['detections'])
        for item in result['detections']:
            points=cv2.perspectiveTransform(np.float32(item['polyline_original'])[None],H)[0]
            np.testing.assert_allclose(points,item['polyline_canonical'],atol=1e-3)

    def test_broad_white_marking_gets_separate_normal_reference(self):
        image=board();mark=np.zeros_like(image)
        cv2.putText(mark,'L',(235,320),cv2.FONT_HERSHEY_SIMPLEX,3,255,18)
        image[mark>0]=240
        model,_=self.detect(image)
        interior=cv2.erode(mark,np.ones((9,9),np.uint8))>0
        self.assertGreater(model['separated_high_material_regions'],0)
        self.assertLess(float(np.median(model['score'][interior])),3.)
        cv2.line(image,(120,160),(120,350),225,3)
        model,_=self.detect(image)
        self.assertGreater(float(model['score'][250,120]),3.)


if __name__=='__main__':unittest.main()
