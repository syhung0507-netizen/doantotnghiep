"""Reference-difference controls; no files or user annotations are modified."""
import unittest
import cv2
import numpy as np

from pcb_scratch_reference_difference import (DifferenceConfig,fit_illumination,
    tolerant_difference,refine_translation,detect_linear_changes)


class ReferenceDifferenceChecks(unittest.TestCase):
    def test_local_brightness_fit_reduces_light_error_but_preserves_new_line(self):
        y,x=np.mgrid[:512,:512]
        reference=(100+25*np.sin(x/25)+20*np.cos(y/31)).astype(np.float32)
        query=1.2*reference+15
        query[250:254,120:390]+=35
        roi=np.zeros((512,512),bool);roi[60:-60,60:-60]=True
        matched,_=fit_illumination(reference,query,roi,DifferenceConfig(analysis_scale=1.))
        self.assertLess(float(np.mean(np.abs(query-matched)[roi])),float(np.mean(np.abs(query-reference)[roi]))*.3)
        self.assertGreater(float(np.median((query-matched)[250:254,180:330])),15.)

    def test_bounded_neighborhood_compensates_small_translation(self):
        reference=np.full((256,256),80,np.float32);reference[60:190,100:150]=180
        query=cv2.warpAffine(reference,np.float32([[1,0,1],[0,1,0]]),(256,256),borderValue=80)
        tolerant=tolerant_difference(query,reference,DifferenceConfig(analysis_scale=1.))
        self.assertLess(float(tolerant[30:-30,30:-30].mean()),float(np.abs(query-reference)[30:-30,30:-30].mean())*.1)

    def test_ecc_translation_direction_maps_query_back_to_reference(self):
        random=np.random.default_rng(42).integers(40,200,(512,512),dtype=np.uint8)
        reference=cv2.GaussianBlur(random,(5,5),1.)
        query=cv2.warpAffine(reference,np.float32([[1,0,2],[0,1,-1]]),(512,512),borderValue=100)
        H,info=refine_translation(reference,query,np.eye(3),DifferenceConfig(analysis_scale=1.,ecc_width=256))
        self.assertTrue(info['accepted'],info)
        np.testing.assert_allclose(H[:2,2],[-2.,1.],atol=.5)

    def test_long_difference_line_and_original_coordinate_roundtrip(self):
        difference=np.zeros((512,512),np.float32)
        cv2.line(difference,(120,240),(400,240),40.,3)
        roi=np.zeros((512,512),bool);roi[60:-60,60:-60]=True
        H=np.array([[2.,0,10],[0,2.,20],[0,0,1.]])
        result=detect_linear_changes(difference,0.,H,roi,DifferenceConfig(analysis_scale=1.))
        self.assertTrue(result['detections'])
        for item in result['detections']:
            mapped=cv2.perspectiveTransform(np.float32(item['polyline_original'])[None],H)[0]
            np.testing.assert_allclose(mapped,item['polyline_canonical'],atol=1e-3)


if __name__=='__main__':unittest.main()
