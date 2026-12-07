"""Controls that distinguish structures from novel crossing/parallel ridges."""
import unittest

import cv2
import numpy as np

from pcb_scratch_candidate_filter_experiment import (CandidateFilterConfig,
    filter_candidate, ring_evidence, normals_on, bridge_short_gaps)
from evaluate_pcb_scratch_opencv import sample_line


class CandidateFilterChecks(unittest.TestCase):
    def setUp(self):
        self.clean=np.full((400,400),80,np.uint8);self.clean[:,200:]=180
        self.holes=np.float32([[25,25],[375,25],[375,375],[25,375]])

    def decide(self,query,points,width=3.):
        return filter_candidate(query,self.clean,self.holes,
            dict(candidate_id='CONTROL',polyline_canonical=points,width_px=width),0.,0.)

    def test_fixed_clean_step_is_explained(self):
        result=self.decide(self.clean.copy(),[[200.,70.],[200.,330.]])
        self.assertIn('sustained_clean_edge_without_novel_center',result['reasons'])

    def test_true_ridge_crossing_copper_step_is_not_rejected_by_location(self):
        query=self.clean.copy();cv2.line(query,(60,200),(340,200),230,3)
        result=self.decide(query,[[60.,200.],[340.,200.]])
        self.assertFalse(result['remove'],result['reasons'])

    def test_novel_ridge_parallel_and_close_to_copper_edge_is_preserved(self):
        query=self.clean.copy();cv2.line(query,(200,70),(200,330),230,3)
        result=self.decide(query,[[200.,70.],[200.,330.]])
        self.assertFalse(result['remove'],result['reasons'])

    def test_concentric_observed_ring_is_rejected_but_nearby_straight_line_is_not_ring(self):
        image=np.full((400,400),100,np.uint8);cv2.circle(image,(200,200),70,220,3)
        angles=np.linspace(0,np.radians(75),30)
        vertices=np.column_stack((200+70*np.cos(angles),200+70*np.sin(angles)))
        points=sample_line(vertices,1.);tangents,_=normals_on(points)
        result=ring_evidence(image,points,tangents,[[200,200]],3.,0.,CandidateFilterConfig())
        self.assertTrue(result['reject'])
        straight=sample_line([[270,150],[270,250]],1.);tangents,_=normals_on(straight)
        result=ring_evidence(image,straight,tangents,[[200,200]],3.,0.,CandidateFilterConfig())
        self.assertFalse(result['reject'])

    def test_short_gaps_can_be_bridged_without_joining_distant_spots(self):
        support=np.r_[np.ones(20),np.zeros(5),np.ones(20),np.zeros(12),np.ones(20)]
        closed=bridge_short_gaps(support,9)
        self.assertTrue(closed[20:25].all())
        self.assertFalse(closed[45:57].any())


if __name__=='__main__':unittest.main()
