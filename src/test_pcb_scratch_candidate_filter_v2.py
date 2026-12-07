"""Preserve nonstructural fragments while rejecting observed annular arcs."""
import unittest
import cv2
import numpy as np

from pcb_scratch_candidate_filter_v2 import filter_candidate


class StructureOnlyChecks(unittest.TestCase):
    def test_short_novel_fragment_is_diagnostic_not_automatically_rejected(self):
        clean=np.full((400,400),100,np.uint8);query=clean.copy()
        cv2.line(query,(150,200),(190,200),220,3)
        decision=filter_candidate(query,clean,[[20,20]],
            dict(candidate_id='FRAGMENT',polyline_canonical=[[150,200],[190,200]],width_px=4.),0.,0.)
        self.assertIn('insufficient_actual_centerline_geometry',decision['diagnostic_reasons_v1'])
        self.assertFalse(decision['remove'])

    def test_crossing_and_parallel_novel_ridges_are_preserved(self):
        clean=np.full((400,400),80,np.uint8);clean[:,200:]=180
        for a,b in [((60,200),(340,200)),((200,70),(200,330))]:
            query=clean.copy();cv2.line(query,a,b,230,3)
            decision=filter_candidate(query,clean,[[25,25],[375,375]],
                dict(candidate_id='NOVEL',polyline_canonical=[a,b],width_px=3.),0.,0.)
            self.assertFalse(decision['remove'],decision['reasons'])

    def test_observed_concentric_ring_remains_rejected(self):
        image=np.full((400,400),100,np.uint8);cv2.circle(image,(200,200),70,220,3)
        angles=np.linspace(0,np.radians(75),30)
        points=np.column_stack((200+70*np.cos(angles),200+70*np.sin(angles)))
        decision=filter_candidate(image,image,[[200,200]],
            dict(candidate_id='RING',polyline_canonical=points.tolist(),width_px=3.),0.,0.)
        self.assertTrue(decision['remove'])
        self.assertIn('concentric_arc_with_observed_annular_edge',decision['reasons'])


if __name__=='__main__':unittest.main()
