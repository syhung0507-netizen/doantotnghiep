"""Independent checks with known displaced textures and preserved user inputs."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from pcb_manual_correspondence import PointStore,SESSIONS,dump,sha
from pcb_manual_independent_verification import excluded_mask,region_check,validate,solve_four_holes,attach
from align_pcb_manual_points import ManualWindow
from label_bridge_candidates import configure_font


class IndependentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real=sorted(p.parent for p in SESSIONS.glob('session_*/manifest.json'))[-1]
        cls.original_sha=sha(cls.real/'points.json')
        cls.app=QApplication.instance() or QApplication([]);configure_font(cls.app);cv2.setNumThreads(4)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='independent_check_test_');self.folder=Path(self.temp.name)
        dump(self.folder/'manifest.json',json.loads((self.real/'manifest.json').read_text(encoding='utf-8')))
        self.store=PointStore(self.folder)

    def tearDown(self):
        self.assertEqual(sha(self.real/'points.json'),self.original_sha);self.temp.cleanup()

    def texture(self,size):
        rng=np.random.default_rng(42);a=rng.integers(40,170,(size,size),dtype=np.uint8)
        return cv2.GaussianBlur(a,(3,3),.7)

    def test_masks_remove_pad_hole_text_sticker_not_entire_white_border(self):
        image=np.full((1000,1000),100,np.uint8);image[:15]=image[-15:]=255;image[:,:15]=image[:,-15:]=255
        cv2.circle(image,(680,730),65,240,-1);cv2.line(image,(650,730),(710,730),0,6)
        doc=dict(pads=[dict(center_xy=[400,350],radius_px=30)])
        bad=excluded_mask(image,doc,[([100,100],65)])
        for x,y in [(400,350),(100,100),(500,500),(680,730)]:self.assertEqual(bad[y,x],255)
        self.assertEqual(bad[350,300],0);self.assertGreater(np.mean(bad==0),.20)
        query_bad=excluded_mask(image,doc,[([100,100],65)],pad_extra_margin=64)
        self.assertEqual(bad[350,515],0);self.assertEqual(query_bad[350,515],255)

    def measured_region(self,shift,count=8):
        ref=self.texture(600);query=cv2.warpAffine(ref,np.float32([[1,0,shift[0]],[0,1,shift[1]]]),(600,600),borderValue=100)
        pts=np.array([[140,140],[240,140],[380,140],[140,240],[240,240],[380,380],[140,380],[380,240]],float)[:count]
        pairs=[(p,p+shift) for p in pts];empty=np.empty((0,2));desc=np.empty((0,128),np.float32);mask=np.zeros_like(ref)
        return region_check([100,100,500,500],empty,desc,empty,desc,ref,query,mask,mask,np.eye(3),pairs)

    def test_supported_displacement_is_fail_not_zeroed_by_local_fit(self):
        result=self.measured_region(np.array([20.,10.]))
        self.assertEqual(result['status'],'FAIL');self.assertEqual(result['failure_kind'],'ALIGNMENT_ERROR_EVIDENCE')
        self.assertAlmostEqual(result['median_ref_px'],np.sqrt(500),places=4)
        self.assertLess(result['local_measurement_fit_p95_ref_px'],.01)
        self.assertEqual(self.measured_region(np.array([1.,1.]))['status'],'PASS')

    def test_missing_correspondences_are_uncertain_not_alignment_failure(self):
        result=self.measured_region(np.array([20.,10.]),count=2)
        self.assertEqual(result['status'],'UNCERTAIN');self.assertIsNone(result['median_ref_px'])

    def test_homography_unchanged_and_wrong_H_cannot_confirm43(self):
        image=self.texture(1000)
        rois=[dict(id=f'ROI_{i:03}',pad_centers_xy=[[350,350],[370,350]],polygon_xy=[[340,340],[380,340],[380,380],[340,380]],context_margin_px=10) for i in range(1,44)]
        H=np.array([[1.,0,20],[0,1,0],[0,0,1]]);before=H.copy()
        report,_=validate(image,image,H,dict(pads=[],rois=rois),[])
        np.testing.assert_array_equal(H,before)
        self.assertGreater(report['counts']['FAIL'],0);self.assertGreater(report['median_error_reference_px'],10)
        self.assertFalse(report['all_43_independently_confirmed'])

    def test_no_texture_has_no_fabricated_zero_errors(self):
        doc=self.store.document;image=np.full((2467,2467),100,np.uint8)
        report,_=validate(image,image,np.eye(3),doc,[])
        self.assertEqual(report['counts'],dict(PASS=0,FAIL=0,UNCERTAIN=9))
        self.assertIsNone(report['median_error_reference_px']);self.assertIsNone(report['max_error_reference_px'])
        self.assertFalse(report['all_43_independently_confirmed'])

    def test_only_four_confirmed_holes_fit_H_extra_manual_points_ignored(self):
        self.store.points=copy.deepcopy(json.loads((self.real/'points.json').read_text(encoding='utf-8'))['points'])
        base=solve_four_holes(self.store)
        self.store.points.extend([dict(reference=[500,500],target=[3000,2200]),dict(reference=[1800,1500],target=[3100,800])])
        again=solve_four_holes(self.store)
        np.testing.assert_array_equal(base['H_reference_to_target'],again['H_reference_to_target'])
        self.assertEqual(again['point_count'],4);self.assertEqual(again['total_saved_pairs'],6)

    def test_gui_worker_shows_verification_and_invalidates_after_edit(self):
        self.store.points=copy.deepcopy(json.loads((self.real/'points.json').read_text(encoding='utf-8'))['points'])
        window=ManualWindow(self.store);window.show();self.app.processEvents()
        try:
            window.compute()
            for _ in range(500):
                self.app.processEvents()
                if not window.busy:break
                QTest.qWait(20)
            self.assertFalse(window.busy);self.assertIn('independent_verification',window.result)
            self.assertIsNotNone(window.verification_assets)
            window.changed();self.assertIsNone(window.result);self.assertIsNone(window.verification_assets)
        finally:
            if window.worker:window.worker.wait()
            window.busy=False;window.close();self.app.processEvents()


if __name__=='__main__':unittest.main(verbosity=2)
