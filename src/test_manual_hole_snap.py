"""Local hole fitting + operator acceptance. Synthetic selections stay temporary."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from pcb_manual_hole_snap import snap_hole,HoleSnapError
from pcb_manual_correspondence import PointStore,SESSIONS,dump,sha
from align_pcb_manual_points import ManualWindow,HoleConfirmDialog
from label_bridge_candidates import configure_font


def ring(image,center,outer=85,inner=60):
    cv2.circle(image,center,outer,240,-1);cv2.circle(image,center,inner,65,-1)


class HoleSnapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session=sorted(p.parent for p in SESSIONS.glob('session_*/manifest.json'))[-1]
        cls.original_sha=sha(cls.session/'points.json')
        cls.app=QApplication.instance() or QApplication([]);configure_font(cls.app)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='manual_hole_snap_test_');self.folder=Path(self.temp.name)
        dump(self.folder/'manifest.json',json.loads((self.session/'manifest.json').read_text(encoding='utf-8')))
        self.store=PointStore(self.folder)

    def tearDown(self):
        self.assertEqual(sha(self.session/'points.json'),self.original_sha);self.temp.cleanup()

    def test_offcenter_click_returns_verified_fit_not_click(self):
        image=np.full((600,600),35,np.uint8);ring(image,(310,280))
        fit=snap_hole(image,[350,250])
        self.assertLess(np.linalg.norm(np.asarray(fit['center_xy'])-[310,280]),1)
        self.assertGreater(fit['click_to_center_distance_px'],40)
        self.assertTrue(fit['fitted_center_verified']);self.assertFalse(fit['operator_confirmed'])
        self.assertFalse(fit['raw_hough_fallback']);self.assertGreaterEqual(fit['threshold_count'],3)

    def test_blank_partial_arc_and_elongated_ellipse_rejected(self):
        blank=np.full((600,600),100,np.uint8)
        with self.assertRaises(HoleSnapError):snap_hole(blank,[300,300])
        arc=blank.copy();cv2.ellipse(arc,(300,300),(85,85),0,0,120,240,6)
        with self.assertRaises(HoleSnapError):snap_hole(arc,[300,300])
        ellipse=blank.copy();cv2.ellipse(ellipse,(300,300),(100,35),0,0,360,240,-1)
        with self.assertRaises(HoleSnapError):snap_hole(ellipse,[300,300])

    def test_two_different_centers_rejected(self):
        image=np.full((500,500),35,np.uint8);ring(image,(140,250),75,50);ring(image,(320,250),75,50)
        with self.assertRaisesRegex(HoleSnapError,'nhiều tâm'):snap_hole(image,[230,250])

    def test_original_reference_and_target_four_local_holes(self):
        seeds={'reference':[[192,236],[196,2287],[2227,212],[2275,2247]],
               'target':[[2168,800],[2164,2651],[3998,785],[4002,2627]]}
        for side,clicks in seeds.items():
            image=cv2.imread(self.store.manifest[side+'_path'],0)
            for xy in clicks:
                fit=snap_hole(image,xy)
                self.assertTrue(fit['fitted_center_verified']);self.assertFalse(fit['operator_confirmed'])
                self.assertLess(fit['click_to_center_distance_px'],115)

    def test_qt_requires_acceptance_and_uses_fitted_centers(self):
        window=ManualWindow(self.store);window.show();self.app.processEvents()
        image=np.full((600,600),35,np.uint8);ring(image,(300,300));fit=snap_hole(image,[320,310])
        try:
            self.assertTrue(window.snap_holes.isChecked())
            with patch('align_pcb_manual_points.snap_hole',return_value=copy.deepcopy(fit)),patch.object(window,'confirm_hole',return_value=False):
                window.selected('reference',[320,310])
            self.assertEqual(self.store.points,[])
            with patch('align_pcb_manual_points.snap_hole',return_value=copy.deepcopy(fit)),patch.object(window,'confirm_hole',return_value=True):
                window.selected('reference',[320,310])
            self.assertEqual(self.store.points[0]['reference'],fit['center_xy'])
            self.assertTrue(self.store.points[0]['reference_selection']['fit']['operator_confirmed'])
            with self.assertRaises(ValueError):window.check_hole_pairs()
            self.store.save();restored=PointStore(self.folder)
            self.assertEqual(restored.points,self.store.points)
            dialog=HoleConfirmDialog(image,fit,window);dialog.show();self.app.processEvents();dialog.grab();dialog.reject()
        finally:window.close();self.app.processEvents()

    def test_qt_rejection_never_advances_point_pair(self):
        window=ManualWindow(self.store)
        try:
            with patch('align_pcb_manual_points.snap_hole',side_effect=HoleSnapError('Không đủ bằng chứng',{})),patch('align_pcb_manual_points.QMessageBox.warning'):
                window.selected('reference',[200,200])
            self.assertEqual(self.store.points,[])
        finally:window.close()

    def test_four_hole_gate_rejects_legacy_and_stale_evidence(self):
        window=ManualWindow(self.store)
        try:
            points=[dict(reference=[200.+100*i,230.],target=[2100.+100*i,800.]) for i in range(4)]
            self.store.points=points
            with self.assertRaises(ValueError):window.check_hole_pairs()
            for p in points:
                for side in ['reference','target']:
                    p[side+'_selection']=dict(mode='verified_local_hole',fit=dict(operator_confirmed=True,
                        fitted_center_verified=True,raw_hough_fallback=False,center_xy=list(p[side])))
            window.check_hole_pairs();self.assertEqual(window.verified_hole_pair_count(),4)
            points[0]['reference'][0]+=1
            with self.assertRaises(ValueError):window.check_hole_pairs()
        finally:window.close()


if __name__=='__main__':unittest.main(verbosity=2)
