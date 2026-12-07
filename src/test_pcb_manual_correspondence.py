"""Synthetic correspondences are confined to temporary sessions, never user data."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PyQt5.QtCore import Qt,QPointF
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from pcb_manual_correspondence import PointStore,SESSIONS,dump,sha,project,solve,export_result
from align_pcb_manual_points import ManualWindow
from label_bridge_candidates import configure_font


class ManualCorrespondenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real=sorted(p.parent for p in SESSIONS.glob('session_*/manifest.json'))[-1]
        cls.original_points_sha=sha(cls.real/'points.json')
        cls.app=QApplication.instance() or QApplication([]);configure_font(cls.app)
        cls.ref=np.array([[300,300],[2100,300],[2100,2100],[300,2100],[1200,500],[1400,1900]],float)
        cls.H=np.array([[.85,-.015,2000],[.012,.85,600],[0,0,1.]])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='manual_correspondence_test_');self.folder=Path(self.temp.name)
        dump(self.folder/'manifest.json',json.loads((self.real/'manifest.json').read_text(encoding='utf-8')))
        self.store=PointStore(self.folder)

    def tearDown(self):
        self.assertEqual(sha(self.real/'points.json'),self.original_points_sha)
        self.temp.cleanup()

    def points(self,n=6):
        target=project(self.ref,self.H)
        return [dict(reference=a.tolist(),target=b.tolist()) for a,b in zip(self.ref[:n],target[:n])]

    def fit(self,points):
        return solve(points,self.store.manifest['sizes']['reference'],self.store.manifest['sizes']['target'],self.store.document['rois'])

    def test_known_transform_all43_no_auto_roi_confirmation(self):
        result=self.fit(self.points())
        self.assertEqual(result['inlier_count'],6);self.assertTrue(result['geometric_guards_passed'])
        np.testing.assert_allclose(result['H_reference_to_target'],self.H,atol=1e-3)
        self.assertEqual(len(result['rois']),43)
        self.assertTrue(all(r['status']=='UNCONFIRMED' and not r['automatic_roi_confirmation'] for r in result['rois']))
        self.assertFalse(result['production_inspection_allowed'])

    def test_ransac_rejects_wrong_correspondence(self):
        points=self.points();points[5]['target'][0]+=300;points[5]['target'][1]-=240
        result=self.fit(points)
        self.assertEqual(result['inlier_count'],5);self.assertFalse(result['points'][5]['ransac_inlier'])
        self.assertGreater(result['points'][5]['forward_error_target_px'],300)

    def test_four_inliers_and_poor_spread_warn(self):
        result=self.fit(self.points(4))
        self.assertFalse(result['geometric_guards_passed']);self.assertTrue(any('4 inlier' in w for w in result['warnings']))
        small=np.array([[300,300],[500,300],[500,500],[300,500],[350,400],[430,450]],float)
        pts=[dict(reference=a.tolist(),target=b.tolist()) for a,b in zip(small,project(small,self.H))]
        self.assertTrue(any('phân bố' in w for w in self.fit(pts)['warnings']))

    def test_degenerate_and_incomplete_points_rejected(self):
        with self.assertRaises(ValueError):self.fit(self.points(3))
        line=np.array([[200,200],[400,200],[600,200],[800,200]],float)
        pts=[dict(reference=a.tolist(),target=b.tolist()) for a,b in zip(line,project(line,self.H))]
        with self.assertRaises(ValueError):self.fit(pts)
        points=self.points();points[-1]['target']=None
        with self.assertRaises(ValueError):self.fit(points)

    def test_save_resume_and_stale_result_blocked(self):
        self.store.points=self.points();self.store.save();result=self.fit(self.store.points)
        restored=PointStore(self.folder);self.assertEqual(restored.points,self.store.points)
        restored.points[0]['reference'][0]+=2
        with self.assertRaises(ValueError):export_result(restored,result)

    def test_export_has_coordinates_errors_outliers_and_preserves_inputs(self):
        self.store.points=self.points();self.store.points[5]['target'][0]+=300
        result=self.fit(self.store.points);folder=export_result(self.store,result)
        expected=['overlay_43_roi_target.png','point_correspondences.jpg','point_errors.csv','rois_transformed.json',
                  'homography_report.json','BAO_CAO_CAN_CHINH.md','preservation_check.json','target_warped_to_reference.png']
        self.assertTrue(all((folder/p).exists() for p in expected))
        rois=json.loads((folder/'rois_transformed.json').read_text(encoding='utf-8'))
        self.assertEqual(len(rois['rois']),43)
        self.assertTrue(all(json.loads((folder/'preservation_check.json').read_text()).values()))
        # Export again must create another directory, not overwrite a previous export.
        self.assertNotEqual(folder,export_result(self.store,result))

    def test_qt_clicks_zoom_pan_edit_delete_and_undo(self):
        window=ManualWindow(self.store);window.show();self.app.processEvents();window.fit();self.app.processEvents()
        window.snap_holes.setChecked(False) # This test exercises the original manual mode.
        try:
            self.assertEqual(window.split.count(),2)
            expected=[QPointF(1100,1300),QPointF(3100,1900)]
            for view,point,scale in [(window.left,expected[0],1.6),(window.right,expected[1],.65)]:
                view.resetTransform();view.scale(scale,scale);view.centerOn(point+QPointF(30,-20));self.app.processEvents()
                pixel=view.mapFromScene(point);restored=view.mapToScene(pixel)
                QTest.mouseClick(view.viewport(),Qt.LeftButton,Qt.NoModifier,pixel)
                side=view.side
                np.testing.assert_allclose(self.store.points[0][side],[restored.x(),restored.y()],atol=1e-8)
            self.assertEqual(len(self.store.points),1)
            window.table.selectRow(0);window.begin_edit('target');window.selected('target',[3120.,1910.])
            self.assertEqual(self.store.points[0]['target'],[3120.,1910.])
            window.table.selectRow(0);window.delete_pair();self.assertEqual(self.store.points,[])
            window.undo();self.assertEqual(len(self.store.points),1)
            window.links.grab() # Exercise correspondence-line painting after zoom/pan.
        finally:window.close();self.app.processEvents()
        self.assertEqual(PointStore(self.folder).points,self.store.points)


if __name__=='__main__':unittest.main(verbosity=2)
