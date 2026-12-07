"""Temporary synthetic fixtures only; no annotations added to the real session."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt,QPointF
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from annotate_joint_boundary import (BoundaryStore,BoundaryView,Window,sha,save_json,load,
                                     mapped,polygon_area,valid_polygon,configure_font)


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([]);configure_font(cls.app)
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='joint_boundary_synthetic_');self.root=Path(self.temp.name)
        (self.root/'annotations').mkdir();context=self.root/'context.png'
        self.assertTrue(cv2.imwrite(str(context),np.full((200,300),140,np.uint8)))
        self.record=dict(sample_id='synthetic_test_only',image_name='synthetic_context.png',source_path=str(context),
            source_sha256=sha(context),image_label='OK',label_origin='synthetic_test',roi_id='ROI_001',roi_group='large_ROI_001_009',
            context_path=str(context),context_sha256=sha(context),context_size=[300,200],original_image_size=[1000,800],
            original_roi_in_context_xywh=[60,50,100,90],context_to_reference=[[1,0,100],[0,1,200],[0,0,1]],
            context_to_original_image=[[2,.1,10],[.2,3,20],[0,0,1]])
        save_json(self.root/'manifest.json',dict(application='manual_solder_boundary_calibration_v1',records=[self.record],input_hashes={}))
        self.before=sha(context);self.store=BoundaryStore(self.root)
    def tearDown(self):
        self.store.close();self.assertEqual(sha(self.root/'context.png'),self.before);self.temp.cleanup()
    def polygon(self):
        for p in [[20,20],[70,20],[70,60],[20,60]]:self.store.point(0,'solder',p)
    def test_roundtrip_source_reference_coordinates_and_area(self):
        self.polygon();self.store.finish(0,'solder');d=self.store.state(0);b=d['boundaries']['solder']
        self.assertAlmostEqual(b['area_reference_px2'],2000)
        self.assertAlmostEqual(b['area_original_image_px2'],2000*5.98)
        source=np.array(b['points_original_image_xy']);expected=np.array([[52,84],[152,94],[156,214],[56,204]])
        np.testing.assert_allclose(source,expected)
        restored=mapped(source,np.linalg.inv(np.array(self.record['context_to_original_image'])))
        np.testing.assert_allclose(restored,b['points_context_xy'],atol=1e-8)
        self.assertEqual(d['image_label'],'OK')
    def test_autosaved_draft_close_resume_then_completed_boundary(self):
        self.store.point(0,'solder',[20,20]);self.store.close();self.store=BoundaryStore(self.root)
        self.assertEqual(self.store.state(0)['drafts']['solder'],[[20.,20.]])
        for p in [[70,20],[70,60],[20,60]]:self.store.point(0,'solder',p)
        self.store.finish(0,'solder');self.store.close();self.store=BoundaryStore(self.root)
        self.assertEqual(self.store.state(0)['status'],'ANNOTATED')
        self.assertEqual(self.store.state(0)['boundaries']['solder']['area_reference_px2'],2000)
    def test_self_crossing_and_outside_points_are_not_committed(self):
        with self.assertRaises(ValueError):valid_polygon([[10,10],[60,60],[10,60],[60,10]],[300,200])
        with self.assertRaises(ValueError):valid_polygon([[10,10],[60,10],[400,30]],[300,200])
        self.store.point(0,'solder',[-1,10]);self.assertFalse(self.store.state(0)['drafts']['solder'])
        with self.assertRaises(ValueError):self.store.finish(0,'solder')
        self.assertFalse(self.store.state(0)['boundaries'])
    def test_undo_clear_unknown_keep_class_label(self):
        self.polygon();self.store.finish(0,'solder');self.store.undo(0,'solder')
        self.assertEqual(self.store.state(0)['status'],'PENDING');self.assertEqual(len(self.store.state(0)['drafts']['solder']),4)
        self.store.undo(0,'solder');self.assertEqual(len(self.store.state(0)['drafts']['solder']),3)
        self.store.clear(0,'solder');self.store.unknown(0,'Occluded boundary')
        self.assertEqual(self.store.state(0)['image_label'],'OK');self.assertEqual(self.store.state(0)['status'],'UNMEASURABLE')
    def test_zoom_pan_click_maps_to_image_coordinates(self):
        view=BoundaryView();view.resize(850,650);view.image(self.record['context_path'],[300,200]);view.show();self.app.processEvents()
        seen=[];view.clicked.connect(seen.append)
        for zoom,pan in [(2.,0),(5.,35),(8.,-25)]:
            view.fit_mode=False;view.resetTransform();view.scale(zoom,zoom);view.centerOn(150,100)
            view.horizontalScrollBar().setValue(view.horizontalScrollBar().value()+pan)
            view.verticalScrollBar().setValue(view.verticalScrollBar().value()+pan)
            point=QPointF(130,90);screen=view.mapFromScene(point)
            self.assertTrue(view.viewport().rect().contains(screen))
            QTest.mouseClick(view.viewport(),Qt.LeftButton,Qt.NoModifier,screen)
            np.testing.assert_allclose(seen[-1],[130,90],atol=.7/zoom)
        view.close()
    def test_gui_initializes_without_creating_fake_annotation(self):
        window=Window(self.store);window.show();self.app.processEvents()
        self.assertIn('ROI_001',window.heading.text());self.assertFalse(list((self.root/'annotations').glob('*.json')))
        window.close()
    def test_export_and_concurrent_session_lock(self):
        with self.assertRaises(ValueError):BoundaryStore(self.root)
        self.polygon();self.store.finish(0,'solder');path=self.store.export()
        self.assertTrue(path.is_file());self.assertIn('2000.0',path.read_text(encoding='utf-8-sig'))
    def test_modified_context_rejected_on_resume(self):
        self.store.close();cv2.imwrite(str(self.root/'context.png'),np.full((200,300),141,np.uint8))
        with self.assertRaises(ValueError):BoundaryStore(self.root)
        cv2.imwrite(str(self.root/'context.png'),np.full((200,300),140,np.uint8))


if __name__=='__main__':unittest.main()
