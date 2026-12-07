"""Isolated tests only: synthetic manual points stay in temporary directories."""
import copy
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from roi_pad_geometry_review import REVIEWS, ReviewStore, dump, sha, transform, valid_pad
from roi_pad_geometry_review_ui import ReviewWindow
from label_bridge_candidates import configure_font


class GeometryReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = sorted(p.parent for p in REVIEWS.glob('review_*/manifest.json'))[-1]
        cls.initial_annotation_sha = sha(cls.original/'pad_annotations.json')
        cls.app = QApplication.instance() or QApplication([])
        configure_font(cls.app)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='roi_pad_review_test_')
        self.batch = Path(self.temp.name)
        manifest = json.loads((self.original/'manifest.json').read_text(encoding='utf-8'))
        manifest['images'] = [copy.deepcopy(manifest['images'][0])]
        im = manifest['images'][0]
        im['aligned_path'] = str(self.original/im['aligned_path'])
        for asset in im['assets']:asset['path'] = str(self.original/asset['path'])
        for context in im['contexts'].values():context['path'] = str(self.original/context['path'])
        dump(self.batch/'manifest.json',manifest,True)
        self.store = ReviewStore(self.batch)
        self.im = self.store.images[0]
        self.roi = self.store.rois[0]

    def tearDown(self):
        self.assertEqual(sha(self.original/'pad_annotations.json'),self.initial_annotation_sha)
        self.temp.cleanup()

    def annotate_pair(self,roi,delta=(0,0)):
        for pid,nominal in zip(roi['pad_ids'],roi['pad_centers_xy']):
            x,y = np.asarray(nominal)+delta
            self.store.set_pad(self.im['id'],pid,'center_xy',[float(x),float(y)])
            self.store.set_pad(self.im['id'],pid,'polygon_xy',[[float(x-3),float(y-3)],
                [float(x+3),float(y-3)],[float(x+3),float(y+3)],[float(x-3),float(y+3)]])

    def test_pending_and_unknown_are_not_failed_or_zero(self):
        rows=self.store.rows()
        self.assertEqual(len(rows),86)
        self.assertTrue(all(r['status']=='UNREVIEWED' and r['center_error_px']=='' for r in rows))
        self.store.status(self.im['id'],self.roi,'UNKNOWN')
        self.assertEqual(self.store.rows()[0]['center_error_px'],'')
        with self.assertRaises(ValueError):self.store.status(self.im['id'],self.roi,'CONFIRMED')

    def test_save_resume_known_errors_and_shared_pad_invalidation(self):
        self.annotate_pair(self.roi,(3,4))
        self.store.status(self.im['id'],self.roi,'CONFIRMED')
        restored=ReviewStore(self.batch)
        self.assertAlmostEqual(restored.rows()[0]['center_error_px'],5)
        p=self.roi['pad_ids'][0]
        restored.set_pad(self.im['id'],p,'center_xy',[790.,774.])
        self.assertEqual(restored.rows()[0]['status'],'UNREVIEWED')
        self.assertTrue(list((self.batch/'annotation_backups').glob('*.json')))

    def test_original_camera_coordinate_roundtrip(self):
        matrix=self.im['registration']['source_to_reference_homography']
        points=[[800.,770.],[1500.,1500.]]
        recovered=transform(transform(points,np.linalg.inv(matrix)),matrix)
        np.testing.assert_allclose(points,recovered,atol=1e-7)

    def test_special_margin_and_export_does_not_invent_measurements(self):
        special=[r for r in self.store.rois if r['context_margin_px']==2]
        self.assertEqual([r['id'] for r in special],['ROI_032','ROI_033'])
        folder=self.store.export()
        with (folder/'margin_2px_ROI_032_033.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),4)
        self.assertTrue(all(r['actual_min_clearance_px']=='' for r in rows))
        self.assertTrue((folder/'per_roi_summary.csv').exists())

    def test_polygon_validation(self):
        self.assertFalse(valid_pad(dict(center_xy=[2,2],polygon_xy=[[0,0],[4,4],[0,4],[4,0]]),[10,10]))
        self.assertFalse(valid_pad(dict(center_xy=[8,8],polygon_xy=[[0,0],[4,0],[4,4],[0,4]]),[10,10]))
        self.assertTrue(valid_pad(dict(center_xy=[2,2],polygon_xy=[[0,0],[4,0],[4,4],[0,4]]),[10,10]))

    def test_roi032_confirmed_polygon_outside_crop_is_geometric_observation(self):
        roi=next(r for r in self.store.rois if r['id']=='ROI_032')
        self.annotate_pair(roi)
        pid=roi['pad_ids'][0]
        center=self.store.data['images'][self.im['id']]['pads'][pid]['center_xy']
        x,y=center
        self.store.set_pad(self.im['id'],pid,'polygon_xy',[[x-100,y-100],[x+100,y-100],[x+100,y+100],[x-100,y+100]])
        self.store.status(self.im['id'],roi,'CONFIRMED')
        row=next(r for r in self.store.rows() if r['roi_id']=='ROI_032' and r['pad_id']==pid)
        self.assertLess(row['actual_min_clearance_px'],0)
        self.assertEqual(row['status'],'CONFIRMED')
        self.assertNotIn('label',row)

    def test_qt_real_mouse_coordinates_after_zoom_pan_and_resume_draft(self):
        window=ReviewWindow(self.store)
        window.show();self.app.processEvents();window.load();self.app.processEvents()
        view=window.query
        expected=QPointF(*self.roi['pad_centers_xy'][0])
        for scale in (.7,1.8,3.1):
            view.resetTransform();view.scale(scale,scale)
            view.centerOn(expected+QPointF(17,-11));self.app.processEvents()
            pixel=view.mapFromScene(expected)
            recovered=view.mapToScene(pixel)
            QTest.mouseClick(view.viewport(),Qt.LeftButton,Qt.NoModifier,pixel)
            saved=self.store.data['images'][self.im['id']]['pads'][self.roi['pad_ids'][0]]['center_xy']
            np.testing.assert_allclose(saved,[recovered.x(),recovered.y()],atol=1e-8)
            self.assertLess(np.linalg.norm(np.array(saved)-[expected.x(),expected.y()]),1.5/scale)
        window.mode_select.setCurrentIndex(1)
        window.clicked([790.,770.]);window.clicked([795.,770.])
        reopened=ReviewStore(self.batch)
        self.assertEqual(len(reopened.data['images'][self.im['id']]['drafts'][self.roi['pad_ids'][0]]),2)
        window.close();self.app.processEvents()
        self.assertTrue((self.batch/'pad_annotations.json').exists())

    def test_modified_manifest_rejected(self):
        self.store.save()
        doc=self.store.manifest;doc['aligned_size']=[123,123]
        dump(self.batch/'manifest.json',doc)
        with self.assertRaises(ValueError):ReviewStore(self.batch)


if __name__=='__main__':unittest.main(verbosity=2)
