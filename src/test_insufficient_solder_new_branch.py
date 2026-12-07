"""Temporary new-board sources only; never fabricates real camera/dataset data."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import Qt,QPointF
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication,QDialog

from insufficient_solder_new_data import (initialise,capture_snapshot,create_reference,save_rois,load,sha,
    create_batch,LabelStore,point_homography,projected_rois,state,read_rois)
from insufficient_solder_new_workbench import ROIEditor,AlignmentDialog,Workbench,CropWorker
from label_bridge_candidates import configure_font


class NewBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([]);configure_font(cls.app);cv2.setNumThreads(4)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='new_solder_branch_test_');self.root=initialise(Path(self.temp.name)/'workspace')
        self.image=np.random.default_rng(42).integers(0,255,(400,600,3),dtype=np.uint8)
        self.source=self.capture(self.image);self.source_sha=sha(self.source)

    def tearDown(self):
        self.assertEqual(sha(self.source),self.source_sha);self.temp.cleanup()

    def capture(self,image):
        def sdk_save(snapshot,folder):
            p=Path(folder)/'PCB_test.bmp';self.assertTrue(cv2.imwrite(str(p),image));return p
        snapshot=SimpleNamespace(metadata=dict(frame_number=42,policy='test frozen frame'))
        with patch('mvs_capture.save_frame',side_effect=sdk_save) as save:
            path=capture_snapshot(snapshot,self.root);save.assert_called_once();self.assertIs(save.call_args[0][0],snapshot)
        return path

    def config(self):
        ref=create_reference(self.source,self.root)
        return save_rois(ref,[[100,80,50,60],[240,150,60,70]],self.root)

    def test_private_reference_exact_pixels_and_versioned_rois(self):
        config=self.config();d=load(config);ref=load(d['reference_json'])
        self.assertEqual(ref['reference_sha256'],self.source_sha);self.assertEqual([ref['width'],ref['height']],[600,400])
        before=sha(config);new=save_rois(d['reference_json'],[[110,90,40,50]],self.root)
        self.assertNotEqual(config,new);self.assertEqual(sha(config),before);self.assertEqual(d['roi_count'],2)
        self.assertTrue(Path(ref['reference_path']).is_relative_to(self.root/'reference'))

    def test_foreign_source_or_reference_is_rejected(self):
        outside=Path(self.temp.name)/'old_reference.bmp';cv2.imwrite(str(outside),self.image)
        with self.assertRaises(ValueError):create_reference(outside,self.root)
        with self.assertRaises(ValueError):save_rois(outside,[[1,1,50,50]],self.root)

    def test_identity_crops_need_approval_and_preserve_exact_pixels(self):
        config=self.config()
        with self.assertRaises(ValueError):create_batch(self.source,config,np.eye(3),{},self.root)
        batch=create_batch(self.source,config,np.eye(3),dict(operator_approved=True),self.root)
        document=load(batch/'manifest.json');self.assertEqual(document['status'],'READY');self.assertEqual(len(document['rows']),2)
        np.testing.assert_array_equal(cv2.imread(document['rows'][0]['crop_path']),self.image[80:140,100:150])
        self.assertTrue((batch/'contact_sheet.jpg').exists());self.assertTrue(all(not r['label'] for r in document['rows']))
        with self.assertRaises(ValueError):create_batch(self.source,config,np.eye(3),dict(operator_approved=True),self.root)

    def test_translated_source_uses_correct_inverse_warp_and_rejects_missing_pixels(self):
        config=self.config();H=np.array([[1.,0,20],[0,1,10],[0,0,1]])
        source=self.capture(cv2.warpPerspective(self.image,H,(600,400)))
        batch=create_batch(source,config,H,dict(operator_approved=True),self.root)
        np.testing.assert_array_equal(cv2.imread(load(batch/'manifest.json')['rows'][0]['crop_path']),self.image[80:140,100:150])
        with self.assertRaises(ValueError):projected_rois(read_rois(config,self.root),np.array([[1.,0,1000],[0,1,0],[0,0,1]]),(600,400))

    def test_labels_resume_and_append_without_changing_existing_labels(self):
        config=self.config();create_batch(self.source,config,np.eye(3),dict(operator_approved=True),self.root)
        store=LabelStore(self.root);self.assertTrue(all(not r['label'] for r in store.rows))
        store.label(0,'INSUFFICIENT_SOLDER');store.label(1,'UNCERTAIN')
        restored=LabelStore(self.root);self.assertEqual([r['label'] for r in restored.rows],['INSUFFICIENT_SOLDER','UNCERTAIN'])
        other=self.capture(np.clip(self.image.astype(int)+5,0,255).astype(np.uint8))
        create_batch(other,config,np.eye(3),dict(operator_approved=True),self.root)
        appended=LabelStore(self.root);self.assertTrue(appended.needs_save)
        self.assertEqual([r['label'] for r in appended.rows[:2]],['INSUFFICIENT_SOLDER','UNCERTAIN'])
        self.assertEqual([r['label'] for r in appended.rows[2:]],['',''])
        with self.assertRaises(ValueError):appended.label(0,'BRIDGE')
        appended.save();self.assertTrue(list((self.root/'labels/backups').glob('*.csv')))

    def test_known_manual_homography_and_degenerate_points(self):
        a=np.array([[80,60],[500,60],[500,320],[80,320]],float);b=a+[20,10]
        points=[dict(reference=p.tolist(),target=q.tolist()) for p,q in zip(a,b)]
        H=point_homography(points);np.testing.assert_allclose(H,np.array([[1,0,20],[0,1,10],[0,0,1]]),atol=1e-7)
        with self.assertRaises(ValueError):point_homography(points[:3])

    def test_qt_roi_coordinates_after_zoom_and_pan(self):
        ref=create_reference(self.source,self.root);dialog=ROIEditor(self.root,ref);dialog.show();self.app.processEvents()
        view=dialog.view;view.fit_mode=False;view.resetTransform();view.scale(1.7,1.7);view.centerOn(150,150);self.app.processEvents()
        try:
            start=view.mapFromScene(QPointF(100,100));end=view.mapFromScene(QPointF(180,160))
            a=view.mapToScene(start);b=view.mapToScene(end)
            QTest.mousePress(view.viewport(),Qt.LeftButton,Qt.NoModifier,start)
            QTest.mouseMove(view.viewport(),end);QTest.mouseRelease(view.viewport(),Qt.LeftButton,Qt.NoModifier,end)
            self.assertEqual(len(dialog.boxes),1)
            expected=[int(np.floor(a.x())),int(np.floor(a.y())),int(np.ceil(b.x())-np.floor(a.x())),int(np.ceil(b.y())-np.floor(a.y()))]
            self.assertEqual(dialog.boxes[0],expected)
            dialog.save();self.assertTrue(Path(dialog.saved_path).exists())
        finally:dialog.close();self.app.processEvents()

    def test_alignment_requires_user_review_and_workbench_labels(self):
        config=self.config();dialog=AlignmentDialog(self.root,config,self.source)
        self.assertTrue(dialog.approve.isEnabled());self.assertNotIn('operator_approved',dialog.alignment)
        with patch('insufficient_solder_new_workbench.QMessageBox.question',return_value=0):dialog.approved()
        self.assertNotIn('operator_approved',dialog.alignment)
        dialog.close()
        create_batch(self.source,config,np.eye(3),dict(operator_approved=True),self.root)
        window=Workbench(self.root);window.show();self.app.processEvents()
        try:
            window.label('OK');self.assertEqual(LabelStore(self.root).rows[0]['label'],'OK')
            csv_sha=sha(self.root/'labels/labels.csv');window.refresh();self.assertEqual(sha(self.root/'labels/labels.csv'),csv_sha)
        finally:window.close();self.app.processEvents()

    def test_camera_launcher_reuses_connection_live_and_snapshot_worker(self):
        from capture_insufficient_solder_new import NewBoardCaptureWindow
        from test_2 import MainWindow
        for name in ['connect_camera','start_camera','stop_camera','disconnect_camera']:
            self.assertIs(getattr(NewBoardCaptureWindow,name),getattr(MainWindow,name))
        window=NewBoardCaptureWindow(self.root)
        try:
            self.assertTrue(window.reference_capture);self.assertIsNone(window._inspector);self.assertIsNone(window._model_worker)
            self.assertEqual(window.new_board_root,self.root)
            snapshot=SimpleNamespace(metadata=dict(frame_number=99,policy='frozen click-time test snapshot'))
            calls=[]
            def save_frozen(frame,folder):
                calls.append(frame);p=Path(folder)/'PCB_click_test.bmp';cv2.imwrite(str(p),self.image);return p
            with patch('capture_insufficient_solder_new.snapshot_frame',return_value=snapshot) as snap,patch('mvs_capture.save_frame',side_effect=save_frozen):
                window._capture_reference()
                for _ in range(250):
                    self.app.processEvents()
                    if window._inspection_worker is None:break
                    QTest.qWait(20)
                snap.assert_called_once();self.assertEqual(calls,[snapshot]);self.assertIsNone(window._inspection_worker)
            self.assertTrue(list((self.root/'sources').glob('capture_*/PCB_click_test.bmp')))
            self.assertIsNone(window._inspector)
        finally:window.close();self.app.processEvents()

    def test_crop_worker_emits_ready_without_assigning_labels(self):
        config=self.config();worker=CropWorker(self.root,self.source,config,np.eye(3),dict(operator_approved=True))
        ready=[];errors=[];worker.ready.connect(ready.append);worker.failed.connect(errors.append);worker.start()
        for _ in range(250):
            self.app.processEvents()
            if ready or errors:break
            QTest.qWait(20)
        worker.wait();self.app.processEvents()
        self.assertEqual(errors,[]);self.assertEqual(len(ready),1)
        store=LabelStore(self.root);self.assertEqual(len(store.rows),2);self.assertTrue(all(not r['label'] for r in store.rows))


if __name__=='__main__':unittest.main(verbosity=2)
