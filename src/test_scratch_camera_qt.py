"""Qt event-loop tests with controlled buffers; these are not hardware tests."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import ctypes
import json
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import cv2
import numpy as np
from PyQt5.QtCore import Qt,QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
import test_2 as ui
from build_ok_v2_aligned_crops import ROI_FILE


class ScratchFixture:
    def __init__(self):
        self.count=2;self.error=None;self.calls=[];self.entered=threading.Event();self.release=None

    def inspect(self,path,folder,progress):
        self.calls.append((str(path),threading.get_ident(),int(cv2.imread(str(path),0)[0,0])))
        self.entered.set()
        if self.release is not None and not self.release.wait(5):raise RuntimeError('Fixture timed out')
        if self.error:raise RuntimeError(self.error)
        folder=Path(folder);folder.mkdir()
        rows=[dict(id=f'S{i+1}',bbox_original_xyxy=[2,3,10,11],polyline_original=[[2,3],[10,11]]) for i in range(self.count)]
        report=dict(success=True,candidate_count=self.count,candidates=rows)
        (folder/'report.json').write_text(json.dumps(report),encoding='utf-8')
        return dict(report=report,preview_image=np.full((120,120,3),70,np.uint8),output_dir=str(folder))


class BridgeFixture:
    def __init__(self):
        self.rois=json.loads(ROI_FILE.read_text(encoding='utf-8'))['rois']
        self.scratch_inspector=ScratchFixture();self.scratch_initialization_error=None
        self.bridge_count=7;self.calls=[];self.error=None

    def inspect(self,path,folder,progress,snapshot_metadata):
        self.calls.append((str(path),int(cv2.imread(str(path),0)[0,0])))
        if self.error:raise RuntimeError(self.error)
        rows=[dict(roi_id=r['id'],label='BRIDGE' if i<self.bridge_count else 'OK',
            probability_bridge=.9 if i<self.bridge_count else .1,probability_ok=.1 if i<self.bridge_count else .9)
            for i,r in enumerate(self.rois)]
        report=dict(success=True,mobilenet_v2=True,executed_roi_count=43,predictions=rows,
            counts={'OK':43-self.bridge_count,'BRIDGE':self.bridge_count})
        (Path(folder)/'report.json').write_text(json.dumps(report),encoding='utf-8')
        return dict(report=report,aligned_image=np.full((2467,2467),110,np.uint8),output_dir=str(folder))


class ScratchQtChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.inspector=BridgeFixture();self.errors=[]
        guards=[patch.object(ui.MvCamera,'MV_CC_Initialize',return_value=0),
            patch.object(ui.MvCamera,'MV_CC_Finalize',return_value=0),
            patch.object(ui.QMessageBox,'critical',side_effect=lambda *a:self.errors.append(a)),
            patch.object(ui,'MOBILENET_OUTPUT_ROOT',Path(self.temp.name)),
            patch.object(ui,'save_frame',side_effect=self.save_owned)]
        for guard in guards:guard.start();self.addCleanup(guard.stop)
        self.window=ui.MainWindow(inspector_factory=lambda:self.inspector)
        self.wait(lambda:self.window._model_worker is None)
        self.buf=ctypes.create_string_buffer(bytes([17])*80*64)
        self.operation=SimpleNamespace(buf_lock=threading.Lock(),buf_save_image=self.buf,obj_cam=object(),
            st_frame_info=SimpleNamespace(nWidth=80,nHeight=64,nFrameLen=80*64,enPixelType=0x01080001,nFrameNum=123))
        self.window.camera_operation=self.operation;self.window.connected=True;self.window.grabbing=True
        self.window.btn_capture.setEnabled(True)
        self.addCleanup(self.close)

    def close(self):
        if self.inspector.scratch_inspector and self.inspector.scratch_inspector.release:
            self.inspector.scratch_inspector.release.set()
        self.wait(lambda:self.window._inspection_worker is None)
        self.window.camera_operation=None;self.window.grabbing=False;self.window.connected=False
        self.window.close();self.app.processEvents()

    def wait(self,condition,timeout=12):
        end=time.monotonic()+timeout
        while not condition() and time.monotonic()<end:QTest.qWait(10)
        self.assertTrue(condition(),'Qt task did not finish')

    def save_owned(self,snapshot,folder):
        # Exercise the real snapshot_frame, then encode its owned bytes only.
        data=ctypes.string_at(snapshot.buf_save_image,snapshot.st_frame_info.nFrameLen)
        image=np.frombuffer(data,np.uint8).reshape(64,80)
        path=Path(folder)/'controlled_snapshot.bmp';self.assertTrue(cv2.imwrite(str(path),image))
        return path

    def click_and_finish(self):
        QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
        self.wait(lambda:self.window._inspection_worker is None)

    def test_same_click_snapshot_both_branches_and_responsive_locked_button(self):
        scratch=self.inspector.scratch_inspector;scratch.release=threading.Event()
        QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
        self.wait(scratch.entered.is_set)
        self.assertFalse(self.window.btn_capture.isEnabled())
        ctypes.memset(self.buf,99,80*64)  # A later live frame must not be used.
        self.window.capture_image()
        ticks=[];QTimer.singleShot(0,lambda:ticks.append(True));QTest.qWait(30)
        self.assertTrue(ticks)
        scratch.release.set();self.wait(lambda:self.window._inspection_worker is None)
        self.assertEqual(len(self.inspector.calls),1)
        self.assertEqual(self.inspector.calls[0][1],17)
        self.assertEqual(scratch.calls[0][2],17)
        self.assertEqual(scratch.calls[0][0],self.inspector.calls[0][0])
        self.assertNotEqual(scratch.calls[0][1],threading.get_ident())
        self.assertIn('OK: 36 | BRIDGE: 7',self.window.result_text.text())
        self.assertIn('2 ứng viên',self.window.result_text.text())
        self.assertIn('S1:',self.window.scratch_details.toPlainText())
        self.assertTrue(self.window.btn_capture.isEnabled())
        full=json.loads(next(Path(self.temp.name).glob('*/full_inspection.json')).read_text(encoding='utf-8'))
        self.assertEqual(full['snapshot']['frame_number'],123)

    def test_scratch_failure_keeps_bridge_image_counts_and_unlocks(self):
        self.inspector.scratch_inspector.error='controlled scratch failure'
        self.click_and_finish()
        self.assertIn('OK: 36 | BRIDGE: 7',self.window.result_text.text())
        self.assertIsNotNone(self.window.result_image.pixmap())
        self.assertIn('controlled scratch failure',self.window.scratch_details.toPlainText())
        self.assertTrue(self.window.btn_capture.isEnabled())
        self.assertFalse(self.errors)

    def test_repeated_capture_replaces_both_counts_and_coordinate_list(self):
        self.click_and_finish()
        self.inspector.bridge_count=0;self.inspector.scratch_inspector.count=0
        self.click_and_finish()
        self.assertIn('OK: 43 | BRIDGE: 0',self.window.result_text.text())
        self.assertIn('0 ứng viên',self.window.result_text.text())
        self.assertNotIn('S1:',self.window.scratch_details.toPlainText())

    def test_scratch_initialization_error_does_not_disable_bridge(self):
        self.inspector.scratch_inspector=None;self.inspector.scratch_initialization_error='missing scratch asset'
        self.click_and_finish()
        self.assertIn('OK: 36 | BRIDGE: 7',self.window.result_text.text())
        self.assertIn('missing scratch asset',self.window.scratch_details.toPlainText())
        self.assertTrue(self.window.btn_capture.isEnabled())

    def test_bridge_failure_still_publishes_independent_scratch(self):
        self.inspector.error='controlled bridge failure'
        self.click_and_finish()
        self.assertIn('Cầu hàn: kiểm tra thất bại',self.window.result_text.text())
        self.assertIn('2 ứng viên',self.window.result_text.text())
        self.assertIsNotNone(self.window.scratch_image.pixmap())
        self.assertTrue(self.window.btn_capture.isEnabled())

    def test_snapshot_error_clears_stale_scratch_and_unlocks(self):
        self.click_and_finish()
        with patch.object(ui,'snapshot_frame',side_effect=RuntimeError('no frame')):
            self.window.capture_image()
        self.assertNotIn('S1:',self.window.scratch_details.toPlainText())
        self.assertIsNone(self.window._scratch_image_for_resize)
        self.assertTrue(self.window.btn_capture.isEnabled())


if __name__=='__main__':unittest.main()
