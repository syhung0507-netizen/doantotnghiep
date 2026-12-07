"""Original GUI click tests with changing live buffers; no hardware acquisition."""

import ctypes
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import Qt,QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

import test_2 as ui
from mvs_capture import snapshot_frame


class TestEncoder:
    def __init__(self):
        self.entered=threading.Event()
        self.release=threading.Event();self.release.set()
        self.fail=False

    def MV_CC_SaveImageToFileEx(self,params):
        self.entered.set()
        if not self.release.wait(4):
            return 1
        if self.fail:
            return 0x80000001
        payload=ctypes.string_at(params.pData,params.nDataLen)
        image=np.frombuffer(payload,np.uint8).reshape(params.nHeight,params.nWidth)
        path=ctypes.string_at(params.pcImagePath).decode('utf-8')
        return 0 if cv2.imwrite(path,image) else 1


class TestInspector:
    def __init__(self):
        self.entered=threading.Event()
        self.release=threading.Event();self.release.set()
        self.frames=[]
        self.metadata=[]
        self.fail=False

    def inspect(self,path,folder,progress,snapshot_metadata):
        self.frames.append(cv2.imread(str(path),0).copy())
        self.metadata.append(snapshot_metadata)
        self.entered.set()
        if not self.release.wait(4):
            raise RuntimeError('Test timed out')
        if self.fail:
            raise RuntimeError('Căn chỉnh không xác nhận được 43 ROI')
        rows=[dict(roi_id=f'ROI_{i:03}',label='OK',probability_bridge=.1) for i in range(1,44)]
        return dict(report=dict(mobilenet_v2=True,success=True,executed_roi_count=43,
            counts={'OK':43,'BRIDGE':0},predictions=rows),
            preview_image=np.zeros((200,200,3),np.uint8),output_dir=str(folder))


class MobileNetQtChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.encoder=TestEncoder();self.inspector=TestInspector()
        self.factory=Mock(return_value=self.inspector)
        self.operation=SimpleNamespace(buf_lock=threading.Lock(),
            buf_save_image=ctypes.create_string_buffer(bytes([17])*4800,4800),
            st_frame_info=SimpleNamespace(nWidth=80,nHeight=60,nFrameLen=4800,
                enPixelType=0x01080001,nFrameNum=101),obj_cam=self.encoder,
            Stop_grabbing=Mock(return_value=0),Close_device=Mock(return_value=0),Start_grabbing=Mock(return_value=0))
        for target,value in [(patch.object(ui.MvCamera,'MV_CC_Initialize',return_value=0),None),
            (patch.object(ui.MvCamera,'MV_CC_Finalize',return_value=0),None),
            (patch.object(ui.QMessageBox,'critical'),None),
            (patch.object(ui,'MOBILENET_OUTPUT_ROOT',Path(self.temp.name)/'results'),None)]:
            target.start();self.addCleanup(target.stop)
        self.window=ui.MainWindow(inspector_factory=self.factory)
        self.until(lambda:self.window._model_worker is None)
        self.window.connected=self.window.grabbing=True
        self.window.camera_operation=self.operation
        self.window.btn_capture.setEnabled(self.window._capture_enabled())
        self.addCleanup(self.cleanup_window)

    def until(self,predicate):
        deadline=time.monotonic()+6
        while not predicate() and time.monotonic()<deadline:
            QTest.qWait(10)
        self.assertTrue(predicate(),'Qt worker did not finish in time')

    def cleanup_window(self):
        self.encoder.release.set();self.inspector.release.set()
        self.until(lambda:self.window._inspection_worker is None and self.window._model_worker is None)
        self.window.close();self.app.processEvents()

    def test_click_freezes_frame_and_capture_stays_locked_until_inspection_finishes(self):
        self.encoder.release.clear();self.inspector.release.clear()
        with patch.object(ui,'inspect_capture') as old,patch.object(ui,'inspect_tracking_capture') as tracking, \
             patch.object(ui,'inspect_experimental_capture') as experimental:
            QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
            self.until(self.encoder.entered.is_set)
            self.assertFalse(self.window.btn_capture.isEnabled())
            # Camera delivers an entirely new frame before the encoder resumes.
            with self.operation.buf_lock:
                ctypes.memmove(self.operation.buf_save_image,bytes([99])*4800,4800)
                self.operation.st_frame_info.nFrameNum=999
            self.encoder.release.set()
            self.until(lambda:self.inspector.entered.is_set() and not self.window._capture_io_busy)
            self.assertFalse(self.window.btn_capture.isEnabled())
            self.window.capture_image()  # Programmatic duplicate must also be blocked.
            ticks=[];QTimer.singleShot(0,lambda:ticks.append(True));QTest.qWait(20)
            self.assertTrue(ticks)
            self.assertEqual(len(self.inspector.frames),1)
            self.assertTrue(np.all(self.inspector.frames[0]==17))
            self.assertEqual(self.inspector.metadata[0]['frame_number'],101)
            self.inspector.release.set()
            self.until(lambda:self.window._inspection_worker is None)
            self.assertTrue(self.window.btn_capture.isEnabled())
            self.assertIn('43/43',self.window.result_text.text())
            QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
            self.until(lambda:self.window._inspection_worker is None)
            self.assertTrue(np.all(self.inspector.frames[1]==99))
            old.assert_not_called();tracking.assert_not_called();experimental.assert_not_called()
        self.assertEqual(self.factory.call_count,1)
        self.assertFalse(self.window.chk_tracking_xy.isEnabled())
        self.assertFalse(self.window.btn_test_rois.isEnabled())

    def test_inspection_failure_clears_old_result_and_restores_capture(self):
        self.inspector.fail=True
        self.window._result_image_for_resize=np.ones((50,50),np.uint8)
        QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
        self.until(lambda:self.window._inspection_worker is None)
        self.assertTrue(self.window.btn_capture.isEnabled())
        self.assertIsNone(self.window._result_image_for_resize)
        self.assertIn('chưa có kết luận',self.window.result_image.text())
        self.assertNotIn('OK: 43',self.window.result_text.text())

    def test_save_failure_and_missing_frame_restore_capture_without_inference(self):
        self.encoder.fail=True
        QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
        self.until(lambda:self.window._inspection_worker is None)
        self.assertTrue(self.window.btn_capture.isEnabled())
        self.assertEqual(len(self.inspector.frames),0)
        self.operation.buf_save_image=None
        QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
        self.assertTrue(self.window.btn_capture.isEnabled())
        self.assertIsNone(self.window._inspection_worker)

    def test_stop_disconnect_are_blocked_during_sdk_save_and_close_waits_for_worker(self):
        self.encoder.release.clear()
        QTest.mouseClick(self.window.btn_capture,Qt.LeftButton)
        self.until(self.encoder.entered.is_set)
        self.window.stop_camera();self.window.disconnect_camera()
        self.assertTrue(self.window.connected and self.window.grabbing)
        self.operation.Close_device.assert_not_called()
        self.window.close()
        self.assertTrue(self.window._close_after_inspection)
        self.assertIsNotNone(self.window._inspection_worker)
        self.encoder.release.set()
        self.until(lambda:self.window._inspection_worker is None and not self.window.connected)

    def test_snapshot_metadata_and_pixels_are_independent_of_live_struct(self):
        copied=snapshot_frame(self.operation)
        self.operation.st_frame_info.nWidth=1
        self.operation.st_frame_info.nFrameNum=3
        ctypes.memmove(self.operation.buf_save_image,bytes([255])*4800,4800)
        self.assertEqual(copied.st_frame_info.nWidth,80)
        self.assertEqual(copied.metadata['frame_number'],101)
        self.assertEqual(ctypes.string_at(copied.buf_save_image,4800),bytes([17])*4800)

    def test_camera_start_cannot_enable_capture_until_model_ready(self):
        self.window.close()
        release=threading.Event()
        self.addCleanup(release.set)
        def initialize():
            if not release.wait(4):
                raise RuntimeError('Test timed out')
            return self.inspector
        self.window=ui.MainWindow(inspector_factory=initialize)
        self.window.camera_operation=self.operation
        self.window.connected=True
        self.window.start_camera()
        self.assertTrue(self.window.grabbing)
        self.assertFalse(self.window.btn_capture.isEnabled())
        release.set()
        self.until(lambda:self.window._model_worker is None)
        self.assertTrue(self.window.btn_capture.isEnabled())

    def test_model_failure_blocks_capture_without_legacy_fallback(self):
        self.window.close()
        def initialize():
            raise RuntimeError('Checkpoint missing')
        self.window=ui.MainWindow(inspector_factory=initialize)
        self.until(lambda:self.window._model_worker is None)
        self.window.camera_operation=self.operation
        self.window.connected=True
        self.window.start_camera()
        self.assertFalse(self.window.btn_capture.isEnabled())
        self.assertFalse(self.window._model_ready)
        with patch.object(ui.QMessageBox,'warning'),patch.object(ui,'CaptureInspectionWorker') as old:
            self.window.capture_image()
            old.assert_not_called()
        self.assertEqual(len(self.inspector.frames),0)

    def test_close_during_model_initialization_waits_before_sdk_finalize(self):
        self.window.close()
        release=threading.Event()
        self.addCleanup(release.set)
        def initialize():
            if not release.wait(4):
                raise RuntimeError('Test timed out')
            return self.inspector
        self.window=ui.MainWindow(inspector_factory=initialize)
        ui.MvCamera.MV_CC_Finalize.reset_mock()
        self.window.close()
        ui.MvCamera.MV_CC_Finalize.assert_not_called()
        release.set()
        self.until(lambda:self.window._model_worker is None and not self.window.sdk_initialized)
        ui.MvCamera.MV_CC_Finalize.assert_called_once()


if __name__=='__main__':
    unittest.main()
