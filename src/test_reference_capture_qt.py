"""Exercise the existing capture button with Qt's actual worker/event loop."""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

import test_2 as ui
import pcb_bridge_capture as bridge_capture


class ReferenceCaptureChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for name in ('MV_CC_Initialize', 'MV_CC_Finalize'):
            guard = patch.object(ui.MvCamera, name, return_value=0)
            guard.start()
            self.addCleanup(guard.stop)
        self.window = ui.MainWindow(reference_capture=True)
        self.window.connected = self.window.grabbing = True
        self.operation = object()
        snapshot = patch.object(ui, 'snapshot_frame', side_effect=lambda operation: operation)
        snapshot.start()
        self.addCleanup(snapshot.stop)
        self.window.camera_operation = self.operation
        self.window.btn_capture.setEnabled(True)
        self.addCleanup(self.close_window)

    def close_window(self):
        self.window.camera_operation = None
        self.window.grabbing = False
        self.window.close()
        self.app.processEvents()

    def wait_finished(self):
        deadline = time.monotonic() + 5
        while self.window._inspection_worker is not None and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNone(self.window._inspection_worker)

    def test_launch_defaults_to_mobilenet_and_explicit_modes_remain_available(self):
        self.assertEqual(ui.resolve_capture_mode([]),'inspection')
        self.assertEqual(ui.resolve_capture_mode(['--smoke-test']),'inspection')
        self.assertEqual(ui.resolve_capture_mode(['--capture-bridge']),'bridge')
        self.assertEqual(ui.resolve_capture_mode(['--capture-ok']),'ok')
        self.assertEqual(ui.resolve_capture_mode(['--inspect-pcb']),'inspection')
        with self.assertRaises(ValueError):
            ui.resolve_capture_mode(['--capture-bridge','--capture-ok'])

    def test_button_saves_reference_off_thread_without_inspection(self):
        entered, release = threading.Event(), threading.Event()
        output = Path(self.temp.name) / 'reference.bmp'
        old = Path(self.temp.name) / 'old.bmp'
        old.write_bytes(b'preserved')
        worker_threads = []

        def capture(operation):
            self.assertIs(operation, self.operation)
            worker_threads.append(threading.get_ident())
            entered.set()
            if not release.wait(3):
                raise RuntimeError('Test timed out')
            cv2.imwrite(str(output), np.zeros((120, 180), np.uint8))
            return output

        with patch.object(ui, 'capture_ok_reference', side_effect=capture) as save, \
             patch.object(ui, 'inspect_capture') as inspect, \
             patch.object(ui, 'inspect_tracking_capture') as tracking, \
             patch.object(ui, 'inspect_experimental_capture') as experimental:
            QTest.mouseClick(self.window.btn_capture, Qt.LeftButton)
            self.assertTrue(entered.wait(2))
            self.assertFalse(self.window.btn_capture.isEnabled())
            self.assertFalse(self.window.btn_disconnect.isEnabled())
            self.window.stop_camera()
            self.window.disconnect_camera()
            self.assertTrue(self.window.grabbing)
            self.assertIs(self.window.camera_operation, self.operation)
            self.window.capture_image()  # Duplicate request is ignored.
            ticks = []
            QTimer.singleShot(0, lambda: ticks.append(True))
            QTest.qWait(30)
            self.assertTrue(ticks, 'UI event loop stalled during capture')
            release.set()
            self.wait_finished()
            save.assert_called_once_with(self.operation)
            inspect.assert_not_called()
            tracking.assert_not_called()
            experimental.assert_not_called()
        self.assertNotEqual(worker_threads[0], threading.get_ident())
        self.assertIn('180 × 120', self.window.result_text.text())
        self.assertIn(str(output), self.window.status.text())
        self.assertTrue(self.window.btn_capture.isEnabled())
        self.assertEqual(old.read_bytes(), b'preserved')

    def test_capture_failure_restores_controls(self):
        with patch.object(ui, 'capture_ok_reference', side_effect=RuntimeError('SDK failed')), \
             patch.object(ui.QMessageBox, 'critical') as error:
            QTest.mouseClick(self.window.btn_capture, Qt.LeftButton)
            self.wait_finished()
            error.assert_called_once()
        self.assertIn('SDK failed', self.window.status.text())
        self.assertTrue(self.window.btn_capture.isEnabled())
        self.assertTrue(self.window.btn_disconnect.isEnabled())

    def test_bridge_capture_saves_separately_without_inspection(self):
        self.window.bridge_capture = True
        self.window.capture_subject = 'PCB BRIDGE'
        root = Path(self.temp.name)/'bridge_sources'

        def save_live_frame(operation, directory):
            self.assertIs(operation, self.operation)
            self.assertTrue(directory.is_relative_to(root))
            path = directory/'PCB_test.bmp'
            self.assertTrue(cv2.imwrite(str(path), np.zeros((120,180),np.uint8)))
            return path

        with patch.object(bridge_capture, 'BRIDGE_SOURCE_DIR', root), \
             patch.object(bridge_capture, 'save_frame', side_effect=save_live_frame) as save, \
             patch.object(ui, 'capture_ok_reference') as ok, \
             patch.object(ui, 'CaptureInspectionWorker') as inspection:
            for _ in range(2):
                QTest.mouseClick(self.window.btn_capture, Qt.LeftButton)
                self.wait_finished()
            self.assertEqual(save.call_count, 2)
            self.assertEqual(len(list(root.glob('capture_*/PCB_test.bmp'))),2)
            ok.assert_not_called()
            inspection.assert_not_called()
        self.assertIn('PCB BRIDGE', self.window.status.text())
        self.assertIn(str(root), self.window.status.text())
        self.assertIn('180 × 120', self.window.status.text())

    def test_model_not_ready_never_runs_legacy_worker(self):
        self.window.reference_capture = False
        with patch.object(ui, 'capture_ok_reference') as reference, \
             patch.object(ui, 'CaptureInspectionWorker') as legacy, \
             patch.object(ui.QMessageBox, 'warning') as warning:
            QTest.mouseClick(self.window.btn_capture, Qt.LeftButton)
            reference.assert_not_called()
            legacy.assert_not_called()
            warning.assert_called_once()


if __name__ == '__main__':
    unittest.main()
