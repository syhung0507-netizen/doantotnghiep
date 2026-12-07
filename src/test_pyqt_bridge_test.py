"""Offline PyQt controls/worker tests. No physical camera frames are acquired."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import QPoint
from PyQt5.QtTest import QSignalSpy
from PyQt5.QtWidgets import QApplication, QDialog

import bridge_test_qt as bridge
import test_2 as ui
from test_bridge_without_orb_checks import roi_document


class QtBridgeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='pyqt_bridge_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.board = np.full((450, 600, 3), 30, np.uint8)
        self.crop = self.root/'crop.png'
        bridge.experiment.write_image(self.crop, self.board)
        self.document = roi_document(self.crop, self.board.shape)
        self.roi_path = self.root/'rois.json'
        bridge.experiment.detector.json_write(self.roi_path, self.document)
        guard = patch.object(cv2, 'ORB_create', side_effect=AssertionError('Experimental mode must not call ORB'))
        guard.start()
        self.addCleanup(guard.stop)

    def window(self):
        init = patch.object(ui.MvCamera, 'MV_CC_Initialize', return_value=0)
        fini = patch.object(ui.MvCamera, 'MV_CC_Finalize', return_value=0)
        init.start(); fini.start()
        self.addCleanup(init.stop); self.addCleanup(fini.stop)
        window = ui.MainWindow(reference_capture=True)
        self.addCleanup(window.close)
        return window

    def test_identical_crop_reuses_roi_and_rebinds_new_path(self):
        new = bridge.compatible_roi_provider(self.roi_path)(self.board, self.root/'new.png', bridge.experiment.pair_scope()['required_roi_ids'])
        self.assertEqual(new['source_image'], str((self.root/'new.png').resolve()))
        self.assertEqual(new['rois'], self.document['rois'])
        self.assertEqual(new['reuse_policy'], 'identical_crop_pixels_only_no_registration')

    def test_same_dimensions_changed_pixels_do_not_reuse_roi(self):
        changed = self.board.copy()
        changed[20, 20] = 200
        with self.assertRaisesRegex(ValueError, 'ROI_COORDINATES_DIFFER'):
            bridge.compatible_roi_provider(self.roi_path)(changed, self.root/'new.png', bridge.experiment.pair_scope()['required_roi_ids'])

    def test_different_crop_dimensions_do_not_reuse_roi(self):
        with self.assertRaisesRegex(ValueError, 'ROI_COORDINATES_DIFFER'):
            bridge.compatible_roi_provider(self.roi_path)(self.board[:400], self.root/'new.png', bridge.experiment.pair_scope()['required_roi_ids'])

    def test_adapter_runs_actual_29_pairs_with_compatible_roi(self):
        messages = []
        result = bridge.inspect_experimental_capture(self.crop, self.roi_path, progress=messages.append,
                    input_mode='cropped', output_root=self.root/'results')
        report = result['report']
        self.assertEqual(report['executed_pair_count'], 29)
        self.assertFalse(report['orb_registration']['performed'])
        self.assertTrue(report['experimental'])
        self.assertFalse(result['roi_required'])
        self.assertTrue(messages)
        self.assertEqual(report['excluded_roi_ids'], [30,31,32])
        self.assertTrue((Path(result['output_dir'])/'report.md').is_file())

    def test_capture_worker_default_uses_main_pipeline(self):
        worker = ui.CaptureInspectionWorker(object(), str(self.root), (600, 450))
        completed = QSignalSpy(worker.completed)
        with patch.object(ui, 'save_frame', return_value=self.crop), \
             patch.object(ui, 'inspect_capture', return_value={'main':True}) as main, \
             patch.object(ui, 'inspect_experimental_capture', side_effect=AssertionError('Must stay opt-in')):
            worker.run()
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0][0], {'main':True})
        self.assertEqual(main.call_count, 1)
        self.assertIsNone(worker.operation)

    def test_capture_worker_experimental_mode_preserves_save_frame(self):
        operation = object()
        worker = ui.CaptureInspectionWorker(operation, str(self.root), (600,450), experimental=True)
        completed, saved = QSignalSpy(worker.completed), QSignalSpy(worker.capture_saved)
        with patch.object(ui, 'save_frame', return_value=self.crop) as save, \
             patch.object(ui, 'inspect_experimental_capture', return_value={'experimental':True}) as run, \
             patch.object(ui, 'inspect_capture', side_effect=AssertionError('No main/ORB pipeline')):
            worker.run()
        save.assert_called_once_with(operation, str(self.root))
        self.assertEqual(len(saved), 1)
        self.assertEqual(len(completed), 1)
        self.assertEqual(run.call_count, 1)

    def test_capture_failure_does_not_run_inspection(self):
        worker = ui.CaptureInspectionWorker(object(), str(self.root), (600,450), experimental=True)
        failed = QSignalSpy(worker.failed)
        with patch.object(ui, 'save_frame', side_effect=RuntimeError('SDK save failed')), \
             patch.object(ui, 'inspect_experimental_capture') as run:
            worker.run()
        self.assertEqual(failed[0][0]['stage'], 'capture')
        self.assertIn('SDK save failed', failed[0][0]['message'])
        run.assert_not_called()

    def test_inspection_failure_retains_capture_event(self):
        worker = ui.CaptureInspectionWorker(object(), str(self.root), (600,450), experimental=True)
        failed, saved = QSignalSpy(worker.failed), QSignalSpy(worker.capture_saved)
        with patch.object(ui, 'save_frame', return_value=self.crop), \
             patch.object(ui, 'inspect_experimental_capture', side_effect=OSError('Report write failed')):
            worker.run()
        self.assertEqual(len(saved), 1)
        self.assertEqual(failed[0][0]['stage'], 'inspection')

    def test_mode_is_off_by_default_and_roi_button_is_guarded(self):
        window = self.window()
        self.assertFalse(window.chk_bridge_test.isChecked())
        self.assertFalse(window.btn_test_rois.isEnabled())
        self.assertFalse(window.btn_load_test_rois.isEnabled())
        window.chk_bridge_test.setChecked(True)
        self.assertFalse(window.btn_test_rois.isEnabled())

    def test_gui_displays_all_counts_and_candidate_ids(self):
        window = self.window()
        window.chk_bridge_test.setChecked(True)
        window._accept_inspection_result = True
        report = dict(experimental=True, executed_pair_count=29,
                      pair_counts=dict(bridge_candidate=1,no_connection_observed=27,insufficient_data=1), reason=None)
        result = dict(report=report,preview_image=self.board,roi_image=self.board,crop_path=str(self.crop),
                      candidate_pair_ids=['P_24_25'],insufficient_pair_ids=['P_01_02'],output_dir=str(self.root))
        window._on_inspection_completed(result)
        text = window.result_text.text()
        self.assertIn('bridge_candidate: 1', text)
        self.assertIn('no_connection_observed: 27', text)
        self.assertIn('insufficient_data: 1', text)
        self.assertIn('P_24_25', text)
        self.assertTrue(window.btn_test_rois.isEnabled())
        self.assertTrue(window.btn_load_test_rois.isEnabled())

    def test_load_saved_roi_uses_file_picker_and_worker_entry(self):
        window = self.window()
        window.chk_bridge_test.setChecked(True)
        window._accept_inspection_result = True
        window._test_crop_path = str(self.crop)
        window._test_crop_image = self.board
        with patch.object(ui.QFileDialog,'getOpenFileName',return_value=(str(self.roi_path),'ROI JSON')), \
             patch.object(window,'_start_test_analysis') as start:
            window.load_test_rois()
        start.assert_called_once_with(str(self.roi_path))

    def test_result_image_refits_when_result_text_changes_layout(self):
        window = self.window()
        window.show()
        self.app.processEvents()
        window.show_image(np.zeros((1000,1000,3),np.uint8),window.result_image)
        window.result_text.setText('\n'.join(['Kết quả thử nghiệm']*6))
        for _ in range(4):
            self.app.processEvents()
        pixmap = window.result_image.pixmap()
        self.assertLessEqual(pixmap.width(),window.result_image.width())
        self.assertLessEqual(pixmap.height(),window.result_image.height())

    def test_roi_dialog_can_cancel_undo_and_map_native_pixels(self):
        dialog = bridge.CropRoiDialog(self.board, self.crop)
        self.addCleanup(dialog.close)
        sx, sy = dialog.canvas.width()/600, dialog.canvas.height()/450
        dialog.canvas.pending = (round(20*sx),round(60*sy),round(38*sx),round(78*sy))
        box = dialog.canvas.native_box(1)
        self.assertEqual(box['id'],1)
        for key, value in dict(x=20,y=60,width=18,height=18).items():
            self.assertLessEqual(abs(box[key]-value),2)
        dialog.accept_box()
        self.assertEqual(len(dialog.boxes),1)
        dialog.undo_box()
        self.assertEqual(dialog.boxes,[])
        dialog.reject()
        self.assertEqual(dialog.result(),QDialog.Rejected)

    def test_complete_roi_dialog_keeps_only_retained_and_context_ids(self):
        dialog = bridge.CropRoiDialog(self.board, self.crop)
        self.addCleanup(dialog.close)
        for box in self.document['rois']:
            sx, sy = dialog.canvas.width()/600, dialog.canvas.height()/450
            dialog.canvas.pending = (round(box['x']*sx),round(box['y']*sy),
                                    round((box['x']+box['width'])*sx),round((box['y']+box['height'])*sy))
            dialog.accept_box()
        self.assertEqual(dialog.result(),QDialog.Accepted)
        doc = dialog.document()
        self.assertEqual([r['id'] for r in doc['rois']], list(range(1,30))+[33,34])
        bridge.experiment.validate_crop_rois(doc,self.crop,self.board.shape,bridge.experiment.pair_scope()['required_roi_ids'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
