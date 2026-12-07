"""Test manual actions, resume and safe CSV writes using disposable images."""

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

import label_bridge_candidates as tool


class ManualLabelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        tool.configure_font(cls.app)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.images=root/'candidates'
        pcb=self.images/'PCB_test'
        pcb.mkdir(parents=True)
        for index in range(1,4):
            cv2.imwrite(str(pcb/f'ROI_{index:03}.png'),np.full((100,240),index*35,np.uint8))
        self.csv=root/'annotations/labels.csv'
        self.original={p:tool.digest(p) for p in self.images.rglob('*.png')}
        self.store=tool.LabelStore(self.images,self.csv)
        self.addCleanup(lambda:self.store.close())

    def window(self):
        window=tool.LabelWindow(self.store)
        window.show()
        self.app.processEvents()
        self.addCleanup(window.close)
        return window

    def test_navigation_never_assigns_labels(self):
        window=self.window()
        self.assertIn('PCB_test',window.heading.text())
        self.assertIn('ROI_001',window.heading.text())
        self.assertLessEqual(window.width(),1200)
        QTest.mouseClick(window.next,Qt.LeftButton)
        self.assertEqual(window.index,1)
        QTest.mouseClick(window.previous,Qt.LeftButton)
        self.assertEqual(window.index,0)
        self.assertTrue(all(not r['label'] for r in self.store.rows))
        self.assertEqual(self.original,{p:tool.digest(p) for p in self.original})

    def test_old_and_new_batches_have_distinct_default_csv_paths(self):
        old_images,old_csv=tool.resolve_inputs()
        new_images,new_csv=tool.resolve_inputs(batch='new')
        self.assertEqual(old_images,tool.DEFAULT_IMAGES)
        self.assertEqual(new_images,tool.NEW_IMAGES)
        self.assertEqual(old_csv,tool.LABEL_ROOT/tool.DEFAULT_IMAGES.name/'labels.csv')
        self.assertEqual(new_csv,tool.LABEL_ROOT/tool.NEW_IMAGES.name/'labels.csv')
        self.assertNotEqual(old_csv,new_csv)
        self.assertEqual(tool.resolve_inputs(images=tool.NEW_IMAGES),(new_images,new_csv))
        with self.assertRaises(ValueError):
            tool.resolve_inputs(batch='new',images=self.images)

    def test_two_batches_save_and_resume_independently(self):
        self.store.assign(0,'OK')
        old_bytes=self.csv.read_bytes()
        images=self.images.parent/'new_batch'
        pcb=images/'PCB_new'
        pcb.mkdir(parents=True)
        cv2.imwrite(str(pcb/'ROI_001.png'),np.full((100,240),75,np.uint8))
        new_csv=self.csv.parent/'new_batch/labels.csv'
        newer=tool.LabelStore(images,new_csv)
        try:
            newer.assign(0,'UNCERTAIN')
        finally:
            newer.close()
        resumed=tool.LabelStore(images,new_csv)
        try:
            self.assertEqual(resumed.rows[0]['pcb'],'PCB_new')
            self.assertEqual(resumed.rows[0]['roi_id'],'ROI_001')
            self.assertEqual(resumed.rows[0]['label'],'UNCERTAIN')
            self.assertEqual(self.csv.read_bytes(),old_bytes)
            window=tool.LabelWindow(resumed)
            try:
                self.assertIn('PCB_new',window.heading.text())
                self.assertIn('ROI_001',window.heading.text())
                self.assertTrue(window.buttons['UNCERTAIN'].isChecked())
            finally:
                window.close()
        finally:
            resumed.close()

    def test_manual_buttons_save_three_classes_and_resume(self):
        window=self.window()
        QTest.mouseClick(window.buttons['OK'],Qt.LeftButton)
        QTest.mouseClick(window.next,Qt.LeftButton)
        QTest.mouseClick(window.buttons['BRIDGE'],Qt.LeftButton)
        self.store.close()
        resumed=tool.LabelStore(self.images,self.csv)
        try:
            self.assertEqual([r['label'] for r in resumed.rows],['OK','BRIDGE',''])
            self.assertEqual(resumed.first_unlabeled(),2)
        finally:
            resumed.close()
        # Re-open a fresh active window for the final manual choice.
        window.close()
        self.store=tool.LabelStore(self.images,self.csv)
        window=self.window()
        self.assertEqual(window.index,2)
        QTest.mouseClick(window.buttons['UNCERTAIN'],Qt.LeftButton)
        with self.csv.open(encoding='utf-8-sig',newline='') as stream:
            records=list(csv.DictReader(stream))
        self.assertEqual([r['label'] for r in records],['OK','BRIDGE','UNCERTAIN'])
        self.assertTrue(all(r['labeled_at'] for r in records))
        self.assertTrue(list((self.csv.parent/'backups').glob('*.csv')))
        self.assertEqual(self.original,{p:tool.digest(p) for p in self.original})

    def test_csv_write_failure_preserves_old_label_and_reports_error(self):
        window=self.window()
        previous=self.csv.read_bytes()
        with patch.object(tool.os,'replace',side_effect=PermissionError('CSV is open in Excel')), \
             patch.object(tool.QMessageBox,'critical') as message:
            QTest.mouseClick(window.buttons['BRIDGE'],Qt.LeftButton)
            message.assert_called_once()
        self.assertEqual(self.csv.read_bytes(),previous)
        self.assertEqual(self.store.rows[0]['label'],'')
        self.assertFalse(window.buttons['BRIDGE'].isChecked())

    def test_external_csv_changes_are_not_overwritten(self):
        with self.csv.open('ab') as stream:
            stream.write(b'\n')
        changed=self.csv.read_bytes()
        with self.assertRaisesRegex(RuntimeError,'CSV'):
            self.store.assign(0,'OK')
        self.assertEqual(self.csv.read_bytes(),changed)

    def test_second_writer_is_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'CSV'):
            tool.LabelStore(self.images,self.csv)

    def test_invalid_label_or_changed_image_does_not_assign(self):
        with self.assertRaises(ValueError):
            self.store.assign(0,'AUTO_OK')
        with self.store.paths[0].open('ab') as stream:
            stream.write(b'changed test image')
        with self.assertRaisesRegex(RuntimeError,'Ảnh'):
            self.store.assign(0,'BRIDGE')
        self.assertEqual(self.store.rows[0]['label'],'')


if __name__=='__main__':
    unittest.main()
