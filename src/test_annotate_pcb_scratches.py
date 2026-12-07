"""Synthetic-only checks for original-pixel coordinates and resumable JSON."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from annotate_pcb_scratches import AnnotationStore, PolylineView, sha
from label_bridge_candidates import configure_font


class AnnotationStoreChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        data = root/'dataset'
        data.mkdir()
        self.csv = data/'labels.csv'
        self.json = root/'annotations/annotations.json'
        rows = []
        for i, label in enumerate(('SCRATCH', 'NO_SCRATCH')):
            path = data/f'original_{i}.bmp'
            Image.new('L', (480, 320), 80+i).save(path)
            rows.append(dict(image_id=str(i), label=label, source_path=str(path),
                             source_sha256=sha(path), width=480, height=320))
        with self.csv.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.csv_before = sha(self.csv)

    def store(self):
        store = AnnotationStore(self.csv, self.json)
        self.addCleanup(store.close)
        return store

    def test_empty_json_and_no_scratch_are_not_auto_annotated(self):
        store = self.store()
        self.assertFalse(store.document['completed'])
        self.assertEqual(store.scratch_indices, [0])
        self.assertEqual(store.document['images'][1]['annotation_status'], 'not_required')
        self.assertEqual(store.document['images'][1]['polylines'], [])
        with self.assertRaises(ValueError):
            store.add_polyline(1, [[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            store.complete()

    def test_multiline_float_coordinates_resume_undo_clear_and_complete(self):
        store = self.store()
        first = [[100.5, 150.25], [180.125, 200.75]]
        store.add_polyline(0, first)
        store.add_polyline(0, [[2, 3], [4, 5], [10.75, 18]])
        store.close()
        resumed = self.store()
        lines = resumed.document['images'][0]['polylines']
        self.assertEqual(lines[0]['points'], first)
        self.assertEqual(len(lines), 2)
        resumed.set_polylines(0, lines[:-1])
        resumed.complete()
        self.assertTrue(resumed.document['completed'])
        resumed.set_polylines(0, [])
        self.assertFalse(resumed.document['completed'])
        self.assertEqual(resumed.document['images'][0]['annotation_status'], 'pending')
        self.assertEqual(sha(self.csv), self.csv_before)

    def test_out_of_bounds_and_external_modification_do_not_overwrite_json(self):
        store = self.store()
        before = self.json.read_bytes()
        for points in ([[0, 0], [480, 2]], [[0, 0], [1, float('nan')]], [[1, 1], [1, 1]]):
            with self.assertRaises(ValueError):
                store.add_polyline(0, points)
            self.assertEqual(self.json.read_bytes(), before)
        self.json.write_bytes(before+b'\n')
        with self.assertRaises(ValueError):
            store.add_polyline(0, [[1, 2], [3, 4]])
        self.assertEqual(self.json.read_bytes(), before+b'\n')

    def test_new_dataset_annotation_subfolder_is_separate_and_resumable(self):
        path = self.csv.parent/'annotations/annotations.json'
        store = AnnotationStore(self.csv, path)
        try:
            store.add_polyline(0, [[10.25, 20.5], [100.5, 120.75]])
        finally:
            store.close()
        resumed = AnnotationStore(self.csv, path)
        try:
            self.assertEqual(resumed.document['images'][0]['polylines'][0]['points'],
                             [[10.25, 20.5], [100.5, 120.75]])
        finally:
            resumed.close()
        self.assertEqual(sha(self.csv), self.csv_before)
        with self.assertRaises(ValueError):
            AnnotationStore(self.csv, self.csv.parent/'summary.json')


class OriginalCoordinateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_font(cls.app)
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)/'synthetic_full_resolution.bmp'
        Image.new('L', (5472, 3648), 100).save(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.view = PolylineView()
        self.view.resize(1000, 700)
        self.view.show()
        self.view.show_image(self.path, 5472, 3648, [])
        self.app.processEvents()
        self.addCleanup(self.view.close)
        self.strokes = []
        self.view.stroke_finished.connect(self.strokes.append)

    def draw_line(self, start, end):
        QTest.mousePress(self.view.viewport(), Qt.LeftButton, pos=start)
        QTest.mouseMove(self.view.viewport(), QPoint((start.x()+end.x())//2, (start.y()+end.y())//2))
        QTest.mouseRelease(self.view.viewport(), Qt.LeftButton, pos=end)
        self.app.processEvents()

    def check_mapping(self, start, end):
        transform = self.view.viewportTransform()
        expected = [[(p.x()-transform.dx())/transform.m11(),
                     (p.y()-transform.dy())/transform.m22()] for p in (start, end)]
        self.draw_line(start, end)
        self.assertGreaterEqual(len(self.strokes[-1]), 2)
        for actual, target in [(self.strokes[-1][0], expected[0]), (self.strokes[-1][-1], expected[1])]:
            self.assertAlmostEqual(actual[0], target[0], places=6)
            self.assertAlmostEqual(actual[1], target[1], places=6)
            self.assertTrue(0 <= actual[0] <= 5471 and 0 <= actual[1] <= 3647)

    def test_fit_to_window_coordinates_are_original_pixels(self):
        self.assertLess(self.view.transform().m11(), 1.)
        self.check_mapping(QPoint(250, 220), QPoint(500, 380))
        # A 250px display displacement spans >1000 original pixels at fit scale.
        self.assertGreater(self.strokes[-1][-1][0]-self.strokes[-1][0][0], 1000)

    def test_zoom_and_scroll_pan_preserve_original_coordinates(self):
        self.view.fit_mode = False
        self.view.resetTransform()
        self.view.scale(2.5, 2.5)
        self.view.centerOn(QPointF(2600, 1700))
        self.app.processEvents()
        self.check_mapping(QPoint(350, 250), QPoint(600, 400))
        # Pan by the actual mouse gesture, then draw again.
        QTest.mousePress(self.view.viewport(), Qt.MiddleButton, pos=QPoint(500, 350))
        QTest.mouseMove(self.view.viewport(), QPoint(600, 400))
        QTest.mouseRelease(self.view.viewport(), Qt.MiddleButton, pos=QPoint(600, 400))
        self.app.processEvents()
        self.assertEqual(len(self.strokes), 1)
        self.check_mapping(QPoint(350, 250), QPoint(600, 400))
        self.assertAlmostEqual(self.strokes[-1][-1][0]-self.strokes[-1][0][0], 100.)

    def test_space_left_pan_does_not_create_a_stroke(self):
        self.view.fit_mode = False
        self.view.scale(4, 4)
        self.view.centerOn(2500, 1700)
        QTest.keyPress(self.view, Qt.Key_Space)
        QTest.mousePress(self.view.viewport(), Qt.LeftButton, pos=QPoint(500, 350))
        QTest.mouseMove(self.view.viewport(), QPoint(550, 390))
        QTest.mouseRelease(self.view.viewport(), Qt.LeftButton, pos=QPoint(550, 390))
        QTest.keyRelease(self.view, Qt.Key_Space)
        self.assertEqual(self.strokes, [])

    def test_click_without_drag_does_not_save_a_polyline(self):
        self.draw_line(QPoint(400, 300), QPoint(400, 300))
        self.assertEqual(self.strokes, [])

    def test_shift_drag_ignores_mouse_wobble_and_keeps_original_endpoints(self):
        for zoom in (None, 2.5):
            with self.subTest(zoom=zoom):
                if zoom is not None:
                    self.view.fit_mode = False
                    self.view.resetTransform()
                    self.view.scale(zoom, zoom)
                    self.view.centerOn(2600, 1700)
                    self.app.processEvents()
                start, end = QPoint(300, 250), QPoint(600, 400)
                transform = self.view.viewportTransform()
                expected = [[(p.x()-transform.dx())/transform.m11(),
                             (p.y()-transform.dy())/transform.m22()] for p in (start, end)]
                QTest.mousePress(self.view.viewport(), Qt.LeftButton, Qt.ShiftModifier, start)
                QTest.mouseMove(self.view.viewport(), QPoint(350, 350))
                QTest.mouseMove(self.view.viewport(), QPoint(500, 220))
                QTest.mouseRelease(self.view.viewport(), Qt.LeftButton, Qt.ShiftModifier, end)
                self.assertEqual(len(self.strokes[-1]), 2)
                for actual, target in zip(self.strokes[-1], expected):
                    self.assertAlmostEqual(actual[0], target[0], places=6)
                    self.assertAlmostEqual(actual[1], target[1], places=6)


if __name__ == '__main__':
    unittest.main()
