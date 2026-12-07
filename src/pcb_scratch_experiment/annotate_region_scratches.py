"""Mark the exact scratch polylines in manually labeled PCB regions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PyQt5.QtCore import QIODevice, QLockFile, QPointF, QRectF, QSaveFile, Qt
from PyQt5.QtGui import QColor, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from annotate_pcb_traces import load_session

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from annotate_pcb_scratches import PolylineView, configure_font


REGION_LABELS = ROOT/'results/pcb_trace_region_review_20261130_152556_128273_bdfaff6a/region_labels.json'
OUTPUT = ROOT/'datasets/pcb_scratch_v1/region_scratch_annotations/trace_20261130_151046_638ad269/scratches.json'
LEGACY_WIDTH = 1
INITIAL_WIDTH = 18


def check_width(width):
    if type(width) is not int or not 1 <= width <= 512:
        raise ValueError('Độ rộng nét phải là số nguyên trong khoảng 1–512 pixel.')


class ScratchStore:
    def __init__(self, labels, output):
        self.output = output
        review_bytes = labels.read_bytes()
        review = json.loads(review_bytes)
        annotation = Path(review['source_annotation'])
        self.image_path = annotation.parent/'original.bmp'
        self.name, image_bytes, image, traces = load_session(annotation)
        image_sha = hashlib.sha256(image_bytes).hexdigest()
        if (hashlib.sha256(annotation.read_bytes()).hexdigest() != review['source_annotation_sha256']
                or image_sha != review['source_image_sha256'] or self.name != review['source_image']):
            raise ValueError('Ảnh hoặc đường biên đã thay đổi so với bản xác nhận.')
        self.height, self.width = image.shape[:2]
        by_id = {row['id']: row for row in traces}
        self.regions = {}
        self.masks = {}
        for row in review['regions']:
            number = row['region_number']
            trace = by_id[row['trace_id']]
            if not trace['confirmed'] or number in self.regions:
                raise ValueError('Vùng mạch không hợp lệ.')
            polygon = np.rint(trace['points']).astype(np.int32)
            self.regions[number] = {**row, 'polygon': polygon}
            if row['label'] == 'SCRATCH':
                mask = np.zeros((self.height, self.width), np.uint8)
                cv2.fillPoly(mask, [polygon], 1)
                self.masks[number] = mask
        if not self.masks:
            raise ValueError('Không có vùng nào được xác nhận có xước.')
        self.identity = dict(schema='pcb_region_scratch_polylines_v1', image_name=self.name,
                             image_path=str(self.image_path), image_sha256=image_sha,
                             width=self.width, height=self.height, region_labels=str(labels),
                             region_labels_sha256=hashlib.sha256(review_bytes).hexdigest())
        self.lines = {number: [] for number in self.masks}
        if output.exists():
            saved = json.loads(output.read_text(encoding='utf-8'))
            if any(saved.get(k) != v for k, v in self.identity.items()) or set(saved['scratches']) != self.lines.keys():
                raise ValueError('File lưu không khớp ảnh và vùng đã xác nhận.')
            self.lines = saved['scratches']
            for number, lines in self.lines.items():
                for line in lines:
                    self.validate(number, line['points'])
                    check_width(line.get('width_px', LEGACY_WIDTH))

    def validate(self, number, points):
        array = np.asarray(points, dtype=float)
        if (array.ndim != 2 or array.shape[1] != 2 or len(array) < 2 or not np.isfinite(array).all()
                or (array < 0).any() or (array > [self.width-1, self.height-1]).any()
                or not np.any(np.diff(array, axis=0))):
            raise ValueError('Nét xước cần ít nhất hai điểm khác nhau trên ảnh.')
        rounded = np.rint(array).astype(np.int32)
        lo, hi = rounded.min(axis=0), rounded.max(axis=0)+1
        stroke = np.zeros((hi[1]-lo[1], hi[0]-lo[0]), np.uint8)
        cv2.polylines(stroke, [rounded-lo], False, 1, 1)
        region = self.masks[number][lo[1]:hi[1], lo[0]:hi[0]]
        if np.any((stroke != 0) & (region == 0)):
            raise ValueError(f'Nét vượt ra ngoài vùng {number}. Hãy vẽ phần vết xước nằm bên trong biên.')

    def save(self, number, lines):
        updated = {**self.lines, number: lines}
        payload = json.dumps({**self.identity, 'scratches': updated}, ensure_ascii=False, indent=2).encode('utf-8')
        target = QSaveFile(str(self.output))
        if not target.open(QIODevice.WriteOnly):
            raise OSError(target.errorString())
        if target.write(payload) != len(payload):
            target.cancelWriting()
            raise OSError('Không ghi đủ dữ liệu vết xước.')
        if not target.commit():
            raise OSError(target.errorString())
        self.lines = updated


class ScratchView(PolylineView):
    def __init__(self):
        super().__init__()
        self.brush_width = INITIAL_WIDTH

    @staticmethod
    def band_pen(width):
        return QPen(QColor(255, 45, 55, 140), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)

    def make_path_item(self, points):
        item = super().make_path_item(points)
        item.setPen(self.band_pen(self.brush_width))
        return item

    def set_polylines(self, lines):
        for item in self.line_items:
            self.scene().removeItem(item)
        self.line_items = []
        for line in lines:
            band = self.make_path_item(line['points'])
            band.setPen(self.band_pen(line.get('width_px', LEGACY_WIDTH)))
            center = super().make_path_item(line['points'])
            center.setZValue(2)
            self.line_items.extend((band, center))


class ScratchWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.resize(1250, 820)
        self.setWindowTitle('Đánh dấu vết xước trong vùng mạch PCB')
        self.view = ScratchView()
        self.view.show_image(store.image_path, store.width, store.height, [])
        self.view.stroke_finished.connect(self.add_stroke)
        self.region = QComboBox()
        self.region.addItems(list(store.masks))
        self.region.currentTextChanged.connect(self.refresh)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.width = QSpinBox()
        self.width.setRange(1, 512)
        self.width.setValue(INITIAL_WIDTH)
        self.width.setSuffix(' px')
        self.width.valueChanged.connect(lambda width: setattr(self.view, 'brush_width', width))
        help_text = QLabel('Vẽ đè lên vết xước: giữ chuột trái và kéo.\n'
                           'Shift + kéo để vẽ đoạn thẳng hoặc chéo.\n'
                           'Cuộn chuột để zoom, giữ chuột giữa để di chuyển.\n'
                           'Độ rộng tính trên ảnh gốc. Giữ tâm nét trong vùng đã chọn.\n'
                           'Viền cam là vùng đang đánh dấu. Nét đỏ là vết xước đã lưu.')
        help_text.setWordWrap(True)
        panel = QVBoxLayout()
        panel.addWidget(QLabel('Vùng xác nhận có xước'))
        panel.addWidget(self.region)
        panel.addWidget(QLabel('Độ rộng nét xước'))
        panel.addWidget(self.width)
        for title, action in (('Phóng vào vùng', self.focus_region), ('Xem toàn ảnh', self.view.fit_image),
                              ('Áp độ rộng cho nét cuối', self.resize_last),
                              ('Hoàn tác nét cuối', self.undo), ('Xóa nét trong vùng', self.clear)):
            button = QPushButton(title)
            button.clicked.connect(action)
            panel.addWidget(button)
        panel.addWidget(self.info)
        panel.addWidget(help_text)
        panel.addStretch()
        sidebar = QWidget()
        sidebar.setFixedWidth(255)
        sidebar.setLayout(panel)
        body = QWidget()
        layout = QHBoxLayout(body)
        layout.addWidget(self.view, 1)
        layout.addWidget(sidebar)
        self.setCentralWidget(body)
        self.boundaries = []
        self.refresh()

    def refresh(self, *_):
        selected = self.region.currentText()
        for item in self.boundaries:
            self.view.scene().removeItem(item)
        self.boundaries.clear()
        for number, data in self.store.regions.items():
            points = data['polygon'].tolist()
            path = QPainterPath(QPointF(*points[0]))
            for point in points[1:]:
                path.lineTo(QPointF(*point))
            path.closeSubpath()
            pen = QPen(QColor('#ffae32' if number == selected else '#44c97b'), 2, Qt.DashLine if number == selected else Qt.SolidLine)
            pen.setCosmetic(True)
            self.boundaries.append(self.view.scene().addPath(path, pen))
        self.view.set_polylines([line for group in self.store.lines.values() for line in group])
        progress = ' · '.join(f'{n}: {len(lines)} nét' for n, lines in self.store.lines.items())
        self.info.setText(f'{self.store.name}\n{progress}')

    def focus_region(self):
        points = self.store.regions[self.region.currentText()]['polygon']
        lo, hi = points.min(axis=0)-80, points.max(axis=0)+80
        self.view.fit_mode = False
        self.view.fitInView(QRectF(float(lo[0]), float(lo[1]), float(hi[0]-lo[0]), float(hi[1]-lo[1])),
                            Qt.KeepAspectRatio)

    def save(self, number, lines):
        try:
            self.store.save(number, lines)
        except OSError as exc:
            QMessageBox.critical(self, 'Không lưu được', str(exc))
            return
        self.refresh()
        self.statusBar().showMessage(f'Đã lưu: {self.store.output}', 6500)

    def add_stroke(self, points):
        number = self.region.currentText()
        try:
            self.store.validate(number, points)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 7000)
            return
        lines = self.store.lines[number]+[dict(id=uuid4().hex, points=points, width_px=self.width.value())]
        self.save(number, lines)

    def resize_last(self):
        number = self.region.currentText()
        lines = self.store.lines[number]
        if lines:
            self.save(number, lines[:-1]+[{**lines[-1], 'width_px': self.width.value()}])
        else:
            self.statusBar().showMessage('Vùng này chưa có nét xước.', 3500)

    def undo(self):
        number = self.region.currentText()
        if self.store.lines[number]:
            self.save(number, self.store.lines[number][:-1])

    def clear(self):
        number = self.region.currentText()
        if self.store.lines[number] and QMessageBox.question(
            self, 'Xóa nét xước', f'Xóa tất cả nét trong vùng {number}?', QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        ) == QMessageBox.Yes:
            self.save(number, [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions', type=Path, default=REGION_LABELS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    configure_font(app)
    output = args.output.resolve()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(output)+'.lock')
        lock.setStaleLockTime(0)
        if not lock.tryLock():
            raise OSError('File nét xước đang được mở trong một cửa sổ khác.')
        try:
            window = ScratchWindow(ScratchStore(args.regions.resolve(), output))
            window.show()
            return app.exec_()
        finally:
            lock.unlock()
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        QMessageBox.critical(None, 'Không mở được công cụ', str(exc))
        return 1


if __name__ == '__main__':
    sys.exit(main())
