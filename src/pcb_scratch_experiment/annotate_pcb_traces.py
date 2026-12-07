"""Offline OpenCV trace proposals and manual polyline annotation for PCB BMPs."""

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QListWidget, QMainWindow, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'datasets/pcb_scratch_v1/trace_annotations'
SCHEMA = 'pcb_trace_polylines_v1'


def decode_bmp(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if data[:2] != b'BM' or image is None or image.dtype != np.uint8 or (
        image.ndim != 2 and (image.ndim != 3 or image.shape[2] not in (3, 4))
    ):
        raise ValueError('Cần ảnh BMP 8 bit mỗi kênh, xám hoặc màu.')
    return image


def make_trace(points, width, origin):
    return dict(id=uuid4().hex, points=points, width_px=width, origin=origin, confirmed=False)


def detect_traces(original):
    """Pair parallel edges with a coherent strip between them. Every result is a proposal."""
    h, w = original.shape[:2]
    scale = min(1, 1800 / max(w, h))
    im = cv2.resize(original, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    lab = (cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32) if im.ndim == 3
           else im[:, :, None].astype(np.float32))
    smooth = cv2.GaussianBlur(lab[:, :, 0], (5, 5), 1)
    local = cv2.GaussianBlur(smooth, (0, 0), 21)
    normalized = np.clip(128 + 1.6 * (smooth - local), 0, 255).astype(np.uint8)
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(normalized)[0]
    if detected is None:
        return []
    segments = detected.reshape(-1, 2, 2)
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    picked = np.flatnonzero(lengths >= 17)
    picked = picked[np.argsort(-lengths[picked])][:1800]
    segments, lengths, delta = segments[picked], lengths[picked], delta[picked]
    directions = delta / lengths[:, None]
    centers = segments.mean(axis=1)
    candidates = []
    for i, (a, b) in enumerate(segments):
        u = directions[i]
        normal = np.array([-u[1], u[0]], np.float32)
        offset = (centers[i+1:] - a) @ normal
        parallel = directions[i+1:] @ u < -math.cos(math.radians(11))
        near = np.flatnonzero(parallel & (np.abs(offset) >= 3) & (np.abs(offset) <= 65)) + i + 1
        for j in near:
            along = (segments[j] - a) @ u
            start, end = max(0., min(along)), min(lengths[i], max(along))
            span = end - start
            width = abs(float(offset[j-i-1]))
            if span < max(17., .48*min(lengths[i], lengths[j]), 2.2*width):
                continue
            # Sample the other edge on the overlapping interval, preserving slight taper.
            t = np.linspace(start, end, 19, dtype=np.float32)
            left = a + t[:, None]*u
            fraction = (t - along[0]) / (along[1] - along[0])
            right = segments[j, 0] + fraction[:, None]*(segments[j, 1]-segments[j, 0])
            gap = right - left
            sample_points = np.concatenate((left + .5*gap, left - .3*gap, right + .3*gap))
            if (sample_points < 0).any() or (sample_points >= [im.shape[1]-1, im.shape[0]-1]).any():
                continue
            sampled = cv2.remap(lab, sample_points[:, 0:1].copy(), sample_points[:, 1:2].copy(), cv2.INTER_LINEAR)
            inside, outside1, outside2 = np.split(sampled.reshape(57, -1), 3)
            v1, v2 = inside - outside1, inside - outside2
            # On Mono8 cameras this reduces to same-polarity grayscale contrast.
            supported = ((v1*v2).sum(axis=1) > 0) & (np.minimum(np.linalg.norm(v1, axis=1),
                         np.linalg.norm(v2, axis=1)) >= 7)
            support = float(np.mean(supported))
            if support >= .63:
                center = (left + right)/2
                candidates.append((span*support, i, j, center[[0, -1]], width))
    proposals, used = [], set()
    sx, sy = w / im.shape[1], h / im.shape[0]
    for _, i, j, points, width in sorted(candidates, key=lambda item: -item[0]):
        if i in used or j in used:
            continue
        used.update((i, j))
        xy = (points + .5) * [sx, sy] - .5
        xy = np.clip(xy, [0, 0], [w-1, h-1])
        proposals.append(make_trace(xy.tolist(), max(1, round(width*(sx+sy)/2)), 'opencv'))
    return proposals


def validate_traces(traces, width, height):
    ids = set()
    for trace in traces:
        points = np.asarray(trace['points'], dtype=float)
        if (trace['id'] in ids or trace['origin'] not in ('opencv', 'manual') or
                type(trace['confirmed']) is not bool or type(trace['width_px']) is not int or
                not 1 <= trace['width_px'] <= max(width, height) or points.ndim != 2 or
                points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all() or
                (points < 0).any() or (points > [width-1, height-1]).any() or
                not np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) > 0)):
            raise ValueError('Dữ liệu đường mạch không hợp lệ.')
        ids.add(trace['id'])


def save_session(root, name, data, image, traces):
    h, w = image.shape[:2]
    validate_traces(traces, w, h)
    root.mkdir(parents=True, exist_ok=True)
    key = f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    staging = root / ('.trace_writing_' + key)
    destination = root / ('trace_' + key)
    staging.mkdir()
    try:
        (staging/'original.bmp').write_bytes(data)
        for state, filename in ((True, 'confirmed_mask.png'), (False, 'pending_mask.png')):
            mask = np.zeros((h, w), np.uint8)
            for trace in traces:
                if trace['confirmed'] == state:
                    points = np.rint(trace['points']).astype(np.int32)
                    cv2.polylines(mask, [points], False, 255, trace['width_px'], cv2.LINE_8)
            if not cv2.imwrite(str(staging/filename), mask):
                raise OSError(f'Không ghi được {filename}')
        document = dict(schema=SCHEMA, original_filename=name, original_file='original.bmp',
                        original_sha256=hashlib.sha256(data).hexdigest(), width=w, height=h,
                        coordinate_system='Original BMP pixels, x right, y down, widths in pixels',
                        confirmed_mask='confirmed_mask.png', pending_mask='pending_mask.png', traces=traces)
        (staging/'annotation.json').write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
        staging.rename(destination)
    except Exception:
        # Only clean artifacts created by this save; completed versions are untouched.
        for part in staging.iterdir():
            part.unlink()
        staging.rmdir()
        raise
    return destination


def load_session(path):
    document = json.loads(path.read_text(encoding='utf-8'))
    if document['schema'] != SCHEMA or document['original_file'] != 'original.bmp':
        raise ValueError('File annotation không đúng định dạng công cụ đường mạch.')
    data = (path.parent/'original.bmp').read_bytes()
    if hashlib.sha256(data).hexdigest() != document['original_sha256']:
        raise ValueError('Checksum bản BMP đi kèm không khớp.')
    image = decode_bmp(data)
    h, w = image.shape[:2]
    if (w, h) != (document['width'], document['height']):
        raise ValueError('Kích thước BMP đi kèm không khớp.')
    validate_traces(document['traces'], w, h)
    return document['original_filename'], data, image, document['traces']


class TraceView(QGraphicsView):
    def __init__(self, editor):
        super().__init__(QGraphicsScene())
        self.scene().setParent(self)
        self.editor = editor
        self.overlay = []
        self.draft = []
        self.cursor_point = None
        self.pan = None
        self.vertex = None
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.Antialiasing)
        self.setBackgroundBrush(QColor('#22272d'))

    def show_bmp(self, data, w, h):
        pixmap = QPixmap()
        if not pixmap.loadFromData(data, 'BMP') or (pixmap.width(), pixmap.height()) != (w, h):
            raise ValueError('Qt không hiển thị được BMP gốc.')
        self.scene().clear()
        self.overlay.clear()
        self.draft.clear()
        self.cursor_point = None
        self.pan = self.vertex = None
        self.scene().addPixmap(pixmap)
        self.scene().setSceneRect(0, 0, w, h)
        self.fit_image()

    def fit_image(self):
        if self.editor.image is not None:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def refresh(self):
        for item in self.overlay:
            self.scene().removeItem(item)
        self.overlay.clear()
        for i, trace in enumerate(self.editor.traces):
            selected = i == self.editor.selected()
            color = QColor('#40ff53' if trace['confirmed'] else '#9cd676')
            self.draw_path(trace['points'], color, trace['width_px'], not trace['confirmed'], selected)
            if selected:
                radius = 5 / max(.001, self.transform().m11())
                for x, y in trace['points']:
                    pen = QPen(QColor('#ffffff'))
                    pen.setCosmetic(True)
                    item = self.scene().addEllipse(x-radius, y-radius, 2*radius, 2*radius, pen)
                    item.setZValue(4)
                    self.overlay.append(item)
        if self.draft:
            points = self.draft + ([self.cursor_point] if self.cursor_point is not None else [])
            self.draw_path(points, QColor('#d7ff97'), self.editor.width.value(), True, True)

    def draw_path(self, points, color, width, pending, selected):
        path = QPainterPath(QPointF(*points[0]))
        for point in points[1:]:
            path.lineTo(QPointF(*point))
        tint = QColor(color)
        tint.setAlpha(62 if selected else 42)
        under = QPen(tint, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        self.overlay.append(self.scene().addPath(path, under))
        pen = QPen(color, 3 if selected else 2, Qt.DashLine if pending else Qt.SolidLine)
        pen.setCosmetic(True)
        self.overlay.append(self.scene().addPath(path, pen))

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        if .025 < self.transform().m11()*factor < 24:
            self.scale(factor, factor)
            self.refresh()
        event.accept()

    def image_point(self, pos):
        point = self.mapToScene(pos)
        rect = self.sceneRect()
        return [point.x(), point.y()] if (0 <= point.x() <= rect.width()-1 and
                                         0 <= point.y() <= rect.height()-1) else None

    def mousePressEvent(self, event):
        if self.editor.image is None:
            return
        if event.button() == Qt.MiddleButton:
            self.pan = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.RightButton and self.editor.adding:
            self.editor.finish_trace()
            return
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        point = self.image_point(event.pos())
        if point is None:
            return
        if self.editor.adding:
            self.draft.append(point)
            self.cursor_point = None
            self.refresh()
            return
        selected = self.editor.selected()
        limit = 10 / self.transform().m11()
        if selected >= 0:
            points = self.editor.traces[selected]['points']
            distances = np.linalg.norm(np.asarray(points)-point, axis=1)
            if distances.min() <= limit:
                self.vertex = (selected, int(distances.argmin()))
                return
        best, nearest, segment = limit, -1, -1
        for i, trace in enumerate(self.editor.traces):
            points = np.asarray(trace['points'])
            d = np.diff(points, axis=0)
            t = np.clip(((point-points[:-1])*d).sum(1)/np.maximum((d*d).sum(1), 1e-9), 0, 1)
            distances = np.linalg.norm(points[:-1] + d*t[:, None] - point, axis=1)
            k = int(distances.argmin())
            distance = distances[k]
            if distance < best:
                best, nearest, segment = distance, i, k
        self.editor.items.setCurrentRow(nearest)
        if nearest >= 0 and event.modifiers() & Qt.ShiftModifier:
            index = segment + 1
            self.editor.traces[nearest]['points'].insert(index, point)
            self.vertex = (nearest, index)
            self.editor.changed(nearest)

    def mouseMoveEvent(self, event):
        if self.pan is not None:
            change = event.pos()-self.pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-change.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-change.y())
            self.pan = event.pos()
        elif self.vertex is not None:
            point = self.image_point(event.pos())
            if point is not None:
                row, index = self.vertex
                trace = self.editor.traces[row]
                if any(p != point for i, p in enumerate(trace['points']) if i != index):
                    trace['points'][index] = point
                    self.editor.changed(row)
        elif self.editor.adding and self.draft:
            self.cursor_point = self.image_point(event.pos())
            self.refresh()
        else:
            super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if self.cursor_point is not None:
            self.cursor_point = None
            self.refresh()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan = None
            self.unsetCursor()
        elif event.button() == Qt.LeftButton:
            self.vertex = None
        else:
            super().mouseReleaseEvent(event)


class Editor(QMainWindow):
    def __init__(self, output):
        super().__init__()
        self.output = output
        self.image = None
        self.traces = []
        self.adding = False
        self.dirty = False
        self.setWindowTitle('Duyệt đường mạch PCB')
        self.resize(1220, 800)
        self.view = TraceView(self)
        self.items = QListWidget()
        self.items.currentRowChanged.connect(self.selection_changed)
        self.width = QSpinBox()
        self.width.setRange(1, 2048)
        self.width.setValue(18)
        self.width.valueChanged.connect(self.edit_width)
        self.info = QLabel('Mở BMP để tạo đề xuất, hoặc mở annotation.json để tiếp tục.')
        self.info.setWordWrap(True)
        panel = QVBoxLayout()
        for title, action in (
            ('Mở BMP để vẽ tay…', lambda: self.choose(manual=True)),
            ('Mở BMP với đề xuất OpenCV…', self.choose),
            ('Mở dữ liệu đã lưu…', lambda: self.choose(resume=True)),
            ('Vừa khung', self.view.fit_image), ('Thêm đường', self.start_trace),
            ('Kết thúc đường', self.finish_trace), ('Xác nhận / trả về chờ duyệt', self.toggle_confirm),
            ('Xóa đường đã chọn', self.delete_trace), ('Lưu phiên bản mới', self.save),
        ):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, handler=action: handler())
            panel.addWidget(button)
        panel.addWidget(QLabel('Chiều rộng mask (pixel ảnh gốc)'))
        panel.addWidget(self.width)
        panel.addWidget(self.items, 1)
        panel.addWidget(self.info)
        note = QLabel('Cuộn để zoom. Giữ chuột giữa để kéo ảnh.\n'
                      'Thêm đường: nhấp các điểm, kể cả điểm theo hướng chéo. Chuột phải để kết thúc.\n'
                      'Chọn đường rồi kéo điểm trắng để sửa vị trí.\n'
                      'Shift + nhấp vào nét để chèn điểm.\n'
                      'Xanh nét đứt: chờ duyệt. Xanh nét liền: đã xác nhận.')
        note.setWordWrap(True)
        panel.addWidget(note)
        sidebar = QWidget()
        sidebar.setLayout(panel)
        sidebar.setFixedWidth(290)
        layout = QHBoxLayout()
        layout.addWidget(self.view, 1)
        layout.addWidget(sidebar)
        body = QWidget()
        body.setLayout(layout)
        self.setCentralWidget(body)

    def selected(self):
        return self.items.currentRow()

    def discard_allowed(self):
        return (not (self.dirty or self.view.draft) or QMessageBox.question(
            self, 'Thay đổi chưa lưu', 'Bỏ thay đổi chưa lưu?', QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No) == QMessageBox.Yes)

    def choose(self, *, resume=False, manual=False):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Mở phiên làm việc' if resume else 'Mở ảnh PCB', str(self.output if resume else ROOT),
            'Annotation JSON (*.json)' if resume else 'Ảnh BMP (*.bmp)')
        if path and self.discard_allowed():
            self.open_path(Path(path), resume, manual=manual)

    def open_path(self, path, resume, *, manual=False):
        try:
            if resume:
                name, data, image, traces = load_session(path)
            else:
                data = path.read_bytes()
                name, image = path.name, decode_bmp(data)
                if manual:
                    traces = []
                else:
                    QApplication.setOverrideCursor(Qt.WaitCursor)
                    try:
                        traces = detect_traces(image)
                    finally:
                        QApplication.restoreOverrideCursor()
            h, w = image.shape[:2]
            self.view.show_bmp(data, w, h)
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            QMessageBox.critical(self, 'Không mở được dữ liệu', str(exc))
            return
        self.name, self.data, self.image, self.traces = name, data, image, traces
        self.width.blockSignals(True)
        self.width.setMaximum(max(w, h))
        self.width.blockSignals(False)
        self.adding = self.dirty = False
        self.refresh_list()
        self.view.fit_image()
        if manual and not resume:
            self.start_trace()

    def label_for(self, row):
        trace = self.traces[row]
        state = 'Đã xác nhận' if trace['confirmed'] else 'Chờ duyệt'
        origin = 'OpenCV' if trace['origin'] == 'opencv' else 'Thủ công'
        return f'{row+1:03d}  {state} · {origin}'

    def update_info(self):
        if self.image is not None:
            n = sum(t['confirmed'] for t in self.traces)
            suffix = '\nĐang thêm đường.' if self.adding else ''
            self.info.setText(f'{self.name}\n{n} đã xác nhận · {len(self.traces)-n} chờ duyệt'+suffix)

    def refresh_list(self, select=-1):
        self.items.blockSignals(True)
        self.items.clear()
        self.items.addItems([self.label_for(i) for i in range(len(self.traces))])
        self.items.setCurrentRow(select)
        self.items.blockSignals(False)
        self.selection_changed(select)
        self.update_info()

    def selection_changed(self, row):
        if row >= 0:
            self.width.blockSignals(True)
            self.width.setValue(self.traces[row]['width_px'])
            self.width.blockSignals(False)
        self.view.refresh()

    def changed(self, row):
        self.traces[row]['confirmed'] = False
        self.dirty = True
        self.items.item(row).setText(self.label_for(row))
        self.view.refresh()
        self.update_info()

    def edit_width(self, width):
        row = self.selected()
        if not self.adding and row >= 0 and self.traces[row]['width_px'] != width:
            self.traces[row]['width_px'] = width
            self.changed(row)
        else:
            self.view.refresh()

    def start_trace(self):
        if self.image is not None and not self.adding:
            self.adding = True
            self.items.setCurrentRow(-1)
            self.update_info()

    def finish_trace(self):
        if not self.adding:
            return
        points = self.view.draft.copy()
        self.adding = False
        self.view.draft.clear()
        self.view.cursor_point = None
        if len(points) >= 2 and any(p != points[0] for p in points[1:]):
            self.traces.append(make_trace(points, self.width.value(), 'manual'))
            self.dirty = True
            self.refresh_list(len(self.traces)-1)
        else:
            self.view.refresh()
            self.update_info()

    def toggle_confirm(self):
        row = self.selected()
        if row >= 0:
            trace = self.traces[row]
            trace['confirmed'] = not trace['confirmed']
            self.dirty = True
            self.refresh_list(row)

    def delete_trace(self):
        if self.adding:
            self.view.draft.clear()
            self.finish_trace()
            return
        row = self.selected()
        if row >= 0:
            self.traces.pop(row)
            self.dirty = True
            self.refresh_list(min(row, len(self.traces)-1))

    def save(self):
        if self.image is None:
            return
        self.finish_trace()
        try:
            out = save_session(self.output, self.name, self.data, self.image, self.traces)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.critical(self, 'Không lưu được', str(exc))
            return
        self.dirty = False
        QMessageBox.information(self, 'Đã lưu', str(out / 'annotation.json'))

    def closeEvent(self, event):
        if self.discard_allowed():
            super().closeEvent(event)
        else:
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', type=Path, help='Original BMP or saved annotation.json')
    parser.add_argument('--manual', action='store_true', help='Open the input BMP for manual drawing, without suggestions')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    app = QApplication(sys.argv[:1])
    font = Path('C:/Windows/Fonts/segoeui.ttf')
    if font.is_file():
        families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(font)))
        if families:
            app.setFont(QFont(families[0], 10))
    editor = Editor(args.output.resolve())
    editor.show()
    if args.input:
        QTimer.singleShot(0, lambda: editor.open_path(
            args.input, args.input.suffix.lower() == '.json', manual=args.manual))
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
