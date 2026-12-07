"""Draw scratch polylines on original camera images; JSON coordinates are pixels.

Run: python src/annotate_pcb_scratches.py
No label changes, camera imports, model inference, image writes or training.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PIL import Image
from PyQt5.QtCore import Qt, QPointF, QLockFile, pyqtSignal
from PyQt5.QtGui import QKeySequence, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (QApplication, QGraphicsPathItem, QGraphicsScene,
    QGraphicsView, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QShortcut, QVBoxLayout, QWidget)

from label_bridge_candidates import configure_font


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/'datasets/pcb_scratch_v1/camera_scratch_labeled_20261110_170232_120591_5babf0dc'
CSV_PATH = DATASET/'labels.csv'
JSON_PATH = ROOT/'datasets/pcb_scratch_v1/annotations/polylines'/DATASET.name/'annotations.json'


def timestamp():
    return datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class AnnotationStore:
    """Atomic, locked annotations; CSV labels and source images are read only."""

    def __init__(self, csv_path=CSV_PATH, json_path=JSON_PATH):
        self.csv_path = Path(csv_path).resolve(strict=True)
        self.json_path = Path(json_path).resolve()
        require(self.json_path.suffix.lower() == '.json', 'Annotation phải lưu thành JSON riêng.')
        require(not self.json_path.is_relative_to(self.csv_path.parent) or
            self.json_path.is_relative_to(self.csv_path.parent/'annotations'),
            'Annotation chỉ được lưu riêng hoặc trong thư mục annotations của dataset.')
        with self.csv_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        require(rows and len({r['image_id'] for r in rows}) == len(rows), 'CSV rỗng hoặc trùng ID ảnh.')
        require(len({r['source_path'] for r in rows}) == len(rows), 'CSV trùng đường dẫn ảnh.')
        entries = []
        for row in rows:
            require(row['label'] in ('SCRATCH', 'NO_SCRATCH'), 'CSV có nhãn thiếu hoặc không hợp lệ; chưa thay đổi nhãn.')
            source = (ROOT/row['source_path']).resolve(strict=True)
            require(sha(source) == row['source_sha256'], f'Checksum ảnh gốc không khớp: {source}')
            with Image.open(source) as image:
                require(image.size == (int(row['width']), int(row['height'])), 'Kích thước ảnh không khớp CSV.')
                image.verify()
            entries.append(dict(image_id=row['image_id'], filename=source.name,
                original_image_path=str(source), source_sha256=row['source_sha256'],
                label=row['label'], width=int(row['width']), height=int(row['height']),
                capture_id=row.get('capture_id', ''), physical_board_group=row.get('physical_board_group', ''),
                annotation_status='not_required' if row['label'] == 'NO_SCRATCH' else 'pending',
                polylines=[]))
        self.csv_hash = sha(self.csv_path)
        self.document = dict(schema_version=1, dataset_csv=str(self.csv_path),
            dataset_csv_sha256=self.csv_hash, created_at=timestamp(), updated_at=timestamp(),
            completed=False, coordinate_system=dict(units='original_image_pixels', origin='top_left',
                x_direction='right', y_direction='down', point_format='[x, y] floats',
                image_resizing_applied=False), images=entries)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = QLockFile(str(self.json_path)+'.lock')
        self.lock.setStaleLockTime(0)
        if not self.lock.tryLock(0):
            raise RuntimeError('Annotation đang mở ở phiên khác; hãy đóng phiên đó trước.')
        self.last_hash = None
        self.backed_up = False
        try:
            if self.json_path.exists():
                raw = self.json_path.read_bytes()
                stored = json.loads(raw.decode('utf-8'))
                require(stored.get('schema_version') == 1 and stored.get('dataset_csv') == str(self.csv_path)
                    and stored.get('dataset_csv_sha256') == self.csv_hash, 'JSON không khớp CSV dataset hiện tại.')
                require(stored.get('coordinate_system') == self.document['coordinate_system'], 'Hệ tọa độ JSON không tương thích.')
                require(isinstance(stored.get('images'), list) and len(stored['images']) == len(entries), 'JSON thiếu/thừa ảnh.')
                lookup = {r['image_id']: r for r in stored['images']}
                require(len(lookup) == len(entries) and set(lookup) == {r['image_id'] for r in entries}, 'JSON trùng hoặc sai ID ảnh.')
                for entry in entries:
                    saved = lookup[entry['image_id']]
                    require(all(saved.get(k) == v for k, v in entry.items()
                        if k not in ('annotation_status', 'polylines')), 'Nguồn, nhãn hoặc kích thước ảnh trong JSON đã thay đổi.')
                    self.validate_entry(saved)
                require(isinstance(stored.get('completed'), bool), 'Trạng thái hoàn tất JSON không hợp lệ.')
                if stored['completed']:
                    require(all(r['annotation_status'] in ('complete', 'not_required') for r in stored['images']), 'JSON hoàn tất nhưng còn ảnh chưa đánh dấu.')
                # Preserve CSV order; do not change saved labels or geometry.
                stored['images'] = [lookup[r['image_id']] for r in entries]
                self.document = stored
                self.last_hash = hashlib.sha256(raw).hexdigest()
            else:
                self._save(self.document)
        except Exception:
            self.close()
            raise
        self.scratch_indices = [i for i, r in enumerate(self.document['images']) if r['label'] == 'SCRATCH']

    @staticmethod
    def validate_entry(entry):
        lines = entry.get('polylines')
        require(isinstance(lines, list), 'Danh sách polyline không hợp lệ.')
        require(len({line['polyline_id'] for line in lines}) == len(lines), 'Trùng ID polyline.')
        if entry['label'] == 'NO_SCRATCH':
            require(not lines and entry.get('annotation_status') == 'not_required', 'NO_SCRATCH phải có polylines rỗng.')
        else:
            require(entry.get('annotation_status') in ('pending', 'in_progress', 'complete'), 'Trạng thái annotation không hợp lệ.')
            if entry.get('annotation_status') in ('in_progress', 'complete'):
                require(bool(lines), 'Ảnh SCRATCH đã đánh dấu phải có ít nhất một nét.')
        for line in lines:
            points = line.get('points')
            require(isinstance(points, list) and len(points) >= 2, 'Mỗi nét cần ít nhất hai điểm.')
            for point in points:
                require(isinstance(point, list) and len(point) == 2, 'Điểm phải là [x, y].')
                require(all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in point), 'Tọa độ không hữu hạn.')
                require(0 <= point[0] <= entry['width']-1 and 0 <= point[1] <= entry['height']-1, 'Điểm vượt biên ảnh gốc.')
            require(any(point != points[0] for point in points[1:]), 'Nét phải có chiều dài lớn hơn 0.')

    def close(self):
        self.lock.unlock()

    def _save(self, document):
        require(sha(self.csv_path) == self.csv_hash, 'CSV đã bị sửa bên ngoài; dừng để tránh sai nhãn.')
        if self.json_path.exists():
            require(self.last_hash is not None and sha(self.json_path) == self.last_hash, 'JSON đã bị sửa bên ngoài; đóng rồi mở lại trước khi tiếp tục.')
            if not self.backed_up:
                backups = self.json_path.parent/'backups'
                backups.mkdir(exist_ok=True)
                backup = backups/f'annotations_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.json'
                with backup.open('xb') as stream:
                    stream.write(self.json_path.read_bytes())
                self.backed_up = True
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=self.json_path.parent,
                    prefix='.annotation_', suffix='.tmp', delete=False) as stream:
                temp_path = Path(stream.name)
                json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, self.json_path)
            self.last_hash = sha(self.json_path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()  # This operation's own temporary file only.

    def set_polylines(self, image_index, lines):
        entry = self.document['images'][image_index]
        require(entry['label'] == 'SCRATCH', 'Không yêu cầu vẽ trên ảnh NO_SCRATCH.')
        updated = copy.deepcopy(self.document)
        changed = updated['images'][image_index]
        changed['polylines'] = copy.deepcopy(lines)
        changed['annotation_status'] = 'in_progress' if lines else 'pending'
        self.validate_entry(changed)
        updated.update(completed=False, updated_at=timestamp())
        self._save(updated)
        self.document = updated

    def add_polyline(self, image_index, points):
        lines = copy.deepcopy(self.document['images'][image_index]['polylines'])
        lines.append(dict(polyline_id=uuid4().hex, points=[[float(x), float(y)] for x, y in points]))
        self.set_polylines(image_index, lines)

    def complete(self):
        require(all(r['polylines'] for r in self.document['images'] if r['label'] == 'SCRATCH'), 'Cần đánh dấu ít nhất một nét trên mỗi ảnh SCRATCH.')
        # Recheck source bytes before recording final completion.
        for entry in self.document['images']:
            require(sha(Path(entry['original_image_path'])) == entry['source_sha256'], 'Ảnh nguồn đã thay đổi; chưa xác nhận hoàn tất.')
        updated = copy.deepcopy(self.document)
        for entry in updated['images']:
            if entry['label'] == 'SCRATCH':
                entry['annotation_status'] = 'complete'
        updated.update(completed=True, updated_at=timestamp())
        self._save(updated)
        self.document = updated


class PolylineView(QGraphicsView):
    stroke_finished = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setMinimumSize(650, 420)
        self.setBackgroundBrush(Qt.darkGray)
        self.setRenderHint(QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setMouseTracking(True)
        self.image_item = None
        self.line_items = []
        self.draft_item = None
        self.points = []
        self.straight_stroke = False
        self.pan_last = None
        self.space_down = False
        self.fit_mode = True
        self.drawing_enabled = True

    def show_image(self, path, width, height, lines):
        pixmap = QPixmap(str(path))
        pixmap.setDevicePixelRatio(1.)
        require(not pixmap.isNull() and (pixmap.width(), pixmap.height()) == (width, height), 'Không đọc được ảnh gốc đúng kích thước.')
        self.scene().clear()
        self.line_items = []
        self.draft_item = None
        self.points = []
        self.straight_stroke = False
        self.pan_last = None
        self.image_item = self.scene().addPixmap(pixmap)
        self.scene().setSceneRect(0, 0, width, height)
        self.set_polylines(lines)
        self.fit_image()

    def make_path_item(self, points):
        path = QPainterPath(QPointF(*points[0]))
        for point in points[1:]:
            path.lineTo(QPointF(*point))
        item = QGraphicsPathItem(path, self.image_item)
        pen = QPen(Qt.red, 2.5)
        pen.setCosmetic(True)  # Display width only, never modifies coordinates.
        item.setPen(pen)
        item.setZValue(1.)
        return item

    def set_polylines(self, lines):
        for item in self.line_items:
            self.scene().removeItem(item)
        self.line_items = [self.make_path_item(line['points']) for line in lines]

    def image_point(self, viewport_point):
        if self.image_item is None:
            return None
        # Invert the *current* view, scrollbar and item transforms. The pixmap is
        # full-resolution with DPR=1; no hand-written resize factor is involved.
        point = self.image_item.mapFromScene(self.mapToScene(viewport_point))
        width, height = self.image_item.pixmap().width(), self.image_item.pixmap().height()
        if not (0 <= point.x() < width and 0 <= point.y() < height):
            return None
        return [min(float(width-1), point.x()), min(float(height-1), point.y())]

    def finish_stroke(self):
        if self.draft_item is None:
            return
        points = self.points
        self.scene().removeItem(self.draft_item)
        self.draft_item = None
        self.points = []
        self.straight_stroke = False
        if len(points) >= 2 and any(point != points[0] for point in points[1:]):
            self.stroke_finished.emit(points)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self.space_down):
            self.finish_stroke()
            self.pan_last = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.drawing_enabled:
            point = self.image_point(event.pos())
            if point is not None:
                self.points = [point]
                self.straight_stroke = bool(event.modifiers() & Qt.ShiftModifier)
                self.draft_item = self.make_path_item(self.points)
            event.accept()
            return
        super().mousePressEvent(event)

    def extend_stroke(self, point):
        if self.straight_stroke:
            self.points = [self.points[0], point]
            path = QPainterPath(QPointF(*self.points[0]))
            path.lineTo(QPointF(*point))
            self.draft_item.setPath(path)
        elif point != self.points[-1]:
            self.points.append(point)
            path = self.draft_item.path()
            path.lineTo(QPointF(*point))
            self.draft_item.setPath(path)

    def mouseMoveEvent(self, event):
        if self.pan_last is not None:
            delta = event.pos()-self.pan_last
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y())
            self.pan_last = event.pos()
            self.fit_mode = False
            event.accept()
            return
        if self.draft_item is not None:
            point = self.image_point(event.pos())
            if point is None:
                self.finish_stroke()  # Never join across an out-of-image excursion.
            else:
                self.extend_stroke(point)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.pan_last is not None and event.button() in (Qt.MiddleButton, Qt.LeftButton):
            self.pan_last = None
            self.setCursor(Qt.OpenHandCursor if self.space_down else Qt.CrossCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.draft_item is not None:
            point = self.image_point(event.pos())
            if point is not None:
                self.extend_stroke(point)
            self.finish_stroke()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.space_down = True
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.space_down = False
            self.setCursor(Qt.CrossCursor)
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def fit_image(self):
        if self.image_item is not None:
            self.fit_mode = True
            self.resetTransform()
            self.fitInView(self.image_item.boundingRect(), Qt.KeepAspectRatio)

    def zoom(self, factor):
        if self.image_item is not None and .02 <= self.transform().m11()*factor <= 32:
            self.fit_mode = False
            self.scale(factor, factor)

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1/1.2)
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit_image()


class AnnotationWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.indices = store.scratch_indices
        self.position = next((i for i, index in enumerate(self.indices)
            if not store.document['images'][index]['polylines']), 0)
        self.save_error = False
        self.image_ok = False
        self.setWindowTitle('Đánh dấu vết xước PCB — polyline trên ảnh gốc')
        self.resize(1250, 920)
        central = QWidget()
        layout = QVBoxLayout(central)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        self.heading.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.heading)
        self.view = PolylineView()
        self.view.setCursor(Qt.CrossCursor)
        self.view.stroke_finished.connect(self.add_stroke)
        layout.addWidget(self.view, 1)
        tools = QHBoxLayout()
        for text, callback in [('Thu nhỏ −', lambda: self.view.zoom(1/1.2)),
                               ('Phóng to +', lambda: self.view.zoom(1.2)), ('Vừa khung (F)', self.view.fit_image)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            tools.addWidget(button)
        layout.addLayout(tools)
        layout.addWidget(QLabel('Chuột trái: vẽ tự do. Shift + kéo chuột trái: nét thẳng. Chuột giữa hoặc Space + kéo: di chuyển ảnh. Cuộn để zoom.'))
        controls = QHBoxLayout()
        self.undo = QPushButton('Hoàn tác nét vừa vẽ')
        self.clear = QPushButton('Xóa toàn bộ nét trên ảnh hiện tại')
        self.undo.clicked.connect(self.undo_stroke)
        self.clear.clicked.connect(self.clear_strokes)
        controls.addWidget(self.undo)
        controls.addWidget(self.clear)
        layout.addLayout(controls)
        nav = QHBoxLayout()
        self.previous = QPushButton('← Ảnh trước')
        self.following = QPushButton('Ảnh tiếp theo →')
        self.previous.clicked.connect(lambda: self.navigate(-1))
        self.following.clicked.connect(lambda: self.navigate(1))
        nav.addWidget(self.previous)
        nav.addWidget(self.following)
        self.finish = QPushButton('Lưu và hoàn tất')
        self.finish.clicked.connect(self.complete)
        nav.addWidget(self.finish)
        layout.addLayout(nav)
        self.progress = QLabel()
        layout.addWidget(self.progress)
        self.location = QLabel(f'Tự lưu sau mỗi nét/hoàn tác/xóa. JSON: {store.json_path}')
        self.location.setWordWrap(True)
        self.location.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.location)
        self.setCentralWidget(central)
        QShortcut(QKeySequence('F'), self, activated=self.view.fit_image)
        QShortcut(QKeySequence('Ctrl+Z'), self, activated=self.undo_stroke)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.navigate(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.navigate(1))
        self.load_current()

    def current_index(self):
        return self.indices[self.position]

    def refresh(self):
        scratch = [self.store.document['images'][index] for index in self.indices]
        marked = sum(bool(r['polylines']) for r in scratch)
        total_lines = sum(len(r['polylines']) for r in scratch)
        current = self.store.document['images'][self.current_index()] if self.indices else None
        lines = len(current['polylines']) if current else 0
        self.progress.setText(f'Đã đánh dấu {marked}/{len(scratch)} ảnh SCRATCH | Tổng {total_lines} nét | '
            f'Ảnh hiện tại: {"Đã đánh dấu" if lines else "Chưa đánh dấu"} ({lines} nét) | '
            f'Hoàn tất: {"Có" if self.store.document["completed"] else "Chưa"}')
        self.undo.setEnabled(lines > 0 and self.image_ok)
        self.clear.setEnabled(lines > 0 and self.image_ok)
        self.previous.setEnabled(self.position > 0)
        self.following.setEnabled(self.position+1 < len(self.indices))
        self.finish.setEnabled(marked == len(scratch) and self.image_ok)

    def load_current(self):
        if not self.indices:
            self.heading.setText('CSV không có ảnh SCRATCH cần đánh dấu; NO_SCRATCH có polylines rỗng.')
            self.image_ok = True
            self.view.drawing_enabled = False
            self.refresh()
            return
        entry = self.store.document['images'][self.current_index()]
        self.heading.setText(f'{self.position+1}/{len(self.indices)} — {entry["filename"]} | SCRATCH | '
            f'{entry["width"]}×{entry["height"]} | {entry["physical_board_group"]}\n{entry["original_image_path"]}')
        try:
            path = Path(entry['original_image_path'])
            require(sha(path) == entry['source_sha256'], 'Ảnh nguồn đã thay đổi trên đĩa.')
            self.view.show_image(path, entry['width'], entry['height'], entry['polylines'])
            self.image_ok = True
        except (OSError, ValueError) as exc:
            self.view.scene().clear()
            self.view.image_item = None
            self.view.line_items = []
            self.image_ok = False
            QMessageBox.critical(self, 'Không hiển thị được ảnh', str(exc))
        self.view.drawing_enabled = self.image_ok
        self.refresh()

    def apply(self, operation):
        self.save_error = False
        try:
            operation()
        except (OSError, ValueError, RuntimeError) as exc:
            self.save_error = True
            QMessageBox.critical(self, 'Chưa lưu được annotation', str(exc))
        if self.image_ok and self.indices:
            self.view.set_polylines(self.store.document['images'][self.current_index()]['polylines'])
        self.refresh()

    def add_stroke(self, points):
        if self.image_ok and self.indices:
            self.apply(lambda: self.store.add_polyline(self.current_index(), points))

    def undo_stroke(self):
        self.view.finish_stroke()
        if self.indices and self.image_ok:
            lines = self.store.document['images'][self.current_index()]['polylines']
            if lines:
                self.apply(lambda: self.store.set_polylines(self.current_index(), lines[:-1]))

    def clear_strokes(self):
        self.view.finish_stroke()
        if self.indices and self.image_ok:
            self.apply(lambda: self.store.set_polylines(self.current_index(), []))

    def navigate(self, step):
        self.view.finish_stroke()
        if not self.save_error and 0 <= self.position+step < len(self.indices):
            self.position += step
            self.load_current()

    def complete(self):
        self.view.finish_stroke()
        if self.save_error:
            return
        total = sum(len(r['polylines']) for r in self.store.document['images'])
        if QMessageBox.question(self, 'Xác nhận hoàn tất',
                f'Xác nhận đã đánh dấu đủ vết xước trên {len(self.indices)} ảnh SCRATCH ({total} nét)?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.apply(self.store.complete)
        if not self.save_error:
            QMessageBox.information(self, 'Đã lưu và hoàn tất', str(self.store.json_path))

    def closeEvent(self, event):
        self.view.finish_stroke()
        if self.save_error:
            if QMessageBox.question(self, 'Thay đổi cuối chưa lưu được',
                    'Đóng để mở lại dữ liệu trên đĩa? Thay đổi vừa báo lỗi chưa được lưu; các nét đã lưu vẫn được giữ.',
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                event.ignore()
                return
        self.store.close()
        event.accept()


def main(default_csv=CSV_PATH, default_annotations=JSON_PATH):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=default_csv)
    parser.add_argument('--annotations', type=Path, default=default_annotations)
    parser.add_argument('--init-only', action='store_true', help='Initialize/resume JSON without drawing or marking completion.')
    args = parser.parse_args()
    app = None if args.init_only else QApplication(sys.argv[:1])
    if app is not None:
        configure_font(app)
    store = None
    try:
        store = AnnotationStore(args.csv, args.annotations)
        if args.init_only:
            print(f'JSON: {store.json_path}\nImages: {len(store.document["images"])}\n'
                f'SCRATCH to annotate: {len(store.scratch_indices)}\n'
                f'Polylines: {sum(len(r["polylines"]) for r in store.document["images"])}')
            return 0
        window = AnnotationWindow(store)
        window.show()
        return app.exec_()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        if app is None:
            print(str(exc), file=sys.stderr)
        else:
            QMessageBox.critical(None, 'Không mở được công cụ annotation', str(exc))
        return 1
    finally:
        if store is not None:
            store.close()


if __name__ == '__main__':
    sys.exit(main())
