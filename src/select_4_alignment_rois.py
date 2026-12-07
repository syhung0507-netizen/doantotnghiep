"""Draw the four user-selected reference pad windows in original image pixels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from PyQt5.QtCore import QIODevice, QRectF, QSaveFile, Qt
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QApplication, QFileDialog, QGraphicsScene, QGraphicsView,
                             QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from build_ok_v2_aligned_crops import ROOT, ROI_FILE
from label_bridge_candidates import configure_font


SCHEMA = 'bridge_user_alignment_rois_v1'
DEFAULT_JSON = ROOT/'results/bridge_alignment_4holes_4pads/user_alignment_rois.json'


def reference_bytes(reference=None):
    if reference is not None:
        path = Path(reference).resolve(strict=True)
        data = path.read_bytes()
        return path, data, hashlib.sha256(data).hexdigest()
    config = json.loads(ROI_FILE.read_bytes())
    path = (ROOT/config['source_image']).resolve()
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != config['source_sha256']:
        raise ValueError('Checksum ảnh PCB chuẩn không khớp cấu hình cầu hàn.')
    return path, data, digest


def validate(document, digest, width, height):
    if (document['schema'] != SCHEMA or document['reference_sha256'] != digest or
            document['image_size'] != [width, height]):
        raise ValueError('JSON không thuộc ảnh chuẩn PCB hiện tại.')
    rows = document['rois']
    if len(rows) != 4 or [r['id'] for r in rows] != [1, 2, 3, 4]:
        raise ValueError('Cần đúng bốn ROI do người dùng chọn, đánh số từ 1 đến 4.')
    rectangles = []
    for row in rows:
        x, y, w, h = (row[k] for k in ('x', 'y', 'width', 'height'))
        if (any(type(v) is not int for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) < 12 or
                x+w > width or y+h > height):
            raise ValueError(f'ROI {row["id"]} ra ngoài ảnh hoặc nhỏ hơn 12 px.')
        rect = QRectF(x, y, w, h)
        if any(rect.intersects(other) for other in rectangles):
            raise ValueError('Bốn ROI phải là các vùng riêng và không chồng nhau.')
        rectangles.append(rect)
    return rows


class Canvas(QGraphicsView):
    def __init__(self, pixmap, notify):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.scene().addPixmap(pixmap)
        self.scene().setSceneRect(0, 0, pixmap.width(), pixmap.height())
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.Antialiasing)
        self.notify = notify
        self.boxes = []
        self.items = []
        self.selected = -1
        self.drag = self.pan = None

    def fit(self):
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self.draw_boxes()

    def draw_boxes(self):
        for item in self.items:
            self.scene().removeItem(item)
        self.items.clear()
        scale = max(self.transform().m11(), .01)
        for i, rect in enumerate(self.boxes):
            color = QColor('#ffb32b' if i == self.selected else '#49ff71')
            pen = QPen(color, 2)
            pen.setCosmetic(True)
            self.items.append(self.scene().addRect(rect, pen))
            label = self.scene().addSimpleText(str(i+1))
            label.setBrush(color)
            label.setScale(1.5/scale)
            label.setPos(rect.topLeft())
            self.items.append(label)
            if i == self.selected:
                for corner in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
                    size = 7/scale
                    self.items.append(self.scene().addRect(corner.x()-size/2, corner.y()-size/2, size, size, pen))
        self.notify()

    def wheelEvent(self, event):
        if not event.angleDelta().y():
            return
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        if .03 < self.transform().m11()*factor < 24:
            self.scale(factor, factor)
            self.draw_boxes()

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan = event.pos()
            return
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        point = self.mapToScene(event.pos())
        if not self.sceneRect().contains(point):
            return
        if self.selected >= 0:
            r = self.boxes[self.selected]
            corners = [r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()]
            for i, xy in enumerate(corners):
                offset = self.mapFromScene(xy)-event.pos()
                if offset.manhattanLength() <= 12:
                    self.drag = ('resize', corners[3-i], QRectF(r))
                    return
        for i in reversed(range(len(self.boxes))):
            rect = self.boxes[i]
            if rect.contains(point):
                self.selected = i
                self.drag = ('move', point, QRectF(rect))
                self.draw_boxes()
                return
        if len(self.boxes) < 4:
            self.boxes.append(QRectF(point, point))
            self.selected = len(self.boxes)-1
            self.drag = ('new', point, None)
        else:
            self.selected = -1
        self.draw_boxes()

    def mouseMoveEvent(self, event):
        if self.pan is not None:
            shift = event.pos()-self.pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-shift.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-shift.y())
            self.pan = event.pos()
            return
        if self.drag is None:
            return super().mouseMoveEvent(event)
        mode, start, original = self.drag
        point = self.mapToScene(event.pos())
        bounds = self.sceneRect()
        if mode == 'move':
            rect = original.translated(point-start)
            rect.moveLeft(min(max(0, rect.left()), bounds.width()-rect.width()))
            rect.moveTop(min(max(0, rect.top()), bounds.height()-rect.height()))
        else:
            rect = QRectF(start, point).normalized().intersected(bounds)
        self.boxes[self.selected] = rect
        self.draw_boxes()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.pan = None
        elif event.button() == Qt.LeftButton and self.drag:
            self.mouseMoveEvent(event)
            mode, _, old = self.drag
            rect = self.boxes[self.selected]
            if min(rect.width(), rect.height()) < 12:
                if mode == 'new':
                    self.boxes.pop()
                    self.selected = -1
                else:
                    self.boxes[self.selected] = old
            self.drag = None
            self.draw_boxes()
        else:
            super().mouseReleaseEvent(event)

    def delete_selected(self):
        if self.selected >= 0 and self.drag is None:
            self.boxes.pop(self.selected)
            self.selected = -1
            self.draw_boxes()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Delete:
            self.delete_selected()
        else:
            super().keyPressEvent(event)


class Window(QMainWindow):
    def __init__(self, reference=None, output=None):
        super().__init__()
        self.path, data, self.digest = reference_bytes(reference)
        self.output = output or (self.path.parent/'alignment_rois.json' if reference else DEFAULT_JSON)
        pixmap = QPixmap()
        if not pixmap.loadFromData(data):
            raise ValueError('Qt không đọc được ảnh chuẩn.')
        self.w, self.h = pixmap.width(), pixmap.height()
        self.setWindowTitle('Chọn 4 ROI chân hàn chuẩn')
        self.resize(1150, 850)
        self.status = QLabel()
        self.canvas = Canvas(pixmap, self.update_status)
        body = QWidget()
        layout = QVBoxLayout(body)
        hint = QLabel('Kéo trên vùng trống để tạo khung quanh một pad. Kéo trong khung để di chuyển, '
                      'kéo góc để đổi kích thước. Cuộn để zoom, giữ chuột giữa để di chuyển ảnh.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status)
        tools = QHBoxLayout()
        for text, action in (('Vừa ảnh', self.canvas.fit), ('Xóa ROI', self.canvas.delete_selected),
                             ('Mở JSON…', self.open_dialog), ('Lưu JSON…', self.save_dialog)):
            button = QPushButton(text)
            button.clicked.connect(action)
            tools.addWidget(button)
        layout.addLayout(tools)
        self.setCentralWidget(body)
        self.update_status()

    def update_status(self):
        self.status.setText(f'{len(self.canvas.boxes)}/4 ROI · {self.path.name} · {self.w} × {self.h}')

    def load_file(self, path):
        rows = validate(json.loads(Path(path).read_bytes()), self.digest, self.w, self.h)
        self.canvas.boxes = [QRectF(r['x'], r['y'], r['width'], r['height']) for r in rows]
        self.canvas.selected = -1
        self.canvas.draw_boxes()

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Mở ROI', str(self.output.parent), 'JSON (*.json)')
        if path:
            try:
                self.load_file(path)
            except (ValueError, KeyError, TypeError, OSError) as error:
                QMessageBox.warning(self, 'Không mở được', str(error))

    def save_dialog(self):
        document = dict(schema=SCHEMA, reference_path=str(self.path), reference_sha256=self.digest,
                        image_size=[self.w, self.h], coordinate_system='xywh, original reference pixels',
                        rois=[dict(id=i+1, x=round(r.x()), y=round(r.y()),
                                   width=round(r.right())-round(r.left()),
                                   height=round(r.bottom())-round(r.top())) for i, r in enumerate(self.canvas.boxes)])
        try:
            validate(document, self.digest, self.w, self.h)
            self.output.parent.mkdir(parents=True, exist_ok=True)
            name, _ = QFileDialog.getSaveFileName(self, 'Lưu ROI', str(self.output), 'JSON (*.json)')
            if not name:
                return
            path = Path(name)
            if path.suffix.lower() != '.json':
                path = path.with_suffix('.json')
            if path.exists():
                raise ValueError('Tệp đã tồn tại. Hãy chọn tên mới để lưu phiên bản chỉnh sửa.')
            payload = json.dumps(document, ensure_ascii=False, indent=2).encode('utf-8')
            file = QSaveFile(str(path))
            if not file.open(QIODevice.WriteOnly) or file.write(payload) != len(payload) or not file.commit():
                raise OSError(file.errorString())
            self.status.setText(f'Đã lưu: {path.resolve()}')
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, 'Không lưu được', str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('json', nargs='?', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    configure_font(app)
    editor = Window(args.reference, args.output)
    if args.json:
        editor.load_file(args.json)
    editor.show()
    editor.canvas.fit()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
