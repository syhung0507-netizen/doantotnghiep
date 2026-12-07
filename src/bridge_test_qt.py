"""PyQt adapter/editor for the isolated no-ORB experiment; no camera imports."""
import copy
import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QPoint, QRectF, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QPushButton, QVBoxLayout, QHBoxLayout

import test_bridge_without_orb as experiment
from capture_bridge_inspection import preview
from pcb_outline import read_image


OUTPUT_ROOT = experiment.capture.ROOT/'results'/'pyqt_bridge_test'


def compatible_roi_provider(roi_path):
    """Reuse only a lossless-identical crop; size alone never proves compatibility."""
    def provide(board, crop_path, required_ids):
        if roi_path is None:
            return None
        document = json.loads(Path(roi_path).read_text(encoding='utf-8-sig'))
        source = Path(document['source_image']).resolve()
        source_board = read_image(source)
        experiment.validate_crop_rois(document, source, source_board.shape, required_ids)
        if source_board.shape != board.shape or not np.array_equal(source_board, board):
            raise ValueError('ROI_COORDINATES_DIFFER: ảnh cắt không trùng ảnh nguồn ROI. Bấm Chọn ROI test để chọn mới.')
        fresh = copy.deepcopy(document)
        fresh['reused_from_roi_file'] = str(Path(roi_path).resolve())
        fresh['reuse_policy'] = 'identical_crop_pixels_only_no_registration'
        fresh['source_image'] = str(Path(crop_path).resolve())
        return fresh
    return provide


def inspect_experimental_capture(image_path, roi_path=None, progress=None, raw_preview=None,
                                 preview_size=(900, 900), input_mode='camera', output_root=OUTPUT_ROOT):
    """Called in a worker: all decoding/detection/analysis/disk I/O stays here."""
    output, report = experiment.run(image_path, output_root=output_root, input_mode=input_mode,
        progress_callback=progress, roi_provider=compatible_roi_provider(roi_path),
        raw_preview_callback=(lambda image: raw_preview(preview(image, preview_size))) if raw_preview else None)
    crop_path = report['outputs']['pcb_crop']
    board = read_image(crop_path) if crop_path else None
    return dict(report=report, output_dir=str(output),
                preview_image=preview(read_image(report['outputs']['annotated_image']), preview_size),
                roi_image=board, crop_path=crop_path,
                roi_required=board is not None and report['executed_pair_count'] == 0,
                candidate_pair_ids=[r['pair_id'] for r in report['pairs'] if r['status']=='bridge_candidate'],
                insufficient_pair_ids=[r['pair_id'] for r in report['pairs'] if r['status']=='insufficient_data'])


class ExperimentalAnalysisWorker(QThread):
    """Analyze a saved crop after ROI selection without capturing another frame."""
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, crop_path, roi_path, preview_size, parent=None):
        super().__init__(parent)
        self.crop_path, self.roi_path, self.preview_size = crop_path, roi_path, preview_size

    def run(self):
        try:
            self.completed.emit(inspect_experimental_capture(self.crop_path, self.roi_path,
                progress=self.progress.emit, preview_size=self.preview_size, input_mode='cropped'))
        except Exception as exc:
            self.failed.emit(dict(stage='inspection', message=str(exc)))


class CropRoiCanvas(QLabel):
    def __init__(self, board, boxes, parent=None):
        super().__init__(parent)
        self.board_shape, self.boxes = board.shape, boxes
        area = QApplication.primaryScreen().availableGeometry()
        factor = min(1., min(1000, area.width()-100)/board.shape[1],
                     min(700, area.height()-220)/board.shape[0])
        width, height = max(1, round(board.shape[1]*factor)), max(1, round(board.shape[0]*factor))
        rgb = cv2.cvtColor(cv2.resize(board, (width, height)), cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
        self.setPixmap(QPixmap.fromImage(image))
        self.setFixedSize(width, height)
        self.start_point = None
        self.pending = None

    def clipped(self, point):
        return QPoint(max(0, min(self.width(), point.x())), max(0, min(self.height(), point.y())))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start_point = self.clipped(event.pos())
            self.pending = None
            self.update()

    def mouseMoveEvent(self, event):
        if self.start_point is not None:
            p, start = self.clipped(event.pos()), self.start_point
            self.pending = (min(start.x(), p.x()), min(start.y(), p.y()),
                            max(start.x(), p.x()), max(start.y(), p.y()))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.mouseMoveEvent(event)
            self.start_point = None

    def native_box(self, roi_id):
        if self.pending is None:
            raise ValueError('Hãy kéo một hình chữ nhật quanh mối hàn.')
        x1, y1, x2, y2 = self.pending
        sx, sy = self.board_shape[1]/self.width(), self.board_shape[0]/self.height()
        x, y, right, bottom = round(x1*sx), round(y1*sy), round(x2*sx), round(y2*sy)
        if right <= x or bottom <= y:
            raise ValueError('ROI phải có diện tích lớn hơn 0.')
        return dict(id=roi_id, x=x, y=y, width=right-x, height=bottom-y)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QPen(QColor('lime'), 2))
        sx, sy = self.width()/self.board_shape[1], self.height()/self.board_shape[0]
        for box in self.boxes:
            painter.drawRect(QRectF(box['x']*sx, box['y']*sy, box['width']*sx, box['height']*sy))
            painter.drawText(QPoint(round(box['x']*sx), max(12, round(box['y']*sy)-3)), str(box['id']))
        if self.pending:
            x1, y1, x2, y2 = self.pending
            painter.setPen(QPen(QColor('red'), 2))
            painter.drawRect(QRectF(x1, y1, x2-x1, y2-y1))


class CropRoiDialog(QDialog):
    """Modal Qt event loop stays responsive; image processing never runs here."""
    def __init__(self, board, crop_path, parent=None, draft=None):
        super().__init__(parent)
        self.setWindowTitle('Chọn ROI test trên ảnh PCB đã cắt — không ORB')
        self.crop_path, self.shape = Path(crop_path).resolve(), board.shape
        self.required_ids = experiment.pair_scope()['required_roi_ids']
        self.boxes = copy.deepcopy(draft or [])
        layout = QVBoxLayout(self)
        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        layout.addWidget(self.prompt)
        self.canvas = CropRoiCanvas(board, self.boxes, self)
        layout.addWidget(self.canvas)
        row = QHBoxLayout()
        self.undo_button = QPushButton('Quay lại ROI trước')
        self.accept_box_button = QPushButton('Giữ ROI (Enter)')
        self.cancel_button = QPushButton('Đóng / chưa đủ ROI')
        self.accept_box_button.setDefault(True)
        for button in (self.undo_button, self.accept_box_button, self.cancel_button):
            row.addWidget(button)
        layout.addLayout(row)
        self.undo_button.clicked.connect(self.undo_box)
        self.accept_box_button.clicked.connect(self.accept_box)
        self.cancel_button.clicked.connect(self.reject)
        self.update_prompt()

    def update_prompt(self):
        count = len(self.boxes)
        self.undo_button.setEnabled(count > 0)
        if count == len(self.required_ids):
            self.prompt.setText('Đã đủ ROI. Bấm Giữ ROI để lưu và chạy 29 cặp.')
            return
        i = self.required_ids[count]
        context = ' (chỉ dùng ngữ cảnh)' if i in (33, 34) else ''
        self.prompt.setText(f'Vẽ mối hàn mang ID {i}{context} — {count}/{len(self.required_ids)} ROI. '
                            'ID phải đúng chân vật lý; không sao chép tọa độ ảnh khác.')

    def undo_box(self):
        if self.boxes:
            self.boxes.pop()
        self.canvas.pending = None
        self.canvas.update()
        self.update_prompt()

    def accept_box(self):
        if len(self.boxes) < len(self.required_ids):
            try:
                self.boxes.append(self.canvas.native_box(self.required_ids[len(self.boxes)]))
            except ValueError as exc:
                self.prompt.setText(str(exc))
                return
            self.canvas.pending = None
            self.canvas.update()
        if len(self.boxes) == len(self.required_ids):
            self.accept()
        else:
            self.update_prompt()

    def document(self):
        return dict(schema_version=1, operation=experiment.ROI_OPERATION,
                    coordinate_space='experimental_pcb_crop_pixels', source_image=str(self.crop_path),
                    image_width=self.shape[1], image_height=self.shape[0],
                    origin='top_left', units='pixels', x_axis='right', y_axis='down',
                    rois=copy.deepcopy(self.boxes), context_only_roi_ids=[33, 34],
                    selection_method='manual_on_current_crop', gui_backend='pyqt5')


def save_roi_selection(document):
    folder = OUTPUT_ROOT/'roi_selections'/(datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/'experiment_rois.json'
    experiment.detector.json_write(path, document)
    return str(path)
