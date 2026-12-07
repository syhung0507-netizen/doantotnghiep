# -*- coding: utf-8 -*-
# Converted from test_2.ipynb; original notebook preserved.

# %% Cell 1

import os
import sys
import time
import json
from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo
from pathlib import Path

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QEvent
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout, QMessageBox,
    QGroupBox, QCheckBox, QDialog, QFileDialog
)

# =====================================================
# DUONG DAN SDK HIKROBOT MVS
# =====================================================

MVS_PATHS = [
    r"C:\Program Files (x86)\MVS\Development\Samples\Python",
    r"C:\Program Files\MVS\Development\Samples\Python",
]

MVS_PYTHON = next(
    (path for path in MVS_PATHS if os.path.isdir(path)),
    None
)

if MVS_PYTHON is None:
    raise FileNotFoundError(
        "Khong tim thay Python Samples cua MVS. "
        "Hay kiem tra lai MVS_PATHS."
    )

BASIC_DEMO = os.path.join(
    MVS_PYTHON, "AreaScanCamera", "BasicDemo"
)
MV_IMPORT = os.path.join(MVS_PYTHON, "MvImport")

if BASIC_DEMO not in sys.path:
    sys.path.insert(0, BASIC_DEMO)

if MV_IMPORT not in sys.path:
    sys.path.insert(0, MV_IMPORT)

from MvCameraControl_class import *
from CamOperation_class import CameraOperation
from mvs_capture import save_frame, snapshot_frame
from pcb_ok_reference_capture import capture_ok_reference, REFERENCE_DIR
from pcb_bridge_capture import capture_bridge_source, BRIDGE_SOURCE_DIR
from pcb_tracking_xy_capture import inspect_tracking_capture
from capture_bridge_inspection import inspect_capture
from bridge_test_qt import (inspect_experimental_capture, ExperimentalAnalysisWorker,
                            CropRoiDialog, save_roi_selection)

# Thu muc du kien luu anh
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
MOBILENET_OUTPUT_ROOT = Path(__file__).resolve().parents[1]/'results/mobilenet_camera_inspection'
FOUR_HOLE_OUTPUT_ROOT = MOBILENET_OUTPUT_ROOT.with_name('four_hole_gui_experiment')
SIFT_REFERENCE_OUTPUT_ROOT = MOBILENET_OUTPUT_ROOT.with_name('sift_new_reference_gui_experiment')
AUTO_ROTATION_OUTPUT_ROOT = MOBILENET_OUTPUT_ROOT.with_name('auto_rotation_gui_experiment')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Da nap thu vien.")
print("Thu muc anh:", OUTPUT_DIR)


def create_mobilenet_inspector():
    from pcb_mobilenet_inspection import PcbMobileNetInspector
    inspector = PcbMobileNetInspector(scope='same_row_or_column')
    # Scratch initialization is independent: never disable bridge inference
    # because a scratch reference/asset cannot be loaded.
    inspector.scratch_inspector = None
    inspector.scratch_initialization_error = None
    try:
        from pcb_scratch_v2_camera_inspection import ScratchV2CameraInspector
        inspector.scratch_inspector = ScratchV2CameraInspector()
    except Exception as exc:
        inspector.scratch_initialization_error = str(exc)
    inspector.solder_inspector = None
    inspector.solder_initialization_error = None
    try:
        from pcb_insufficient_solder_camera_inspection import InsufficientSolderCameraInspector
        inspector.solder_inspector = InsufficientSolderCameraInspector(inspector.roi_file)
    except Exception as exc:
        inspector.solder_initialization_error = str(exc)
    return inspector


class ModelInitializationWorker(QThread):
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, factory, parent=None):
        super().__init__(parent)
        self.factory = factory

    def run(self):
        try:
            self.ready.emit(self.factory())
        except Exception as exc:
            self.failed.emit(str(exc))


class MobileNetCaptureWorker(QThread):
    """Save the click-time snapshot, then inspect that saved image only."""
    capture_saved = pyqtSignal(str)
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, snapshot, inspector, parent=None, *, four_hole_experiment=False,
                 sift_reference_experiment=False, auto_rotation=False):
        super().__init__(parent)
        self.snapshot = snapshot
        self.inspector = inspector
        self.four_hole_experiment = four_hole_experiment
        self.sift_reference_experiment = sift_reference_experiment
        self.auto_rotation = auto_rotation

    def run(self):
        stage, folder, path = 'capture', None, None
        try:
            metadata = dict(self.snapshot.metadata)
            root = FOUR_HOLE_OUTPUT_ROOT if self.four_hole_experiment else MOBILENET_OUTPUT_ROOT
            if self.sift_reference_experiment:
                root = SIFT_REFERENCE_OUTPUT_ROOT
            if self.auto_rotation:
                root = AUTO_ROTATION_OUTPUT_ROOT
            folder = root/(
                f'{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}')
            folder.mkdir(parents=True, exist_ok=False)
            path = save_frame(self.snapshot, folder)
            self.snapshot = None  # Never access the SDK again during inspection.
            self.capture_saved.emit(str(path))
            stage = 'inspection'
            if self.sift_reference_experiment or self.auto_rotation:
                from pcb_sift_reference_experiment import inspect_all
                result = inspect_all(path, folder, metadata, self.inspector, self.progress.emit,
                                     auto_rotation=self.auto_rotation)
                self.completed.emit(dict(sift_reference_experiment=result))
                return
            if self.four_hole_experiment:
                from pcb_four_hole_gui_experiment import inspect_with_scratch
                experiment = inspect_with_scratch(path, folder, metadata, self.progress.emit)
                self.completed.emit(dict(four_hole_experiment=experiment))
                return
            try:
                result = self.inspector.inspect(path, folder, progress=self.progress.emit,
                                                 snapshot_metadata=metadata)
            except Exception as exc:
                result = dict(output_dir=str(folder), bridge_error=dict(
                    stage=getattr(exc,'stage','inspection'),message=str(exc),
                    saved_path=str(path),output_dir=str(folder)))
            self.progress.emit('Đang kiểm tra ứng viên xước trên cùng ảnh đã lưu…')
            try:
                from pcb_scratch_v2_camera_inspection import inspect_scratch_safely
                result['scratch'] = inspect_scratch_safely(
                    getattr(self.inspector,'scratch_inspector',None),path,folder/'scratch_v2',
                    self.progress.emit,getattr(self.inspector,'scratch_initialization_error',None))
            except Exception as exc:
                result['scratch'] = dict(report=dict(success=False,error=str(exc),candidate_count=None,candidates=[]),
                    preview_image=None,output_dir=str(folder/'scratch_v2'))
            self.progress.emit('Đang kiểm tra thiếu thiếc trên cùng ảnh đã lưu…')
            solder_folder = folder/'insufficient_solder'
            try:
                solder = getattr(self.inspector, 'solder_inspector', None)
                if solder is None:
                    raise RuntimeError(getattr(self.inspector, 'solder_initialization_error', None) or
                                       'Chưa nạp được mô hình thiếu thiếc.')
                result['solder'] = solder.inspect(path, solder_folder, result.get('report'), metadata)
            except Exception as exc:
                report = dict(success=False, source_path=str(path), error=str(exc), checked=0)
                result['solder'] = dict(report=report, preview_image=None, output_dir=str(solder_folder))
                try:
                    solder_folder.mkdir(exist_ok=True)
                    with (solder_folder/'report.json').open('x', encoding='utf-8') as stream:
                        json.dump(report, stream, ensure_ascii=False, indent=2)
                except OSError:
                    pass
            from pcb_combined_display import compose
            from pcb_mobilenet_inspection import save_image
            preview, combined = compose(path, self.inspector.rois, result.get('report', {}),
                                        result['scratch']['report'], result['solder']['report'])
            result['combined'] = combined
            result['combined_preview'] = preview
            warnings = []
            try:
                save_image(folder/'combined_overlay.png', preview)
            except (OSError, RuntimeError, cv2.error) as exc:
                warnings.append(str(exc))
            try:
                with (folder/'full_inspection.json').open('x',encoding='utf-8') as stream:
                    json.dump(dict(source_path=str(path),snapshot=metadata,
                        bridge_success=not bool(result.get('bridge_error')),
                        bridge_report=str(folder/'report.json'),bridge_error=result.get('bridge_error'),
                        scratch_report=result['scratch']['report'],
                        insufficient_solder_report=result['solder']['report'],combined=combined,
                        pcb_overall_verdict=combined['verdict']),
                        stream,ensure_ascii=False,indent=2)
            except OSError as exc:
                warnings.append(str(exc))
            if warnings:
                result['save_warning'] = ' | '.join(warnings)
            self.completed.emit(result)
        except Exception as exc:
            error = dict(stage=getattr(exc,'stage',stage),message=str(exc),
                saved_path=str(path) if path else None,output_dir=str(folder) if folder else None)
            if folder is not None and not (folder/'report.json').exists():
                try:
                    with (folder/'report.json').open('x',encoding='utf-8') as stream:
                        json.dump(dict(success=False,counts=None,error=error),stream,ensure_ascii=False,indent=2)
                except OSError:
                    pass
            self.failed.emit(error)
        finally:
            self.snapshot = None


class ReferenceCaptureWorker(QThread):
    """Save a live reference frame without entering any inspection pipeline."""

    completed = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, operation, parent=None, capture_function=None):
        super().__init__(parent)
        self.operation = operation
        self.capture_function = capture_function or capture_ok_reference

    def run(self):
        path = None
        try:
            path = self.capture_function(self.operation)
            self.operation = None
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise RuntimeError(f"Đã lưu ảnh nhưng không đọc được để hiển thị: {path}")
            height, width = image.shape[:2]
            self.completed.emit(dict(path=str(path), width=width, height=height,
                                     image=image))
        except Exception as exc:
            self.failed.emit(dict(stage='capture', message=str(exc),
                                  saved_path=str(path) if path else None))
        finally:
            self.operation = None


class CaptureInspectionWorker(QThread):
    """Keep SDK frame saving and OpenCV work outside the Qt GUI thread."""

    capture_saved = pyqtSignal(str)
    raw_preview = pyqtSignal(object)
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, operation, output_dir, preview_size, parent=None,
                 experimental=False, experimental_rois=None, tracking_xy=False):
        super().__init__(parent)
        self.operation = operation
        self.output_dir = output_dir
        self.preview_size = preview_size
        self.experimental = experimental
        self.experimental_rois = experimental_rois
        self.tracking_xy = tracking_xy

    def run(self):
        stage = "capture"
        try:
            path = save_frame(self.operation, self.output_dir)
            self.operation = None  # no further SDK calls during analysis
            self.capture_saved.emit(str(path))
            stage = "inspection"
            if self.tracking_xy:
                result = inspect_tracking_capture(path, progress=self.progress.emit,
                                                  raw_preview=self.raw_preview.emit)
            elif self.experimental:
                result = inspect_experimental_capture(path, self.experimental_rois,
                    progress=self.progress.emit, raw_preview=self.raw_preview.emit,
                    preview_size=self.preview_size)
            else:
                result = inspect_capture(path, progress=self.progress.emit,
                                         raw_preview=self.raw_preview.emit,
                                         preview_size=self.preview_size)
            self.completed.emit(result)
        except Exception as exc:
            self.operation = None
            self.failed.emit(dict(stage=stage, message=str(exc)))

# %% Cell 2

class MainWindow(QMainWindow):

    def __init__(self, reference_capture=False, bridge_capture=False, inspector_factory=None):
        super().__init__()
        if bridge_capture and not reference_capture:
            raise ValueError('Bridge source capture cannot run with PCB inspection mode.')
        self.reference_capture = reference_capture
        self.bridge_capture = bridge_capture
        self.capture_subject = 'PCB BRIDGE' if bridge_capture else 'PCB OK chuẩn'

        self.setWindowTitle("PCB Solder Inspection")
        self.resize(1250, 800)

        self.device_list = MV_CC_DEVICE_INFO_LIST()
        self.camera = None
        self.camera_operation = None

        self.sdk_initialized = False
        self.connected = False
        self.grabbing = False
        self._inspection_worker = None
        self._model_worker = None
        self._model_ready = False
        self._model_error = None
        self._inspector = None
        self._capture_io_busy = False
        self._accept_inspection_result = False
        self._close_after_inspection = False
        self._test_crop_path = None
        self._test_crop_image = None
        self._test_rois_path = None
        self._test_roi_draft = []
        self._test_roi_dialog = None
        self._result_image_for_resize = None
        self._result_rescale_pending = False
        self._scratch_regions_checked = 0
        self._scratch_pcbs_checked = 0

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.build_ui()
        if self.reference_capture:
            self.setWindowTitle(f"PCB Solder Inspection | Chụp {self.capture_subject}")
            destination = BRIDGE_SOURCE_DIR if self.bridge_capture else REFERENCE_DIR
            self.btn_capture.setToolTip(f"Chụp {self.capture_subject}\nLưu ảnh gốc: {destination}")

        ret = MvCamera.MV_CC_Initialize()
        if ret == 0:
            self.sdk_initialized = True
            self.status.setText("SDK da san sang")
        else:
            self.status.setText(
                f"Loi khoi tao SDK: 0x{ret & 0xFFFFFFFF:08X}"
            )
        if not self.reference_capture:
            self._lock_legacy_controls()
            self.btn_capture.setToolTip('Kiểm tra cầu hàn giữa các chân cùng hàng hoặc cùng cột, xước và thiếu thiếc trên ảnh vừa chụp.')
            self.result_text.setText('Đang nạp mô hình kiểm tra PCB…')
            worker = ModelInitializationWorker(inspector_factory or create_mobilenet_inspector,self)
            self._model_worker = worker
            worker.ready.connect(self._on_model_ready)
            worker.failed.connect(self._on_model_failed)
            worker.finished.connect(self._on_model_initialized)
            worker.start()

    def _lock_legacy_controls(self):
        for control in (self.chk_bridge_test,self.chk_tracking_xy):
            blocked = control.blockSignals(True)
            control.setChecked(False)
            control.blockSignals(blocked)
        for control in (self.chk_bridge_test,self.chk_tracking_xy,self.btn_test_rois,self.btn_load_test_rois):
            control.setEnabled(False)
            control.setToolTip('Chế độ MobileNet kiểm tra các cặp ngang và dọc.')

    def _capture_enabled(self):
        return bool(self.connected and self.grabbing and self._inspection_worker is None
                    and (self.reference_capture or self._model_ready or self.chk_four_hole.isChecked()
                         or self.chk_sift_reference.isChecked() or self.chk_auto_rotation.isChecked())
                    and not self._close_after_inspection)

    def _on_alignment_experiment_changed(self, checked, other):
        if checked:
            other.setChecked(False)
        self.btn_capture.setEnabled(self._capture_enabled())

    def _on_model_ready(self, inspector):
        self._inspector = inspector
        self._model_ready = True
        if not self._close_after_inspection:
            self.result_text.setText('MobileNetV3-Small sẵn sàng | Cầu hàn ngang và dọc | Chưa kiểm tra PCB.')
            error = getattr(inspector,'scratch_initialization_error',None)
            if getattr(inspector,'scratch_inspector',None) is None and not error:
                error = 'Chưa khởi tạo nhánh xước.'
            if error:
                self.status.setText('Nhánh xước chưa sẵn sàng: '+error)
            self.btn_capture.setEnabled(self._capture_enabled())

    def _on_model_failed(self, message):
        self._model_error = message
        self._model_ready = False
        self.btn_capture.setEnabled(self._capture_enabled())
        if not self._close_after_inspection:
            self.result_text.setText('Không nạp được mô hình hoặc cấu hình ROI. Chưa có kết luận về PCB.')
            self.status.setText(message)
            if '--smoke-test' not in sys.argv:
                QMessageBox.critical(self,'Lỗi khởi tạo MobileNet',message)

    def _on_model_initialized(self):
        worker = self._model_worker
        self._model_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._close_after_inspection:
            QTimer.singleShot(0,self.close)

    # =================================================
    # GIAO DIEN
    # =================================================

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        title = QLabel("PCB SOLDER INSPECTION")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            background: #183650;
            color: white;
            font-size: 24px;
            font-weight: bold;
            padding: 15px;
            border-radius: 8px;
        """)
        layout.addWidget(title)

        # Hai khung hien thi anh
        image_row = QHBoxLayout()

        camera_group = QGroupBox("CAMERA TRUC TIEP")
        camera_layout = QVBoxLayout(camera_group)

        self.video = QLabel("CHUA KET NOI CAMERA")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(450, 350)
        self.video.setAttribute(Qt.WA_NativeWindow, True)
        self.video.setStyleSheet("""
            background: #101820;
            color: white;
            border: 2px solid #35536B;
            font-size: 17px;
        """)
        camera_layout.addWidget(self.video)

        result_group = QGroupBox('ẢNH VỪA CHỤP' if self.reference_capture else 'KẾT QUẢ KIỂM TRA PCB')
        result_layout = QVBoxLayout(result_group)

        self.result_image = QLabel("CHUA CO ANH")
        self.result_image.setAlignment(Qt.AlignCenter)
        self.result_image.setMinimumSize(450, 350)
        self.result_image.setStyleSheet("""
            background: #101820;
            color: white;
            border: 2px solid #35536B;
            font-size: 17px;
        """)
        result_layout.addWidget(self.result_image)
        self.result_image.installEventFilter(self)

        image_row.addWidget(camera_group)
        image_row.addWidget(result_group)
        layout.addLayout(image_row, stretch=1)

        self.result_text = QLabel("KET QUA: CHUA KIEM TRA")
        self.result_text.setAlignment(Qt.AlignCenter)
        self.result_text.setWordWrap(True)
        self.result_text.setStyleSheet("""
            background: #E8EEF4;
            color: #183650;
            font-size: 17px;
            font-weight: bold;
            padding: 12px;
            border-radius: 5px;
        """)
        layout.addWidget(self.result_text)

        self.status = QLabel("Trang thai: Chua ket noi")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("""
            background: #F1F4F7;
            color: #183650;
            padding: 9px;
            font-size: 13px;
        """)
        layout.addWidget(self.status)

        test_row = QHBoxLayout()
        self.chk_tracking_xy = QCheckBox('Tracking PCB X/Y (29 cặp ROI)')
        self.chk_tracking_xy.setToolTip('Tìm biên, crop PCB và chuẩn hóa về ảnh ROI gốc; giả định PCB không xoay hoặc đổi hình dạng.')
        self.chk_tracking_xy.setChecked(True)
        test_row.addWidget(self.chk_tracking_xy)
        self.chk_bridge_test = QCheckBox('Test cầu hàn (không ORB)')
        self.chk_bridge_test.setToolTip('Thử nghiệm riêng: cắt PCB và dùng ROI riêng; không kết luận PCB OK.')
        self.btn_test_rois = QPushButton('Chọn ROI test')
        self.btn_load_test_rois = QPushButton('Nạp ROI test đã lưu')
        self.btn_test_rois.setEnabled(False)
        self.btn_load_test_rois.setEnabled(False)
        test_row.addWidget(self.chk_bridge_test)
        test_row.addWidget(self.btn_test_rois)
        test_row.addWidget(self.btn_load_test_rois)
        self.chk_four_hole = QCheckBox('Thử nghiệm căn chỉnh 4 lỗ')
        self.chk_four_hole.setVisible(not self.reference_capture)
        self.chk_four_hole.setToolTip('Đối chiếu chiều đặt, 10 ROI và kiểm tra xước trong 8 vùng bằng EfficientNet-B0.')
        test_row.addWidget(self.chk_four_hole)
        self.chk_sift_reference = QCheckBox('Thử nghiệm SIFT với reference mới')
        self.chk_sift_reference.setVisible(not self.reference_capture)
        self.chk_sift_reference.setToolTip('Reference mới bằng SIFT. Kiểm tra cầu hàn, thiếu thiếc và 8 vùng xước.')
        test_row.addWidget(self.chk_sift_reference)
        self.chk_four_hole.toggled.connect(
            lambda checked: self._on_alignment_experiment_changed(checked, self.chk_sift_reference))
        self.chk_sift_reference.toggled.connect(
            lambda checked: self._on_alignment_experiment_changed(checked, self.chk_four_hole))
        self.chk_auto_rotation = QCheckBox('Auto Rotation')
        self.chk_auto_rotation.setVisible(not self.reference_capture)
        self.chk_auto_rotation.setToolTip(
            'Khi bật, ưu tiên thử nghiệm SIFT tự đưa PCB về 0°. Tắt để trở về chế độ đang chọn.')
        self.chk_auto_rotation.toggled.connect(lambda _: self.btn_capture.setEnabled(self._capture_enabled()))
        test_row.addWidget(self.chk_auto_rotation)
        test_row.addStretch()
        layout.addLayout(test_row)
        self.chk_bridge_test.toggled.connect(self._update_test_controls)
        self.chk_tracking_xy.toggled.connect(self._on_tracking_mode_changed)
        self.chk_bridge_test.toggled.connect(self._on_bridge_mode_changed)
        self.btn_test_rois.clicked.connect(self.select_test_rois)
        self.btn_load_test_rois.clicked.connect(self.load_test_rois)

        # Cac nut dieu khien
        row = QHBoxLayout()

        self.btn_connect = QPushButton("Ket noi camera")
        self.btn_start = QPushButton("Bat dau xem")
        self.btn_capture = QPushButton("Chup anh")
        self.btn_stop = QPushButton("Dung xem")
        self.btn_disconnect = QPushButton("Ngat ket noi")

        for btn in (
            self.btn_connect, self.btn_start,
            self.btn_capture, self.btn_stop,
            self.btn_disconnect
        ):
            btn.setMinimumHeight(42)
            btn.setStyleSheet("""
                QPushButton {
                    background: #246B9E;
                    color: white;
                    font-weight: bold;
                    border-radius: 5px;
                    padding: 7px;
                }
                QPushButton:hover { background: #3186BE; }
                QPushButton:disabled { background: #AAB5BF; }
            """)
            row.addWidget(btn)

        layout.addLayout(row)

        self.btn_connect.clicked.connect(self.connect_camera)
        self.btn_start.clicked.connect(self.start_camera)
        self.btn_capture.clicked.connect(self.capture_image)
        self.btn_stop.clicked.connect(self.stop_camera)
        self.btn_disconnect.clicked.connect(self.disconnect_camera)

        self.btn_start.setEnabled(False)
        self.btn_capture.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_disconnect.setEnabled(False)

    # =================================================
    # TIM CAC ANH DA DUOC LUU
    # =================================================

    def get_image_files(self):
        files = []

        # Chi quet cac thu muc da biet, tranh quet toan bo may
        folders = {
            os.getcwd(),
            self.output_dir,
            BASIC_DEMO
        }

        for folder in folders:
            if not os.path.isdir(folder):
                continue

            try:
                for path in Path(folder).iterdir():
                    if path.is_file() and path.suffix.lower() in (
                        ".bmp", ".png", ".jpg", ".jpeg"
                    ):
                        files.append(str(path))
            except OSError:
                pass

        return files

    def image_snapshot(self):
        snapshot = {}

        for path in self.get_image_files():
            try:
                snapshot[path] = os.path.getmtime(path)
            except OSError:
                pass

        return snapshot

    def find_new_image(self, snapshot):
        candidates = []

        for path in self.get_image_files():
            try:
                mtime = os.path.getmtime(path)

                if (
                    path not in snapshot
                    or mtime > snapshot[path] + 0.001
                ):
                    candidates.append((mtime, path))

            except OSError:
                pass

        if not candidates:
            return None

        candidates.sort(reverse=True)
        return candidates[0][1]

    # =================================================
    # KET NOI CAMERA
    # =================================================

    def connect_camera(self):
        if self.connected:
            return
        if not self.sdk_initialized:
            QMessageBox.warning(self, "SDK MVS", "SDK chua khoi tao thanh cong.")
            return

        ret = MvCamera.MV_CC_EnumDevices(
            MV_GIGE_DEVICE | MV_USB_DEVICE,
            self.device_list
        )

        if ret != 0 or self.device_list.nDeviceNum == 0:
            QMessageBox.warning(
                self, "Camera",
                "Khong tim thay camera. Hay kiem tra ket noi va MVS."
            )
            return

        self.camera = MvCamera()
        self.camera_operation = CameraOperation(
            self.camera, self.device_list, 0
        )

        ret = self.camera_operation.Open_device()

        if ret != 0:
            QMessageBox.critical(
                self, "Loi ket noi",
                f"Mo camera that bai: 0x{ret & 0xFFFFFFFF:08X}"
            )
            self.camera_operation = None
            self.camera = None
            return

        self.connected = True
        self.btn_connect.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.btn_disconnect.setEnabled(True)
        self.status.setText("Da ket noi camera")

    # =================================================
    # HIEN THI ANH TRUC TIEP
    # =================================================

    def start_camera(self):
        if not self.connected or self.grabbing:
            return

        ret = self.camera_operation.Start_grabbing(
            int(self.video.winId())
        )

        if ret != 0:
            QMessageBox.critical(
                self, "Loi",
                f"Khong the bat dau lay anh: 0x{ret & 0xFFFFFFFF:08X}"
            )
            return

        self.grabbing = True
        self.btn_start.setEnabled(False)
        self.btn_capture.setEnabled(self._capture_enabled())
        self.btn_stop.setEnabled(True)
        self.status.setText("Camera dang hien thi truc tiep")

    # =================================================
    # CHUP ANH VA HIEN THI ANH GOC O KHUNG BEN PHAI
    # =================================================

    def capture_image(self):
        if self._inspection_worker is not None:
            return
        if not self.connected or not self.grabbing:
            QMessageBox.information(
                self, "Thong bao", "Hay ket noi camera va bat dau xem truoc."
            )
            return
        if self.reference_capture:
            self._capture_reference()
            return
        four_hole = self.chk_four_hole.isChecked()
        sift_reference = self.chk_sift_reference.isChecked()
        auto_rotation = self.chk_auto_rotation.isChecked()
        if not (self._model_ready or four_hole or sift_reference or auto_rotation):
            QMessageBox.warning(self,'MobileNet chưa sẵn sàng',self._model_error or 'Đang nạp mô hình, vui lòng đợi.')
            return
        self._capture_io_busy = True
        self._accept_inspection_result = True
        self.btn_capture.setEnabled(False)
        try:
            snapshot = snapshot_frame(self.camera_operation)
        except Exception as exc:
            self._on_inspection_failed(dict(stage='capture',message=str(exc)))
            self._on_inspection_finished()
            return
        self._test_crop_path = None
        self._test_crop_image = None
        self._test_roi_draft = []
        self.btn_capture.setEnabled(False)
        self.chk_bridge_test.setEnabled(False)
        self.chk_tracking_xy.setEnabled(False)
        self.chk_four_hole.setEnabled(False)
        self.chk_sift_reference.setEnabled(False)
        self.chk_auto_rotation.setEnabled(False)
        self.btn_test_rois.setEnabled(False)
        self.btn_load_test_rois.setEnabled(False)
        # Protect the SDK handle only while the worker saves the current frame.
        self.btn_stop.setEnabled(False)
        self.btn_disconnect.setEnabled(False)
        self.result_image.clear()
        self._result_image_for_resize = None
        self.result_image.setText("Đang chụp và kiểm tra…")
        self.result_image.setToolTip("")
        self.result_text.setText("Đang lưu ảnh camera… Chưa có kết quả kiểm tra.")
        self.result_text.setToolTip("")
        self.status.setText('Đang kiểm tra lần chụp mới; chưa có kết luận về PCB.')
        worker = MobileNetCaptureWorker(snapshot, self._inspector, self, four_hole_experiment=four_hole,
                                        sift_reference_experiment=sift_reference, auto_rotation=auto_rotation)
        self._inspection_worker = worker
        worker.capture_saved.connect(self._on_capture_saved)
        worker.progress.connect(self._on_inspection_progress)
        worker.completed.connect(self._on_inspection_completed)
        worker.failed.connect(self._on_inspection_failed)
        worker.finished.connect(self._on_inspection_finished)
        worker.start()

    def _capture_reference(self):
        self._capture_io_busy = True
        self._accept_inspection_result = True
        self.btn_capture.setEnabled(False)
        try:
            snapshot = snapshot_frame(self.camera_operation)
        except Exception as exc:
            self._on_reference_failed(dict(message=str(exc)))
            self._on_inspection_finished()
            return
        for control in (self.btn_capture, self.btn_stop, self.btn_disconnect,
                        self.chk_bridge_test, self.chk_tracking_xy,
                        self.btn_test_rois, self.btn_load_test_rois):
            control.setEnabled(False)
        self._result_image_for_resize = None
        self.result_image.clear()
        self.result_image.setText(f"Đang chụp ảnh {self.capture_subject}…")
        self.result_image.setToolTip("")
        self.result_text.setText(f"Đang lưu ảnh {self.capture_subject} từ camera…")
        self.result_text.setToolTip("")
        worker = ReferenceCaptureWorker(snapshot, self,
            capture_function=capture_bridge_source if self.bridge_capture else None)
        self._inspection_worker = worker
        worker.completed.connect(self._on_reference_completed)
        worker.failed.connect(self._on_reference_failed)
        worker.finished.connect(self._on_inspection_finished)
        worker.start()

    def _on_reference_completed(self, result):
        if self._close_after_inspection:
            return
        self.show_image(result['image'], self.result_image)
        message = (f"Chụp ảnh {self.capture_subject} thành công | "
                   f"{result['width']} × {result['height']} px\n{result['path']}")
        self.result_text.setText(message)
        self.result_text.setToolTip(message)
        self.result_image.setToolTip(result['path'])
        self.status.setText(message)

    def _on_reference_failed(self, error):
        if self._close_after_inspection:
            return
        message = error['message']
        if error.get('saved_path'):
            message += "\nẢnh đã lưu được giữ tại: " + error['saved_path']
        self._result_image_for_resize = None
        self.result_image.clear()
        self.result_image.setText(f"Không hiển thị được ảnh {self.capture_subject}")
        self.result_text.setText(f"Chụp ảnh {self.capture_subject} chưa hoàn tất: " + message)
        self.status.setText(f"Chụp ảnh {self.capture_subject} chưa hoàn tất: " + message)
        QMessageBox.critical(self, f"Lỗi chụp ảnh {self.capture_subject}", message)

    def _on_capture_saved(self, path):
        self._capture_io_busy = False
        if not self._close_after_inspection:
            self.btn_stop.setEnabled(self.grabbing)
            self.btn_disconnect.setEnabled(self.connected)
            self.status.setText(f"Đã lưu ảnh gốc: {path}")

    def _on_raw_preview(self, image):
        if self._accept_inspection_result and not self._close_after_inspection:
            self.show_image(image, self.result_image)

    def _on_inspection_progress(self, text):
        if self._accept_inspection_result and not self._close_after_inspection:
            self.result_text.setText(text)

    def _publish_combined(self, result):
        from pcb_combined_display import ratio_text

        summary = result['combined']
        ratios = summary['ratios']
        scratch = ratios['scratch']
        if scratch is not None:
            self._scratch_regions_checked += scratch[0]
            self._scratch_pcbs_checked += scratch[1]
            scratch_text = ratio_text((self._scratch_regions_checked, self._scratch_pcbs_checked))
            scratch_text += f' (phiên này, ảnh vừa chụp: {scratch[0]} ứng viên)'
        else:
            scratch_text = ratio_text(None)
        verdict = summary['verdict'] or 'Chưa đủ kết quả'
        lines = [
            'Tỷ lệ cầu hàn: '+ratio_text(ratios['bridge']),
            'Tỷ lệ thiếu thiếc: '+ratio_text(ratios['solder'])+(
                f' ({summary["solder_skipped"]} chân bỏ qua do cầu hàn)' if summary['solder_skipped'] else ''),
            'Tỷ lệ xước: '+scratch_text,
            'Kết luận tổng thể: '+verdict,
            'Đỏ: cầu hàn · Xanh lam: nghi thiếu thiếc · Magenta: ứng viên xước',
        ]
        if verdict == 'NG' and scratch and scratch[0]:
            lines.append('Xước V2 là ứng viên chưa xác nhận và được tính vào kết luận sàng lọc.')
        output_dir = str(result['output_dir'])
        details = [output_dir, 'Tỷ lệ xước cộng dồn theo các lần chụp xử lý xước thành công trong phiên.']
        for name, error in (
            ('Cầu hàn', (result.get('bridge_error') or {}).get('message')),
            ('Xước', result['scratch']['report'].get('error')),
            ('Thiếu thiếc', result['solder']['report'].get('error')),
        ):
            if error:
                details.append(name+': '+str(error))
        self.show_image(result['combined_preview'], self.result_image)
        self.result_text.setText('\n'.join(lines))
        self.result_text.setToolTip('\n'.join(details))
        self.result_image.setToolTip('\n'.join(details))
        self.status.setText('Kết quả kiểm tra: '+output_dir+
            (' | Lỗi lưu: '+result['save_warning'] if result.get('save_warning') else ''))

    def _publish_four_hole(self, result):
        report = result['report']
        rows = report['roi_results']
        counts = {label: sum(row['status'] == label for row in rows)
                  for label in ('PASS', 'FAIL', 'UNCERTAIN')}
        orientation = {None: 'Chưa đối chiếu', 'UPRIGHT': 'Đúng chiều', 'ROTATED_180': 'Xoay 180°',
                       'UNCERTAIN': 'Chưa xác nhận chiều'}[report['orientation']]
        summary = [f'Thử nghiệm 4 lỗ: {report["status"]} | {orientation}',
                   f'{len(rows)}/10 ROI đã đối chiếu | PASS {counts["PASS"]} | FAIL {counts["FAIL"]} | '
                   f'UNCERTAIN {counts["UNCERTAIN"]}']
        if rows:
            summary.append('Xanh lá: PASS · Đỏ: FAIL · Cam: UNCERTAIN')
        if report.get('error'):
            summary.append(report['error'])
        scratch = result['scratch']
        if scratch['success']:
            ids = [row['region'] for row in scratch['results'] if row['prediction'] == 'SCRATCH']
            summary.append(f'Xước EfficientNet-B0: {len(ids)}/8 vùng nghi xước'
                           + (' · Magenta: '+', '.join(ids) if ids else ''))
        else:
            summary.append('Xước EfficientNet-B0: chưa đánh giá · '+scratch['error'])
        if result['preview_image'] is not None:
            self.show_image(result['preview_image'], self.result_image)
        else:
            self.result_image.setText('Chưa có ảnh căn chỉnh hợp lệ.')
        path = str(result['output_dir'])
        details = '\n'.join([path, *(f"{r['roi_id']}: {r['status']} ({r['reason']})" for r in rows),
                             *(f"Vùng xước {r['region']}: {r['prediction']}" for r in scratch['results'])])
        self.result_image.setToolTip(details)
        self.result_text.setToolTip(details)
        self.result_text.setText('\n'.join(summary))
        self.status.setText('Kết quả thử nghiệm căn chỉnh: '+path)

    def _publish_sift_reference(self, result):
        from pcb_combined_display import ratio_text

        report = result['report']
        sift = report.get('sift', {})
        summary = [f'Thử nghiệm reference mới | SIFT: {report["sift_status"]}']
        rotation = report.get('auto_rotation')
        if rotation is not None:
            angle = rotation['detected_clockwise']
            correction = rotation['correction_clockwise']
            text = (f'Phát hiện {angle}° · Hiệu chỉnh {correction}° theo chiều kim đồng hồ'
                    if angle is not None else 'Chưa xác định được hướng')
            summary.append(f'Auto Rotation: {rotation["status"]} · {text}')
            direct = rotation.get('direct')
            if direct:
                summary.append(f'Nhận hướng: {direct["inliers"]}/{direct["mutual_matches"]} inlier')
        if sift:
            summary.append(f'{sift["inliers"]}/{sift["mutual_matches"]} inlier '
                           f'({sift["inlier_ratio"]:.1%}) | {sift["orientation"]}')
        if report['overlay_roi_count']:
            overlay_status = ('đã xác minh' if report['roi_status'] == 'VERIFIED'
                              else 'chưa xác minh, màu cam')
            summary.append(f'Overlay {report["overlay_roi_count"]}/25 ROI | {overlay_status}')
        elif rotation is not None:
            summary.append('25 ROI: chưa xác minh')
        branches = [('Cầu hàn', 'bridge', report), ('Thiếu thiếc', 'solder', result['solder']),
                    ('Xước EfficientNet-B0', 'scratch', result['scratch'])]
        for label, key, branch in branches:
            ratio = result['ratios'][key]
            summary.append(f'{label}: {ratio_text(ratio)}'
                           + (f' · {branch["error"]}' if ratio is None and branch.get('error') else ''))
        summary.append('Kết luận thử nghiệm: '+(result['verdict'] or 'CHƯA CÓ KẾT LUẬN'))
        if result['solder'].get('mapping_warning'):
            summary.append('Đối chiếu chân cầu hàn và thiếu thiếc chưa xác minh.')
        predictions = report.get('predictions', [])
        if predictions:
            summary.append(f'Cầu hàn: {report["counts"]["OK"]} OK · Đỏ: BRIDGE · Xanh: OK')
        if result['preview_image'] is not None:
            self.show_image(result['preview_image'], self.result_image)
        else:
            self.result_image.setText('Chưa có ảnh kết quả SIFT.')
        path = str(result['output_dir'])
        details = '\n'.join([*summary, *(f'{row["roi_id"]}: {row["label"]}' for row in predictions), path])
        self.result_image.setToolTip(details)
        self.result_text.setToolTip(details)
        self.result_text.setText('\n'.join(summary))
        self.status.setText('Kết quả thử nghiệm SIFT: '+path)

    def _on_inspection_completed(self, result):
        if not self._accept_inspection_result or self._close_after_inspection:
            return
        if not self.reference_capture:
            if 'sift_reference_experiment' in result:
                self._publish_sift_reference(result['sift_reference_experiment'])
                return
            if 'four_hole_experiment' in result:
                self._publish_four_hole(result['four_hole_experiment'])
                return
            self._publish_combined(result)
            return
        report = result['report']
        if report.get('tracking_xy'):
            self.show_image(result['preview_image'], self.result_image)
            self.status.setText('Kết quả tracking X/Y: '+result['output_dir'])
            self.result_image.setToolTip('Ảnh PCB đã crop và chuẩn hóa. Xanh lá: biên PCB; vàng: ROI; xanh dương: 29 cặp.\n'+result['output_dir'])
            self.result_text.setToolTip('Tracking vị trí ROI; chưa kiểm tra chất lượng mối hàn.\n'+result['output_dir'])
            if report['detection_success']:
                width, height = report['normalized_size']
                self.result_text.setText(f'PCB đã crop: {width} × {height} px | {report["mapped_pair_count"]}/29 cặp ROI\n'
                    'Kiểm tra vị trí ROI bằng mắt; chưa kết luận chất lượng mối hàn.')
            else:
                self.result_image.setToolTip('Ảnh gốc; không vẽ ROI.\n'+result['output_dir'])
                self.result_text.setText('Không xác nhận được biên PCB. Đã giữ ảnh gốc, không vẽ ROI.')
                QMessageBox.warning(self, 'Tracking PCB X/Y thất bại',
                    'Không xác nhận được biên PCB hoặc dữ liệu ảnh chuẩn. Không đặt ROI.\n'+str(report['error']))
            return
        if report.get('experimental'):
            self._show_test_result(result)
            return
        self.show_image(result['preview_image'], self.result_image)
        counts = report['pair_counts']
        self.result_text.setText(
            f"Đã kiểm tra: {report['executed_pair_count']}/{report['expected_pair_count']} cặp | "
            f"Nghi ngờ cầu hàn: {counts['bridge_candidate']} | "
            f"Chưa đủ dữ liệu: {counts['insufficient_data']}")
        details = (f"Không quan sát thấy nối: {counts['no_connection_observed']} (không đồng nghĩa PCB OK).\n"
                   "Đỏ: bridge_candidate; vàng: insufficient_data.\n"
                   "Các cặp chưa đủ dữ liệu: " + ", ".join(result['insufficient_pair_ids']))
        self.result_text.setToolTip(details)
        self.result_image.setToolTip(details + "\nKết quả: " + result['output_dir'])
        self.status.setText(f"Kết quả: {result['output_dir']}")
        if report['error']:
            self.result_text.setText("Kiểm tra chưa hoàn tất. " + report['error'])
            QMessageBox.warning(self, "Chưa đủ dữ liệu kiểm tra", report['error'] + "\nẢnh gốc và báo cáo: " + result['output_dir'])

    def _on_inspection_failed(self, error):
        self._capture_io_busy = False
        if not self._accept_inspection_result or self._close_after_inspection:
            return
        title = "Lỗi chụp ảnh" if error['stage'] == 'capture' else "Lỗi kiểm tra/lưu kết quả"
        self._result_image_for_resize = None
        self.result_image.clear()
        self.result_image.setText('Kiểm tra thất bại — chưa có kết luận về PCB.')
        self.result_image.setToolTip('')
        self.result_text.setToolTip('')
        self.result_text.setText('Chưa có kết luận về PCB. ' + title + ": " + error['message'])
        self.status.setText("Tác vụ thất bại; chưa có kết luận về PCB.")
        location = error.get('output_dir') or error.get('saved_path')
        QMessageBox.critical(self, title, error['message']+('\nẢnh/kết quả được giữ tại: '+location if location else ''))

    def _on_inspection_finished(self):
        worker = self._inspection_worker
        self._inspection_worker = None
        self._capture_io_busy = False
        if worker is not None:
            worker.deleteLater()
        if self._close_after_inspection:
            QTimer.singleShot(0, self.close)
            return
        self.btn_capture.setEnabled(self._capture_enabled())
        self.btn_stop.setEnabled(self.grabbing)
        self.btn_disconnect.setEnabled(self.connected)
        self.chk_bridge_test.setEnabled(self.reference_capture)
        self.chk_tracking_xy.setEnabled(self.reference_capture)
        self.chk_four_hole.setEnabled(not self.reference_capture)
        self.chk_sift_reference.setEnabled(not self.reference_capture)
        self.chk_auto_rotation.setEnabled(not self.reference_capture)
        self._update_test_controls()

    def _on_tracking_mode_changed(self, checked):
        if checked:
            self.chk_bridge_test.setChecked(False)
        self._update_test_controls()

    def _on_bridge_mode_changed(self, checked):
        if checked:
            self.chk_tracking_xy.setChecked(False)
        self._update_test_controls()

    def _update_test_controls(self, checked=None):
        if not self.reference_capture:
            self._lock_legacy_controls()
            return
        enabled = bool(self.chk_bridge_test.isChecked() and
            self._test_crop_path and self._test_crop_image is not None and
            self._accept_inspection_result and self._inspection_worker is None and
            not self._close_after_inspection)
        self.btn_test_rois.setEnabled(enabled)
        self.btn_load_test_rois.setEnabled(enabled)

    def _show_test_result(self, result):
        report, counts = result['report'], result['report']['pair_counts']
        self.show_image(result['preview_image'], self.result_image)
        new_crop = result.get('crop_path')
        if new_crop != self._test_crop_path:
            self._test_roi_draft = []
        self._test_crop_path = new_crop
        self._test_crop_image = result.get('roi_image')
        candidates = ', '.join(result['candidate_pair_ids']) or 'không có'
        message = (f"THỬ NGHIỆM — chưa xác nhận độ chính xác | {report['executed_pair_count']}/29 cặp\n"
                   f"bridge_candidate: {counts['bridge_candidate']} | "
                   f"no_connection_observed: {counts['no_connection_observed']} | "
                   f"insufficient_data: {counts['insufficient_data']}\nCặp nghi ngờ: {candidates}")
        if report.get('reason'):
            message += '\nChưa hoàn tất: '+report['reason']
            if result.get('roi_required'):
                message += '\nBấm Chọn ROI test để đánh dấu mối hàn trên ảnh cắt này.'
        self.result_text.setText(message)
        details = ('Không đồng nghĩa PCB OK. ROI 30–32 bị loại.\n'
                   'Các cặp chưa đủ dữ liệu: '+', '.join(result['insufficient_pair_ids'])+
                   '\nKết quả: '+result['output_dir'])
        self.result_text.setToolTip(details)
        self.result_image.setToolTip(details)
        self.status.setText('Kết quả thử nghiệm: '+result['output_dir'])
        self._update_test_controls()

    def select_test_rois(self):
        if (self._inspection_worker is not None or self._test_crop_image is None or
                not self._accept_inspection_result or not self.chk_bridge_test.isChecked()):
            return
        dialog = CropRoiDialog(self._test_crop_image, self._test_crop_path, self, self._test_roi_draft)
        self._test_roi_dialog = dialog
        accepted = dialog.exec_() == QDialog.Accepted
        self._test_roi_draft = dialog.boxes.copy()
        document = dialog.document()
        self._test_roi_dialog = None
        dialog.deleteLater()
        if not accepted:
            self.status.setText(f'Chưa đủ ROI test: đã giữ tạm {len(self._test_roi_draft)}/31 ROI; chưa phân tích thêm.')
            return
        try:
            roi_path = save_roi_selection(document)
        except Exception as exc:
            QMessageBox.critical(self, 'Không lưu được ROI test', str(exc))
            return
        self._start_test_analysis(roi_path)

    def load_test_rois(self):
        if (self._inspection_worker is not None or self._test_crop_image is None or
                not self._accept_inspection_result or not self.chk_bridge_test.isChecked()):
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Nạp ROI thử nghiệm cho ảnh cắt hiện tại',
                                             str(Path(self._test_crop_path).parent), 'ROI JSON (*.json)')
        if path:
            # Source/crop compatibility is checked in the worker before analysis.
            self._start_test_analysis(path)

    def _start_test_analysis(self, roi_path):
        if not self.reference_capture:
            return
        self._test_rois_path = roi_path
        self._accept_inspection_result = True
        self.btn_capture.setEnabled(False)
        self.chk_bridge_test.setEnabled(False)
        self.chk_tracking_xy.setEnabled(False)
        self.btn_test_rois.setEnabled(False)
        self.btn_load_test_rois.setEnabled(False)
        self.result_text.setText('Đang kiểm tra 29 cặp trên ảnh cắt với ROI test vừa chọn…')
        worker = ExperimentalAnalysisWorker(self._test_crop_path, self._test_rois_path,
            (max(1, self.result_image.width()), max(1, self.result_image.height())), self)
        self._inspection_worker = worker
        worker.progress.connect(self._on_inspection_progress)
        worker.completed.connect(self._on_inspection_completed)
        worker.failed.connect(self._on_inspection_failed)
        worker.finished.connect(self._on_inspection_finished)
        worker.start()

    # =================================================
    # XU LY ANH BAN DAU BANG OPENCV
    # =================================================

    def process_image(self, image):
        # Chuyen sang anh xam
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Giam nhieu
        blurred = cv2.GaussianBlur(
            gray, (5, 5), 0
        )

        # Tim duong bien de quan sat cau truc tren PCB
        edges = cv2.Canny(
            blurred, 50, 150
        )

        # Chuyen anh xam thanh anh mau de hien thi
        result = cv2.cvtColor(
            edges, cv2.COLOR_GRAY2BGR
        )

        return result

    # =================================================
    # HIEN THI ANH OPENCV LEN GIAO DIEN
    # =================================================

    def show_image(self, image, label):
        if image is None:
            return
        if label is self.result_image:
            self._result_image_for_resize = image
        if len(image.shape) == 2:
            height, width = image.shape
            qimage = QImage(
                image.data, width, height,
                image.strides[0],
                QImage.Format_Grayscale8
            ).copy()
        else:
            rgb = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )
            height, width, channels = rgb.shape

            qimage = QImage(
                rgb.data, width, height,
                rgb.strides[0],
                QImage.Format_RGB888
            ).copy()

        pixmap = QPixmap.fromImage(qimage)
        pixmap = pixmap.scaled(
            label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        label.setPixmap(pixmap)

    def eventFilter(self, watched, event):
        # Result text changes the image label's available height. Rescale after
        # layout settles so the PCB/candidate marks cannot be clipped by QLabel.
        if (watched is getattr(self, 'result_image', None) and event.type() == QEvent.Resize and
                not self._result_rescale_pending):
            self._result_rescale_pending = True
            QTimer.singleShot(0, self._rescale_result_image)
        return super().eventFilter(watched, event)

    def _rescale_result_image(self):
        self._result_rescale_pending = False
        if self._result_image_for_resize is not None and self.result_image.pixmap() is not None:
            self.show_image(self._result_image_for_resize, self.result_image)

    # =================================================
    # DUNG CAMERA
    # =================================================

    def stop_camera(self):
        if self._capture_io_busy:
            return
        if self.grabbing and self.camera_operation:
            self.camera_operation.Stop_grabbing()

        self.grabbing = False
        self.btn_start.setEnabled(self.connected)
        self.btn_capture.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.status.setText("Da dung xem camera")

    # =================================================
    # NGAT KET NOI
    # =================================================

    def disconnect_camera(self):
        if self._capture_io_busy:
            return
        self._accept_inspection_result = False
        if self.grabbing:
            self.stop_camera()

        if self.camera_operation:
            self.camera_operation.Close_device()

        self.camera_operation = None
        self.camera = None
        self.connected = False

        self.btn_connect.setEnabled(True)
        self.btn_start.setEnabled(False)
        self.btn_capture.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_disconnect.setEnabled(False)

        self.video.setText("CHUA KET NOI CAMERA")
        self.result_image.clear()
        self.result_image.setText("CHUA CO ANH")
        self.result_text.setText("KET QUA: CHUA KIEM TRA")
        self.result_image.setToolTip("")
        self.result_text.setToolTip("")
        self.status.setText("Da ngat ket noi")

    # =================================================
    # DONG CHUONG TRINH
    # =================================================

    def closeEvent(self, event):
        if self._test_roi_dialog is not None:
            self._test_roi_dialog.reject()
        if self._inspection_worker is not None or self._model_worker is not None:
            # Do not release a camera handle in use or destroy a running QThread.
            self._close_after_inspection = True
            self._accept_inspection_result = False
            self.result_text.setText("Đang hoàn tất tác vụ và lưu dữ liệu trước khi đóng…")
            for button in (self.btn_connect, self.btn_start, self.btn_capture, self.btn_stop, self.btn_disconnect):
                button.setEnabled(False)
            self.chk_bridge_test.setEnabled(False)
            self.chk_tracking_xy.setEnabled(False)
            self.chk_four_hole.setEnabled(False)
            self.chk_sift_reference.setEnabled(False)
            self.chk_auto_rotation.setEnabled(False)
            self.btn_test_rois.setEnabled(False)
            self.btn_load_test_rois.setEnabled(False)
            event.ignore()
            return
        try:
            self.disconnect_camera()

            if self.sdk_initialized:
                MvCamera.MV_CC_Finalize()
                self.sdk_initialized = False

        except Exception as exc:
            print("Loi khi dong chuong trinh:", exc)

        event.accept()



def resolve_capture_mode(arguments):
    """Default to MobileNet inspection; retain explicit data-collection modes."""
    choices = {'--capture-bridge': 'bridge', '--capture-ok': 'ok', '--inspect-pcb': 'inspection'}
    selected = [mode for flag, mode in choices.items() if flag in arguments]
    if len(selected) > 1:
        raise ValueError('Choose only one of --capture-bridge, --capture-ok, --inspect-pcb.')
    return selected[0] if selected else 'inspection'


def main():
    """Khoi chay doc lap; --smoke-test kiem tra giao dien roi tu dong dong."""
    smoke_test = "--smoke-test" in sys.argv
    try:
        mode = resolve_capture_mode(sys.argv[1:])
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if smoke_test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(reference_capture=mode != 'inspection',
                        bridge_capture=mode == 'bridge')
    window.show()
    if smoke_test:
        from PyQt5.QtCore import QTimer
        if not window.sdk_initialized: 
            window.close()
            return 1
        QTimer.singleShot(600, window.close)
    result = app.exec_()
    if smoke_test:
        if not window.reference_capture and not window._model_ready:
            print('SMOKE TEST FAILED: MobileNet initialization failed.')
            return 1
        print("SMOKE TEST OK: UI opened, SDK initialized, window closed.")
    return result


if __name__ == "__main__":
    sys.exit(main())
