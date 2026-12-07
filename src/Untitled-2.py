
import os
import sys
import ctypes
from datetime import datetime

import cv2
import numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout, QMessageBox
)

# =====================================================
# 1. TIM DUONG DAN SDK HIKROBOT MVS
# =====================================================

MVS_PATHS = [
    r"C:\Program Files (x86)\MVS\Development\Samples\Python",
    r"C:\Program Files\MVS\Development\Samples\Python",
]

MVS_PYTHON = next(
    (p for p in MVS_PATHS if os.path.isdir(p)),
    None
)

if MVS_PYTHON is None:
    raise FileNotFoundError(
        "Khong tim thay Python Samples cua MVS. "
        "Hay sua MVS_PATHS theo vi tri cai dat tren may."
    )

BASIC_DEMO = os.path.join(
    MVS_PYTHON, "AreaScanCamera", "BasicDemo"
)
MV_IMPORT = os.path.join(MVS_PYTHON, "MvImport")

for path in (MV_IMPORT, BASIC_DEMO):
    if path not in sys.path:
        sys.path.insert(0, path)

from MvCameraControl_class import *
from CamOperation_class import CameraOperation


# =====================================================
# 2. THU MUC LUU ANH - TUONG THICH NOTEBOOK VA PYTHON
# =====================================================

try:
    PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    PROJECT_DIR = os.getcwd()

IMAGE_DIR = os.path.join(PROJECT_DIR, "images")
os.makedirs(IMAGE_DIR, exist_ok=True)

print("Thu muc luu anh:", IMAGE_DIR)


# =====================================================
# 3. GIAO DIEN CHINH
# =====================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("PCB Solder Inspection")
        self.resize(1100, 760)

        self.device_list = MV_CC_DEVICE_INFO_LIST()
        self.camera = None
        self.camera_operation = None

        self.sdk_initialized = False
        self.connected = False
        self.grabbing = False

        self.build_ui()

        ret = MvCamera.MV_CC_Initialize()

        if ret == 0:
            self.sdk_initialized = True
            self.status.setText("SDK da san sang")
        else:
            self.status.setText(
                f"Loi khoi tao SDK: 0x{ret & 0xFFFFFFFF:08X}"
            )

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        title = QLabel("PCB SOLDER INSPECTION")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            background-color: #183650;
            color: white;
            font-size: 24px;
            font-weight: bold;
            padding: 18px;
            border-radius: 8px;
        """)
        layout.addWidget(title)

        subtitle = QLabel("HE THONG KIEM TRA MOI HAN PCB")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet(
            "font-size: 14px; color: #40566B; padding: 4px;"
        )
        layout.addWidget(subtitle)

        self.video = QLabel("CHUA KET NOI CAMERA")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(640, 430)
        self.video.setAttribute(Qt.WA_NativeWindow, True)
        self.video.setStyleSheet("""
            background-color: #101820;
            color: #DCE6ED;
            border: 2px solid #35536B;
            border-radius: 8px;
            font-size: 20px;
        """)
        layout.addWidget(self.video, stretch=1)

        self.status = QLabel("Trang thai: Chua ket noi")
        self.status.setStyleSheet("""
            background-color: #E8EEF4;
            color: #183650;
            padding: 10px;
            border-radius: 5px;
            font-size: 14px;
        """)
        layout.addWidget(self.status)

        row = QHBoxLayout()

        self.btn_connect = QPushButton("Ket noi camera")
        self.btn_start = QPushButton("Bat dau xem")
        self.btn_capture = QPushButton("Chup anh")
        self.btn_stop = QPushButton("Dung xem")
        self.btn_disconnect = QPushButton("Ngat ket noi")

        for btn in (
            self.btn_connect, self.btn_start, self.btn_capture,
            self.btn_stop, self.btn_disconnect
        ):
            btn.setMinimumHeight(44)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #246B9E;
                    color: white;
                    font-size: 13px;
                    font-weight: bold;
                    border: none;
                    border-radius: 5px;
                    padding: 8px;
                }
                QPushButton:hover {
                    background-color: #3186BE;
                }
                QPushButton:disabled {
                    background-color: #AAB5BF;
                }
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
    # 4. KET NOI CAMERA
    # =================================================

    def connect_camera(self):
        if not self.sdk_initialized:
            QMessageBox.warning(
                self, "Loi", "SDK chua khoi tao thanh cong."
            )
            return

        if self.connected:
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
    # 5. HIEN THI ANH TRUC TIEP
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
                f"Bat dau lay anh that bai: 0x{ret & 0xFFFFFFFF:08X}"
            )
            return

        self.grabbing = True
        self.btn_start.setEnabled(False)
        self.btn_capture.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.status.setText("Camera dang hien thi truc tiep")

    # =================================================
    # 6. CHUP ANH TU CAMERA VA LUU FILE
    # =================================================

    def capture_image(self):
        if not self.connected or not self.grabbing:
            QMessageBox.information(
                self, "Thong bao",
                "Hay ket noi camera va bat dau xem truoc."
            )
            return

        # Dung luong xem truoc khi lay frame rieng.
        self.camera_operation.Stop_grabbing()
        self.grabbing = False

        saved_path = None
        error_message = None

        try:
            payload = MVCC_INTVALUE()
            ctypes.memset(
                ctypes.byref(payload), 0, ctypes.sizeof(payload)
            )

            ret = self.camera.MV_CC_GetIntValue(
                "PayloadSize", payload
            )

            if ret != 0:
                raise RuntimeError(
                    f"Khong doc duoc PayloadSize: "
                    f"0x{ret & 0xFFFFFFFF:08X}"
                )

            buffer_size = int(payload.nCurValue)

            if buffer_size <= 0:
                raise RuntimeError("Kich thuoc bo dem anh khong hop le.")

            buffer = (ctypes.c_ubyte * buffer_size)()
            frame_info = MV_FRAME_OUT_INFO_EX()

            ctypes.memset(
                ctypes.byref(frame_info),
                0, ctypes.sizeof(frame_info)
            )

            ret = self.camera.MV_CC_GetOneFrameTimeout(
                buffer, buffer_size, frame_info, 1000
            )

            if ret != 0:
                raise RuntimeError(
                    f"Khong lay duoc frame: 0x{ret & 0xFFFFFFFF:08X}"
                )

            width = int(frame_info.nWidth)
            height = int(frame_info.nHeight)
            pixel_type = int(frame_info.enPixelType)
            frame_length = int(frame_info.nFrameLen)

            if width <= 0 or height <= 0:
                raise RuntimeError("Kich thuoc anh khong hop le.")

            if frame_length <= 0 or frame_length > buffer_size:
                raise RuntimeError("Do dai frame khong hop le.")

            raw = np.ctypeslib.as_array(buffer)[:frame_length].copy()

            if pixel_type == PixelType_Gvsp_Mono8:
                expected = width * height
                if raw.size < expected:
                    raise RuntimeError("Du lieu Mono8 khong day du.")
                image = raw[:expected].reshape(height, width)

            elif pixel_type == PixelType_Gvsp_RGB8_Packed:
                expected = width * height * 3
                if raw.size < expected:
                    raise RuntimeError("Du lieu RGB khong day du.")
                image = raw[:expected].reshape(height, width, 3)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            elif pixel_type == PixelType_Gvsp_BGR8_Packed:
                expected = width * height * 3
                if raw.size < expected:
                    raise RuntimeError("Du lieu BGR khong day du.")
                image = raw[:expected].reshape(height, width, 3)

            else:
                raise RuntimeError(
                    "Dinh dang pixel camera chua duoc ho tro. "
                    f"Ma pixel type: {pixel_type}. "
                    "Can them buoc chuyen doi pixel theo SDK MVS."
                )

            filename = datetime.now().strftime(
                "PCB_%Y%m%d_%H%M%S_%f.png"
            )
            saved_path = os.path.join(IMAGE_DIR, filename)

            if not cv2.imwrite(saved_path, image):
                raise RuntimeError("Khong ghi duoc file anh.")

        except Exception as exc:
            error_message = str(exc)

        finally:
            # Khoi dong lai live view.
            try:
                ret = self.camera_operation.Start_grabbing(
                    int(self.video.winId())
                )

                if ret == 0:
                    self.grabbing = True
                    self.btn_start.setEnabled(False)
                    self.btn_capture.setEnabled(True)
                    self.btn_stop.setEnabled(True)
                else:
                    self.grabbing = False
                    self.btn_start.setEnabled(True)
                    self.btn_capture.setEnabled(False)
                    self.btn_stop.setEnabled(False)

                    if error_message is None:
                        error_message = (
                            "Khong khoi dong lai live view: "
                            f"0x{ret & 0xFFFFFFFF:08X}"
                        )

            except Exception as exc:
                self.grabbing = False
                self.btn_start.setEnabled(True)
                self.btn_capture.setEnabled(False)
                self.btn_stop.setEnabled(False)

                if error_message is None:
                    error_message = str(exc)

        if error_message:
            self.status.setText("Chup anh that bai")
            QMessageBox.critical(
                self, "Loi chup anh", error_message
            )
            return

        self.status.setText(
            f"Da luu anh: {os.path.basename(saved_path)}"
        )
        QMessageBox.information(
            self, "Chup anh thanh cong",
            f"Anh da duoc luu tai:\n{saved_path}"
        )

    # =================================================
    # 7. DUNG XEM
    # =================================================

    def stop_camera(self):
        if self.grabbing and self.camera_operation:
            self.camera_operation.Stop_grabbing()

        self.grabbing = False
        self.btn_start.setEnabled(self.connected)
        self.btn_capture.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.status.setText("Da dung xem camera")

    # =================================================
    # 8. NGAT KET NOI
    # =================================================

    def disconnect_camera(self):
        if self.grabbing:
            self.stop_camera()

        if self.camera_operation:
            try:
                self.camera_operation.Close_device()
            except Exception as exc:
                print("Loi dong camera:", exc)

        self.camera_operation = None
        self.camera = None
        self.connected = False

        self.btn_connect.setEnabled(True)
        self.btn_start.setEnabled(False)
        self.btn_capture.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_disconnect.setEnabled(False)

        self.video.setText("CHUA KET NOI CAMERA")
        self.status.setText("Da ngat ket noi")

    # =================================================
    # 9. DONG CHUONG TRINH
    # =================================================

    def closeEvent(self, event):
        try:
            self.disconnect_camera()

            if self.sdk_initialized:
                MvCamera.MV_CC_Finalize()
                self.sdk_initialized = False

        except Exception as exc:
            print("Loi khi dong chuong trinh:", exc)

        event.accept()


# =====================================================
# 10. KHOI CHAY UNG DUNG
# =====================================================

# Neu chay lai cell Notebook, dong cua so cu truoc.
try:
    old_window = window
    old_window.close()
    old_window.deleteLater()
except (NameError, RuntimeError):
    pass

app = QApplication.instance()

if app is None:
    app = QApplication(sys.argv)

window = MainWindow()
window.show()

# Trong Notebook, khong goi app.exec_() truc tiep.
# Neu chay file .py doc lap, dung lenh:
# sys.exit(app.exec_())
