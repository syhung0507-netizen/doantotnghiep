# -*- coding: utf-8 -*-
# Converted from test.ipynb; original notebook preserved.

# %% Cell 1
# Chạy lệnh này nếu bạn dùng Google Colab để cài PyQt5
# Notebook setup: !pip install PyQt5

# %% Cell 2
import os
import sys
from datetime import datetime

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout, QMessageBox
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
        "Khong tim thay thu muc Python Samples cua MVS. "
        "Hay sua MVS_PATHS theo vi tri cai dat tren may."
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
from mvs_capture import save_frame


# =====================================================
# GIAO DIEN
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

        # Khắc phục lỗi __file__ bằng cách dùng os.getcwd()
        self.output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(self.output_dir, exist_ok=True)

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
            background: #183650;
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
            background: #101820;
            color: #DCE6ED;
            border: 2px solid #35536B;
            border-radius: 8px;
            font-size: 20px;
        """)
        layout.addWidget(self.video, stretch=1)

        self.status = QLabel("Trang thai: Chua ket noi")
        self.status.setStyleSheet("""
            background: #E8EEF4;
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
            self.btn_connect, self.btn_start,
            self.btn_capture, self.btn_stop,
            self.btn_disconnect
        ):
            btn.setMinimumHeight(44)
            btn.setStyleSheet("""
                QPushButton {
                    background: #246B9E;
                    color: white;
                    font-size: 13px;
                    font-weight: bold;
                    border: none;
                    border-radius: 5px;
                    padding: 8px;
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

        handle = int(self.video.winId())
        ret = self.camera_operation.Start_grabbing(handle)

        if ret != 0:
            QMessageBox.critical(
                self, "Loi",
                f"Khong the bat dau lay anh: 0x{ret & 0xFFFFFFFF:08X}"
            )
            return

        self.grabbing = True
        self.btn_start.setEnabled(False)
        self.btn_capture.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.status.setText("Camera dang hien thi truc tiep")

    # =================================================
    # CHUP VA LUU ANH
    # =================================================

    def capture_image(self):
        if not self.connected or not self.grabbing:
            QMessageBox.information(
                self, "Thong bao", "Hay ket noi camera va bat dau xem truoc."
            )
            return
        try:
            image_path = save_frame(self.camera_operation, self.output_dir)
            self.status.setText(f"Da luu anh: {image_path}")
        except Exception as exc:
            self.status.setText("Chup anh that bai")
            QMessageBox.critical(self, "Loi chup anh", str(exc))

    # =================================================
    # DUNG VA NGAT CAMERA
    # =================================================

    def stop_camera(self):
        if self.grabbing and self.camera_operation:
            self.camera_operation.Stop_grabbing()

        self.grabbing = False
        self.btn_start.setEnabled(self.connected)
        self.btn_capture.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.status.setText("Da dung xem camera")

    def disconnect_camera(self):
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
        self.status.setText("Da ngat ket noi")

    def closeEvent(self, event):
        try:
            self.disconnect_camera()
            if self.sdk_initialized:
                MvCamera.MV_CC_Finalize()
                self.sdk_initialized = False
        except Exception as exc:
            print("Loi khi dong chuong trinh:", exc)

        event.accept()



def main():
    """Khoi chay doc lap; --smoke-test kiem tra giao dien roi tu dong dong."""
    smoke_test = "--smoke-test" in sys.argv
    if smoke_test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    if smoke_test:
        from PyQt5.QtCore import QTimer
        if not window.sdk_initialized:
            window.close()
            return 1
        QTimer.singleShot(600, window.close)
    result = app.exec_()
    if smoke_test:
        print("SMOKE TEST OK: UI opened, SDK initialized, window closed.")
    return result


if __name__ == "__main__":
    sys.exit(main())
