"""Giao diện xem camera trực tiếp và chụp ảnh bằng OpenCV + PyQt5."""

from datetime import datetime
from pathlib import Path
import sys

import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


CAMERA_INDEX = 0
CAPTURE_DIR = Path(__file__).resolve().parent.parent / "captures"


class CameraWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Giao diện camera và chụp ảnh")
        self.resize(1100, 620)
        self.camera = None
        self.last_frame = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_live_view)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        panels = QHBoxLayout()
        self.live_view = self.create_image_panel("Camera trực tiếp")
        self.captured_view = self.create_image_panel("Ảnh sau khi chụp")
        panels.addWidget(self.live_view[0], 1)
        panels.addWidget(self.captured_view[0], 1)
        root.addLayout(panels, 1)

        self.status = QLabel("Trạng thái: Chưa kết nối camera")
        self.status.setStyleSheet("padding: 8px; color: #334155;")
        root.addWidget(self.status)

        buttons = QHBoxLayout()
        self.connect_button = QPushButton("Kết nối camera")
        self.capture_button = QPushButton("Chụp ảnh")
        self.disconnect_button = QPushButton("Ngắt kết nối")
        for button in (self.connect_button, self.capture_button, self.disconnect_button):
            button.setMinimumHeight(42)
            buttons.addWidget(button)
        root.addLayout(buttons)

        self.connect_button.clicked.connect(self.connect_camera)
        self.capture_button.clicked.connect(self.capture_image)
        self.disconnect_button.clicked.connect(self.disconnect_camera)
        self.capture_button.setEnabled(False)
        self.disconnect_button.setEnabled(False)

        self.setStyleSheet("""
            QMainWindow { background: #f1f5f9; }
            QLabel#image { background: #111827; color: #cbd5e1;
                           border: 1px solid #94a3b8; border-radius: 6px; }
            QPushButton { background: #2563eb; color: white; border: 0;
                          border-radius: 5px; padding: 8px 16px; font-size: 14px; }
            QPushButton:disabled { background: #94a3b8; }
        """)

    @staticmethod
    def create_image_panel(title):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        heading = QLabel(title)
        heading.setAlignment(Qt.AlignCenter)
        heading.setStyleSheet("font-size: 17px; font-weight: bold; padding: 6px;")
        image = QLabel("Chưa có hình ảnh")
        image.setObjectName("image")
        image.setAlignment(Qt.AlignCenter)
        image.setMinimumSize(420, 360)
        layout.addWidget(heading)
        layout.addWidget(image, 1)
        return panel, image

    def connect_camera(self):
        # Thử các backend Windows thường dùng; một camera chỉ được mở bởi một app.
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            camera = cv2.VideoCapture(CAMERA_INDEX, backend)
            if camera.isOpened():
                ok, frame = camera.read()
                if ok and frame is not None:
                    self.camera = camera
                    self.last_frame = frame
                    self.timer.start(30)
                    self.connect_button.setEnabled(False)
                    self.capture_button.setEnabled(True)
                    self.disconnect_button.setEnabled(True)
                    self.status.setText("Trạng thái: Đã kết nối camera")
                    self.show_frame(frame, self.live_view[1])
                    return
            camera.release()

        self.status.setText("Trạng thái: Không tìm thấy camera")
        QMessageBox.warning(
            self,
            "Không kết nối được",
            "Không mở được camera. Hãy kiểm tra kết nối, quyền camera trong Windows "
            "và đóng các ứng dụng khác đang sử dụng camera.",
        )

    def update_live_view(self):
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok and frame is not None:
            self.last_frame = frame
            self.show_frame(frame, self.live_view[1])
        else:
            self.status.setText("Trạng thái: Không nhận được hình ảnh từ camera")

    @staticmethod
    def show_frame(frame, label):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label.setPixmap(pixmap)

    def capture_image(self):
        if self.last_frame is None:
            return
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        filename = CAPTURE_DIR / f"capture_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        if cv2.imwrite(str(filename), self.last_frame):
            self.show_frame(self.last_frame, self.captured_view[1])
            self.status.setText(f"Đã chụp và lưu ảnh: {filename}")
        else:
            QMessageBox.warning(self, "Lỗi", "Không lưu được ảnh vừa chụp.")

    def disconnect_camera(self):
        self.timer.stop()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.last_frame = None
        self.live_view[1].clear()
        self.live_view[1].setText("Camera đã ngắt kết nối")
        self.connect_button.setEnabled(True)
        self.capture_button.setEnabled(False)
        self.disconnect_button.setEnabled(False)
        self.status.setText("Trạng thái: Đã ngắt kết nối camera")

    def closeEvent(self, event):
        self.disconnect_camera()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = CameraWindow()
    window.show()
    sys.exit(app.exec_())
