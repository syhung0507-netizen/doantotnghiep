"""Separate camera launcher; reuse the original connection/live/save machinery."""
import sys
import argparse
from PyQt5.QtWidgets import QApplication
from test_2 import MainWindow,ReferenceCaptureWorker,snapshot_frame
from insufficient_solder_new_data import DEFAULT_ROOT,initialise,capture_snapshot


class NewBoardCaptureWindow(MainWindow):
    def __init__(self,root=DEFAULT_ROOT):
        self.new_board_root=initialise(root)
        super().__init__(reference_capture=True)
        self.capture_subject='nguồn thiếu thiếc PCB mới (chưa gán nhãn)'
        self.setWindowTitle('THỬ NGHIỆM RIÊNG — Thu ảnh PCB mới / thiếu thiếc')
        self.btn_capture.setToolTip('Đúng frame lúc bấm; chỉ lưu vào '+str(self.new_board_root/'sources'))
        self.result_text.setText('Chỉ thu ảnh cho nhánh mới; không chạy MobileNet hoặc kiểm tra cầu hàn.')
        for control in [self.chk_bridge_test,self.chk_tracking_xy,self.btn_test_rois,self.btn_load_test_rois]:
            control.hide() # This independent window is capture-only.

    def _capture_reference(self):
        # Connection, SDK acquisition, live display and completion/error handling
        # are inherited unchanged. Only this separate process's save destination differs.
        self._capture_io_busy=True;self._accept_inspection_result=True;self.btn_capture.setEnabled(False)
        try:snapshot=snapshot_frame(self.camera_operation)
        except Exception as e:
            self._on_reference_failed(dict(message=str(e)));self._on_inspection_finished();return
        for control in [self.btn_capture,self.btn_stop,self.btn_disconnect,self.chk_bridge_test,
                        self.chk_tracking_xy,self.btn_test_rois,self.btn_load_test_rois]:control.setEnabled(False)
        self._result_image_for_resize=None;self.result_image.clear();self.result_image.setText('Đang lưu frame đã chụp…')
        worker=ReferenceCaptureWorker(snapshot,self,capture_function=lambda frame:capture_snapshot(frame,self.new_board_root))
        self._inspection_worker=worker
        worker.completed.connect(self._on_reference_completed);worker.failed.connect(self._on_reference_failed)
        worker.finished.connect(self._on_inspection_finished);worker.start()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default=DEFAULT_ROOT);args=parser.parse_args()
    app=QApplication(sys.argv);window=NewBoardCaptureWindow(args.root);window.show();sys.exit(app.exec_())


if __name__=='__main__':main()
