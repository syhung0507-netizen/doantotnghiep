# PCB Solder Inspection

## Gán nhãn thủ công 129 crop ứng viên BRIDGE

```powershell
python src/label_bridge_candidates.py
```

Công cụ độc lập có ba nhãn OK/BRIDGE/UNCERTAIN, zoom, ảnh trước/tiếp theo
và tự lưu CSV để mở lại tiếp tục. Không sửa ảnh hoặc chương trình camera.
Xem [hướng dẫn và vị trí CSV](docs/manual_bridge_labeler.md).

## Cấu trúc thư mục

```text
doantotnghiep/
├── src/           # Mã Python và các chương trình camera
├── notebooks/     # Notebook gốc (.ipynb), giữ nguyên nội dung
├── images/        # Ảnh camera MVS và các ảnh BMP có sẵn
├── captures/      # Ảnh chụp từ webcam
├── logs/          # Nhật ký chạy chương trình
└── README.md
```

## Chạy chương trình

Mở terminal tại thư mục gốc dự án:

```powershell
python src/test_2.py
```

Nút **Chup anh** mặc định sao chép frame hiện có lúc bấm, lưu và tự động
kiểm tra 43 ROI bằng MobileNetV3-Small lần 2. Mô hình được nạp một lần bằng
worker khi khởi động. Live camera và bố cục giữ nguyên; không thêm nút.
Kết quả nằm riêng trong `results/mobilenet_camera_inspection/<timestamp_uuid>/`.
Xem [hướng dẫn tích hợp và kiểm thử](docs/mobilenet_camera_integration.md).

Để chụp ảnh OK vào `reference/`, chạy `python src/test_2.py --capture-ok`.
Đóng cửa sổ cũ và chạy lại sau khi cập nhật mã. Chờ thông báo MobileNet sẵn
sàng trước khi chụp. Hai chế độ thu thập ảnh chỉ lưu nguồn, không kiểm tra.

Lệnh sau là tên gọi tương đương cho chế độ MobileNet mặc định:

```powershell
python src/test_2.py --inspect-pcb
```

Chi tiết: [Chụp ảnh PCB OK chuẩn mới](docs/pcb_ok_reference_capture.md).

Chụp ảnh nguồn PCB lỗi vào thư mục riêng bằng nút **Chup anh** hiện có:

```powershell
python src/test_2.py --capture-bridge
```

Ảnh gốc được lưu trong `datasets/pcb_pairs_v2/sources/BRIDGE/`, mỗi lần chụp
một thư mục riêng. Chế độ này không chạy kiểm tra hoặc gán nhãn từng crop.
Nếu ứng dụng đang mở, đóng rồi chạy lại bằng lệnh trên để chuyển chế độ.

Các giao diện khác:

```powershell
python src/test.py
python src/lol.py
python src/camera_webcam.py
```

`src/Untitled-2.py` là mã thử nghiệm cũ được giữ lại.
`src/mvs_capture.py` là thư viện dùng chung để lưu ảnh MVS.

Các chương trình MVS cần SDK Hikrobot MVS và PyQt5; phần xử lý ảnh cần
OpenCV và NumPy. Webcam dùng OpenCV và PyQt5.
Ảnh mới được lưu vào `images/` hoặc `captures/` tại gốc dự án,
kể cả khi chạy chương trình từ thư mục khác.

Kiểm tra giao diện MVS tự động mà không mở camera:

```powershell
python src/lol.py --smoke-test
python src/test.py --smoke-test
python src/test_2.py --smoke-test
```
