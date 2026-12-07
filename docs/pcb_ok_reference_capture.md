# Chụp ảnh PCB OK chuẩn mới

## Cơ chế hiện có và vị trí tích hợp

- `src/test_2.py`, `src/test.py`, `src/lol.py` dùng `CameraOperation`
  của SDK HIKROBOT để mở thiết bị và chạy `Start_grabbing()`.
- `src/mvs_capture.py:save_frame(operation, output_dir)` lấy frame từ
  `buf_save_image` dưới `buf_lock`, dùng thông tin kích thước/pixel của frame
  và gọi `MV_CC_SaveImageToFileEx` để lưu BMP. Không chụp màn hình preview.
- `CaptureInspectionWorker.run()` trong `src/test_2.py` gọi `save_frame()`
  rồi chạy kiểm tra PCB. Không dùng worker này để chụp ảnh chuẩn vì nó sẽ
  kích hoạt luồng phân tích hiện tại.

Chức năng bổ sung nằm ở `src/pcb_ok_reference_capture.py`, tái sử dụng nguyên
hàm lưu ảnh hiện có. Nút chụp hiện có trong `src/test_2.py` gọi chức
năng này khi dùng `--capture-ok` qua `ReferenceCaptureWorker`, không gọi worker kiểm tra PCB.
Không tự khởi tạo SDK, mở camera thứ hai hoặc thay đổi cấu hình camera.
Hiện chế độ mặc định đã chuyển sang kiểm tra MobileNet 43 ROI. Dùng
`--capture-ok` để thu thập OK hoặc `--capture-bridge` để thu thập ảnh lỗi.

## Sử dụng nút chụp hiện có

```powershell
python src/test_2.py --capture-ok
```

Kết nối camera, bắt đầu xem, đặt PCB OK rồi bấm **Chup anh**. Worker lưu
ảnh gốc, đọc lại ảnh để lấy độ phân giải và đưa ảnh lên khung hiển thị có sẵn.
Thông báo thành công hiển thị đường dẫn đầy đủ và độ phân giải. Chưa tạo ROI,
crop hoặc phân tích ảnh. Ảnh là ứng viên tham chiếu cần người dùng duyệt.

Các điều khiển chụp/dừng/ngắt kết nối và đổi chế độ bị khóa trong lúc lưu;
đóng cửa sổ sẽ chờ worker hoàn tất trước khi giải phóng camera. Gọi dừng/ngắt
bằng mã cũng được bảo vệ trong lúc lưu. Lỗi sẽ hiển thị thông báo và mở lại
các điều khiển. Không thêm nút hoặc thay đổi bố cục giao diện.

Để sử dụng luồng kiểm tra MobileNet 43 ROI với cùng giao diện:

```powershell
python src/test_2.py --inspect-pcb
```

Các chương trình `src/test.py` và `src/lol.py` giữ nguyên hành vi.

## API đã chuẩn bị

Từ mã đang có quyền truy cập `CameraOperation` đã kết nối và đang lấy frame,
sau khi ứng dụng đã thiết lập đường dẫn import SDK như hiện tại:

```python
from pcb_ok_reference_capture import capture_ok_reference

image_path = capture_ok_reference(camera_operation)
```

Đây là API trong tiến trình đang giữ camera, không phải lệnh chạy độc lập.
Luồng nút chụp kiểm tra camera đã kết nối, đang lấy frame;
chạy lưu ảnh trong worker riêng và chặn dừng/ngắt camera trong khi lưu, giống
cơ chế bảo vệ handle hiện tại. Hàm lưu dùng khóa buffer sẵn có. Không gọi
`capture_image()` hay các hàm kiểm tra PCB để thực hiện việc này.

## Nơi lưu và quy tắc dữ liệu

```text
datasets/pcb_pairs_v2/reference/
└── capture_<timestamp>_<uuid>/
    └── PCB_<timestamp>.bmp
```

Mỗi lần gọi tạo một thư mục riêng bằng `exist_ok=False` trước khi giao cho SDK
lưu ảnh. Cách này giữ nguyên hàm `save_frame()` và bảo vệ ảnh của các lần chụp
trước, kể cả khi tên ảnh trùng timestamp. Đường dẫn tính từ vị trí module,
không phụ thuộc thư mục chạy lệnh. Thư mục dữ liệu chỉ được tạo khi gọi API.

Ảnh được lưu nguyên kích thước và định dạng BMP theo cơ chế SDK hiện có,
không crop, resize hoặc lấy từ ảnh PCB cũ. Chưa chọn ảnh tham chiếu đang dùng:
cần người dùng duyệt chất lượng và xác nhận PCB OK trước bước đó.

Không tạo vùng PCB chuẩn, ROI, crop, nhãn huấn luyện hay mô hình. Không đọc
ảnh chuẩn/ROI cũ và không đổi cấu hình tham chiếu của pipeline hiện tại.
Lỗi chưa có frame hoặc lỗi SDK được trả về cho bên gọi; thư mục lần chụp lỗi
được giữ lại, không dọn hoặc xóa dữ liệu.

## Kiểm chứng

Có thể kiểm tra hàm bằng SDK giả để xác nhận đường dẫn lưu, giữ nguyên buffer
và không ghi đè ảnh trước. Kiểm tra giả không chứng minh camera thực tế đang
kết nối hoặc ảnh đã đủ nét; các điểm này cần một lần chụp thật và duyệt ảnh.

Kiểm tra luồng Qt bằng sự kiện bấm nút thật, worker và event loop:

```powershell
python -m unittest discover -s src -p test_reference_capture_qt.py -v
```

Đã đạt 3 kiểm thử: chụp nền không kích hoạt kiểm tra và không chặn event loop;
lỗi trả lại điều khiển; chế độ cũ vẫn chạy worker kiểm tra. Lần thử camera
thực tế qua `connect_camera()` hiện có, cả trong và ngoài sandbox, trả về
không tìm thấy camera. Chưa có ảnh chụp từ phần cứng được xác nhận.
