# Kiểm tra cầu hàn và ứng viên xước trong GUI

Tại `C:\doantotnghiep`:

```powershell
python src/test_2.py
```

Đợi khởi tạo, bấm **Kết nối camera → Bắt đầu xem → Chụp ảnh**. Chế độ mặc định kiểm tra cả cầu hàn và xước. Các chế độ thu thập ảnh `--capture-ok` và `--capture-bridge` vẫn chỉ lưu ảnh như trước.

## Luồng chụp

Handler Chụp vẫn gọi `snapshot_frame(camera_operation)` đúng một lần dưới khóa buffer. Snapshot sở hữu bản sao byte của frame hoàn chỉnh có sẵn lúc nhấn; không lấy frame live khác hoặc tạo thêm exposure trong lúc xử lý. Worker lưu snapshot bằng encoder MVS hiện có rồi chuyển **cùng đường dẫn ảnh** cho hai nhánh.

MobileNet và bộ 43 ROI không thay đổi. Mô hình round3 được nạp một lần trong worker khởi tạo; checkpoint vẫn là `results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt`. Bộ tham chiếu xước cũng khởi tạo một lần, nhưng mask/hình học phụ thuộc ảnh kiểm tra được dựng lại từng ảnh, không dùng bằng chứng ảnh trước.

Worker chạy hai nhánh tuần tự trong cùng tác vụ nền để tránh hai lần phân tích nặng tranh tài nguyên. Nút Chụp khóa từ lúc lấy snapshot đến tín hiệu kết thúc worker; mở lại nếu camera vẫn đang live. Camera live và luồng kết nối/encoder không được viết lại. Trong lúc tính toán, Qt vẫn xử lý sự kiện.

## Nhánh xước

`pcb_scratch_camera_inspection.py` là adapter, gọi trực tiếp `build_local_reference`, `detect_trace_interruptions` và `ContinuityConfig()` từ `pcb_scratch_local_unknown_deformation.py`, cùng các hàm chiếu pad/đo tọa độ của script thử nghiệm. Không tự đổi tham số.

Ảnh camera mới không có homography lưu sẵn. Adapter chạy lại SIFT hiện có bằng các reference bank đã duyệt, giữ nguyên ngưỡng và chọn bank có số inlier cao nhất rồi tỷ lệ cao nhất như phương pháp cũ. Không dùng tên file để đoán H và không dùng annotation để chọn bank. Nếu mọi bank thất bại, nhánh xước báo lỗi riêng, không kết luận sạch.

## Hiển thị

- Live camera bên trái giữ nguyên.
- Kết quả cầu hàn và xước nằm cạnh nhau bên phải. Cầu hàn xanh/đỏ và thống kê 43 ROI vẫn từ cùng bộ dự đoán hiện tại.
- Xước: đường mạch ước lượng xanh nhạt; ứng viên **magenta**; UNKNOWN **cam**. Không kết luận trong UNKNOWN và không tự kết luận PCB lỗi từ ứng viên.
- Khung chữ có thanh cuộn hiển thị số ứng viên, bbox và polyline từng ứng viên, tính bằng pixel ảnh camera gốc. Không dùng tọa độ ảnh đã thu nhỏ trên màn hình.
- Mỗi lượt mới xóa ảnh/thống kê xước cũ. Lượt có0ứng viên thay danh sách cũ bằng0, không giữ tọa độ trước.

Lỗi khởi tạo, căn chỉnh hoặc xử lý xước không làm mất kết quả cầu hàn. Nếu cầu hàn thất bại, không hiển thị thống kê OK/BRIDGE như kết quả hợp lệ; nhánh xước vẫn được chạy và hiển thị độc lập khi thành công.

## File mỗi lượt

```text
results/mobilenet_camera_inspection/<timestamp>_<uuid>/
  PCB_<timestamp>.bmp          # ảnh snapshot gốc, duy nhất
  report.json                 # báo cáo cầu hàn cũ, giữ schema
  predictions.csv             # 43 nhãn/xác suất cầu hàn
  roi_predictions.png
  crops/
  full_inspection.json        # hai trạng thái riêng, không kết luận toàn PCB
  scratch/
    report.json               # cấu hình, căn chỉnh, nguồn ảnh, ứng viên/lỗi
    candidates.csv            # tọa độ camera gốc và số đo
    overlay.png               # PCB đã căn chỉnh + mạch/UNKNOWN/ứng viên
    overlay_original.png      # ứng viên/UNKNOWN trên tọa độ camera gốc
    pcb_aligned.png
    unknown_mask.png
    track_mask.png
    candidate_mask.png
    decisions.json
    unknown_metadata.json
```

Tất cả file tạo riêng, không ghi đè dữ liệu cũ. Ảnh gốc chỉ lưu một lần ở thư mục lượt chụp; báo cáo xước liên kết tới nó bằng đường dẫn và SHA-256. Với nhánh lỗi, CSV/overlay có thể không được tạo; `report.json` ghi lỗi và không có kết luận.

## Kiểm tra

```powershell
python src/test_2.py --smoke-test
python src/test_scratch_camera_qt.py
python src/test_reference_capture_qt.py
python src/test_pcb_mobilenet_inspection.py
python src/verify_scratch_gui_integration.py
```

Script cuối kiểm tra mô hình và thuật toán thật bằng ảnh camera đã lưu qua GUI/worker, đồng thời liệt kê thiết bị bằng SDK. Phần phát lại dùng bộ đệm/encoder có kiểm soát, **không phải chụp camera vật lý**. Test không tự mở thiết bị. Cần kiểm chứng thao tác kết nối/live/chụp trên phần cứng khi camera được bật và kết nối.
