# Nhánh xước V2 đang dùng trong GUI

Chạy từ `C:\doantotnghiep`:

```powershell
python src/test_2.py
```

Đợi khởi tạo, bấm **Kết nối camera → Bắt đầu xem → Chụp ảnh**. Khung bên phải hiển thị độc lập 43ROI cầu hàn và ứng viên xước V2 màu magenta. Số lượng mang trạng thái **UNCONFIRMED**, không tự kết luận PCB lỗi/sạch do xước. Danh sách có thanh cuộn chứa bbox/polyline trên tọa độ ảnh camera gốc.

## Đúng phiên bản V2 nào?

Ảnh đối chứng là:

`results/offline_full_inspection_20261111_064226_724744_bd2e9ffe/PCB_20261110_175229_453858/scratch_v2/scratch_only_original.png`

Pipeline gốc nằm trong `src/test_offline_full_inspection.py`, sử dụng:

1. `pcb_scratch_no_structure_experiment.NoStructureMaskDetector` cho căn chỉnh, hiệu chuẩn và sinh ứng viên.
2. `pcb_scratch_clean_profile_experiment.compare_clean_profile` để đối chiếu profile nền PCB sạch.
3. `pcb_scratch_candidate_filter_v2.filter_candidate` để lọc đối tượng bằng bằng chứng cấu trúc.

`pcb_scratch_v2_camera_inspection.py` chỉ điều phối các hàm này và xuất ảnh/CSV. Không viết lại detector, không bổ sung bộ lọc hoặc dùng local deformation/continuity UNKNOWN.

Khi khởi tạo, adapter so SHA-256 của5module thuật toán với code snapshot của lượt đối chứng; so cấu hình detector/V2filter với `configuration.json`, profile với `scratch_no_structure_20261110_224210_640032_79101ebd/config.json`. Nếu khác thì báo lỗi nhánh xước, giữ cầu hàn hoạt động. Không tự sửa hoặc hạ ngưỡng.

Hiệu chuẩn lại đúng danh sách `clean_images_used` của từng reference bank bằng hàm cũ. Cả median và normal-ridge được tính bằng `calibrate` gốc; median phải khớp pixel với template đã lưu. Không thay normal-ridge bằng ảnh median đơn lẻ. Không sử dụng annotation để chọn tham số hoặc quyết định giữ ứng viên.

## Luồng camera và worker

Chụp giữ cơ chế snapshot cũ: sao byte frame hoàn chỉnh lúc nhấn dưới buffer lock, lưu đúng snapshot bằng encoder MVS hiện có. Sau đó cả MobileNet và V2 chỉ nhận cùng đường dẫn đã lưu, không đọc frame live mới. Hai nhánh chạy tuần tự trong worker nền; nút Chụp khóa đến lúc worker kết thúc. Kết nối, live, encoder và module camera không thay đổi.

Reference bank/V2calibration và mô hình cầu hàn khởi tạo một lần. Mỗi ảnh mới vẫn phải qua căn chỉnh SIFT thật với các gates cũ; chọn bank theo inlier/tỷ lệ như baseline. Không lấy H của ảnh mẫu theo tên file để áp cho ảnh camera mới. Số7 chỉ là kết quả của ảnh đối chứng, không bị cố định trong production.

Lỗi xước không làm mất ảnh/số liệu cầu hàn; lỗi cầu hàn không làm mất xước khi V2 chạy thành công. Nếu không căn chỉnh được, nhánh tương ứng không có kết luận. Mỗi lượt xóa thông tin cũ và tính lại kết quả mới.

## File đầu ra mỗi lần nhấn Chụp

```text
results/mobilenet_camera_inspection/<timestamp>_<uuid>/
  PCB_<timestamp>.bmp          # snapshot gốc lưu một lần
  report.json                 # báo cáo cầu hàn giữ schema cũ
  predictions.csv             # 43 ROI cầu hàn
  roi_predictions.png
  crops/
  full_inspection.json        # hai trạng thái độc lập, không kết luận toàn PCB
  scratch_v2/
    report.json               # UNCONFIRMED, tham số, nguồn/code hashes, căn chỉnh
    candidates.csv            # tọa độ trên ảnh camera gốc
    overlay.png               # PCB căn chỉnh + magenta + số ứng viên
    scratch_only_original.png # ảnh camera + magenta, kiểu ảnh V2 cũ
    pcb_aligned.png
    candidate_mask.png
    decisions.json
    raw_candidates.json
```

Thư mục luôn mới, không ghi đè ảnh cũ. Khi nhánh thất bại, báo cáo ghi lỗi và không có kết luận; CSV/overlay có thể chưa được tạo. Các thư mục `scratch/` của tích hợp UNKNOWN trước và các lượt V2 offline cũ được giữ nguyên.

## Kiểm tra

```powershell
python src/test_2.py --smoke-test
python src/test_scratch_camera_qt.py
python src/test_reference_capture_qt.py
python src/test_pcb_mobilenet_inspection.py
python src/verify_scratch_v2_gui_integration.py
```

Script cuối dùng mô hình/thuật toán thật, kiểm tra7ứng viên và tọa độ, đồng thời yêu cầu PNG magenta trên ảnh đối chứng giống byte với bản cũ. Nó kiểm tra rằng các module local/UNKNOWN không được nạp. Phần phát lại qua nút Chụp dùng buffer/encoder có kiểm soát, không phải exposure vật lý. SDK được khởi tạo và liệt kê thiết bị thật; cần kiểm thử kết nối/live/chụp trên HIKROBOT khi thiết bị hiện diện.

Checkpoint cầu hàn vẫn là `results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt`. Không thay MobileNet, preprocessing hoặc43ROI.
