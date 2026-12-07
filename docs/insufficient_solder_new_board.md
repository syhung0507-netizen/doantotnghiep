# Nhánh thử nghiệm thiếu thiếc — PCB mới

Đây là bộ công cụ độc lập. Không dùng reference cầu hàn, không nhập lại bộ 34/43 ROI cũ và không sửa `src/test_2.py`. Chưa có thuật toán phân loại tự động hoặc huấn luyện mô hình.

## Mở công cụ

Tại `C:\doantotnghiep`:

```powershell
python src/insufficient_solder_new_workbench.py
```

Workspace riêng: `datasets/pcb_insufficient_solder_new_board_v1/`.

## 1. Chụp ảnh PCB mới

1. Ngắt kết nối camera ở chương trình khác nếu đang dùng camera đó.
2. Trong workbench bấm **1. Chụp ảnh camera**. Cửa sổ riêng có tiêu đề **THỬ NGHIỆM RIÊNG — Thu ảnh PCB mới / thiếu thiếc** sẽ mở.
3. Dùng các nút kết nối và bắt đầu live như chương trình hiện tại, đặt PCB mới rồi bấm **Chụp ảnh**.
4. Cửa sổ thông báo ảnh đã lưu và độ phân giải. Mỗi lần chụp có thư mục mới trong `sources/capture_<timestamp_uuid>/`; ảnh BMP gốc và `capture.json` được giữ lại.
5. Chụp thêm các trường hợp đủ thiếc/thiếu thiếc khi cần. Đóng cửa sổ camera hoặc bấm **Làm mới** trên workbench để cập nhật.

Chương trình riêng kế thừa nguyên kết nối, live và điều khiển camera của `MainWindow`; lấy `snapshot_frame()` trong sự kiện bấm và dùng `ReferenceCaptureWorker` + `save_frame()` hiện có để lưu đúng buffer đó. Không lấy frame live kế tiếp và không chủ động chụp thêm exposure. Đích lưu chỉ được đổi trong launcher riêng; không sửa file GUI gốc hoặc monkey-patch module dùng chung.

Có thể mở riêng cửa sổ chụp:

```powershell
python src/capture_insufficient_solder_new.py
```

Không có bước nhập mã PCB. `capture_id` chỉ là mã lần chụp và tên BMP, không phải danh tính PCB vật lý.

## 2. Tạo reference riêng

1. Nên chọn một ảnh PCB mới có các mối hàn rõ, đủ thiếc và ít phản sáng làm chuẩn hình học.
2. Bấm **2. Chọn reference mới**, chọn đúng BMP vừa chụp trong `sources/` của workspace mới.
3. Xác nhận tạo reference. File được sao chép nguyên byte sang `reference/reference_<timestamp_uuid>/reference.bmp`, giữ đầy đủ kích thước ảnh gốc. `reference.json` ghi đường dẫn, độ phân giải và checksum.

Chọn reference **không tự gán nhãn OK**. Công cụ từ chối ảnh ngoài nguồn camera của workspace mới để tránh dùng nhầm reference cầu hàn hoặc ảnh trung gian cũ. Chưa có ảnh PCB mới thì reference giữ trạng thái CHƯA CHỌN; không lấy ảnh cũ thay thế.

## 3. Khoanh ROI từng chân hàn

1. Bấm **3. Khoanh ROI chân hàn**.
2. Lăn chuột để zoom, giữ chuột phải hoặc giữa để pan.
3. Giữ chuột trái và kéo một hình chữ nhật quanh **một chân/mối hàn**, gồm vùng thiếc và phần bề mặt sát quanh để đánh giá đủ/thiếu thiếc. Không dùng ROI bao hai chân theo nhánh cầu hàn.
4. Vẽ lần lượt tất cả vị trí muốn kiểm tra. Danh sách bên phải hiện `ROI_001`, `ROI_002`… và tọa độ/kích thước. Không bắt buộc số ROI là 34 hay 43.
5. Có thể chọn ROI trong danh sách để xóa, hoặc bấm **Hoàn tác**. Bấm **Lưu phiên bản ROI mới** khi hoàn tất.

Tọa độ dùng ảnh gốc, không dùng tọa độ cửa sổ hoặc ảnh resize. Quy ước crop: `image[y:y+height, x:x+width]`. Mỗi lần lưu tạo thư mục `roi_configs/roi_config_<timestamp_uuid>/` mới, gồm `rois.json` và ảnh phủ khung. Không ghi đè cấu hình trước.

## 4. Tạo crop từ ảnh camera

1. Bấm **4. Thêm ảnh / tạo crop**, chọn một BMP trong nguồn riêng.
2. Nếu đúng file/pixel reference, công cụ dùng phép đồng nhất và hiện các ROI để duyệt.
3. Với ảnh khác, nhấp **4 cặp điểm cố định** tương ứng trên reference và ảnh mới, theo thứ tự trái → phải; tránh mối hàn, tem và phản sáng. Bấm **Tính H / xem ROI**.
4. Zoom xem từng khung trên ảnh mới. Bốn điểm fit gần 0 px không chứng minh đúng mọi mối hàn. Nếu ROI sai, hủy và chọn lại; không tạo crop cho tới khi bạn duyệt.
5. Bấm **Đã kiểm tra đúng vị trí — tạo crop** và xác nhận. Worker tạo batch mới với đủ số ROI; nếu có ROI ngoài ảnh hoặc thiếu pixel, không công bố batch READY.

Mỗi batch lưu crop PNG nguyên kích thước ROI, ảnh overlay, contact sheet và manifest với ma trận H, điểm chọn và checksum. Crop ảnh trùng reference được cắt trực tiếp giữ pixel; ảnh có H chỉ nội suy phối cảnh một lần, không resize 224×224. Chưa thực hiện preprocessing cho mô hình.

Tất cả nhãn ban đầu để trống. Cùng ảnh/cấu hình/H đã có batch thì công cụ báo để dùng lại, không tạo bản crop trùng. Khi sửa ROI hoặc reference, batch/nhãn cũ vẫn giữ nguyên và có đường dẫn cấu hình phiên bản tương ứng.

## 5. Gán nhãn và tiếp tục phiên

Workbench hiển thị crop, tên ảnh nguồn, ROI và nhãn hiện tại. Dùng:

- **1 / OK**: đủ thiếc.
- **2 / INSUFFICIENT_SOLDER**: thiếu thiếc.
- **3 / UNCERTAIN**: chưa xác định được.
- **Ảnh trước / Ảnh tiếp**: xem lại và sửa.

Mỗi lần đổi nhãn tự lưu CSV vào `labels/labels.csv`, bản trước được giữ trong `labels/backups/`. Đóng rồi mở lại sẽ đọc nhãn đã lưu và tới mẫu chưa gán đầu tiên. Bộ đếm hiện tổng crop, số từng nhãn và chưa gán. Không dùng AI gán nhãn và không suy nhãn từ tên ảnh/reference.

Không có nhãn BRIDGE trong nhánh này. Nên dùng UNCERTAIN cho crop bị che hoặc không quan sát đủ phần thiếc; đây là quyết định thủ công, không tự động loại.

## Cấu trúc dữ liệu

```text
datasets/pcb_insufficient_solder_new_board_v1/
  project.json
  workspace_state.json                 # reference/config đang dùng, chỉ nhánh mới
  sources/capture_.../                 # BMP camera + capture.json
  reference/reference_.../             # bản sao BMP riêng + reference.json
  roi_configs/roi_config_.../          # rois.json + reference_roi_overlay.jpg
  batches/batch_.../
    crops/ROI_001.png ...
    manifest.json
    source_roi_overlay.jpg
    contact_sheet.jpg
  labels/labels.csv
  labels/backups/
  reports/report_.../
```

CSV ghi capture_id, đường dẫn/checksum nguồn, reference, cấu hình ROI, ROI ID, đường dẫn/checksum crop, nhãn và thời gian gán. Không yêu cầu mã PCB. Bấm **Xuất báo cáo** để có tổng số ảnh/crop và thống kê nhãn hiện tại.

## Kiểm tra và giới hạn hiện tại

```powershell
python -m unittest discover -s src -p test_insufficient_solder_new_branch.py -v
```

Kiểm thử dùng ảnh giả chỉ trong thư mục tạm: reference sao chép đúng pixel, tọa độ khi zoom/pan, crop đồng nhất/phép dịch đã biết, chặn ảnh/ROI ngoài workspace, duyệt trước crop, lưu/đọc nhãn và giữ nhãn khi bổ sung ảnh. Cửa sổ camera được kiểm tra khởi tạo và kế thừa kết nối/live, chưa thay cho kiểm thử chụp bằng phần cứng thực tế.

Chưa huấn luyện, chưa phát triển thuật toán tự phát hiện thiếu thiếc và chưa tích hợp chương trình kiểm tra chính. Việc duyệt overlay là trách nhiệm người thu thập dữ liệu; bước căn chỉnh thủ công chưa có bằng chứng tự động bảo đảm đúng từng pad.
