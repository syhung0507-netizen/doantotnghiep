# Gán nhãn thủ công 8 ảnh camera cho nhánh xước

Mở từ thư mục project:

```powershell
cd C:\doantotnghiep
python src/label_pcb_scratch.py
```

Hoặc chạy `open_labeler.cmd` trong:

`datasets/pcb_scratch_v1/annotations/manual_labels/review_8_20261110_164812_7e19b06f/`

## Chọn và sửa nhãn

- Công cụ hiển thị ảnh BMP gốc, tên file, mã lần chụp, đường dẫn và nhóm PCB.
- `1`: SCRATCH; `2`: NO_SCRATCH. Ban đầu cả 8 ảnh chưa có nhãn.
- Mũi tên trái/phải hoặc nút Ảnh trước/Ảnh tiếp theo để chuyển ảnh.
- Cuộn chuột để phóng to, kéo để di chuyển; `F` để vừa khung. Chỉ thay đổi cách hiển thị, không sửa ảnh.
- Mỗi lựa chọn tự lưu vào CSV riêng. Có thể quay lại ảnh bất kỳ và chọn nhãn khác.
- Đóng rồi mở cùng lệnh để tiếp tục ở ảnh đầu tiên chưa gán nhãn; nếu đã đủ 8, mở lại ảnh đầu để xem lại.

CSV nhãn nháp:

`datasets/pcb_scratch_v1/annotations/manual_labels/review_8_20261110_164812_7e19b06f/labels.csv`

CSV rà soát nguồn ban đầu không bị sửa. Các phiên sửa nhãn có bản sao lưu trong `backups/`.

## Xác nhận tạo dataset mới

Khi đủ 8 nhãn, nút **Xác nhận hoàn tất và tạo dataset mới** được bật. Hộp xác nhận liệt kê tên và nhãn của cả 8 ảnh cùng số lượng dự kiến. Chọn Không để quay lại sửa; chọn Có để xuất phiên bản mới.

Worker kiểm tra nguồn camera, metadata snapshot, SHA-256 file và pixel, tính nguyên vẹn 66 ảnh cũ và ảnh trùng. Nếu phát hiện trùng hoặc đầu vào thay đổi, công cụ dừng và báo lỗi, không tự sửa nhãn hoặc loại ảnh. Mọi kiểm tra nguồn/trùng phải đạt trước khi tạo thư mục dataset.

Trong lúc xuất, nút gán nhãn và chuyển ảnh được khóa; cửa sổ vẫn nhận cập nhật tiến độ. Không đóng cửa sổ cho tới khi sao chép xong. Ảnh được sao chép nguyên byte, không resize hoặc căn chỉnh.

Dataset mới nằm tại:

`datasets/pcb_scratch_v1/camera_scratch_labeled_<timestamp>_<uuid>/`

Gồm `images/SCRATCH/`, `images/NO_SCRATCH/`, `labels.csv`, `manual_labels_8_snapshot.csv`, `summary.json`, `source_integrity.json`, `REPORT.md`.

Tổng dự kiến 74 ảnh. Nếu 8 ảnh mới có `k` ảnh SCRATCH thì dataset có `k` SCRATCH và `74-k` NO_SCRATCH. Kết quả thực tế và đường dẫn được hiển thị sau khi xuất thành công. Nếu xuất dở do lỗi hệ thống, thư mục có `EXPORT_FAILED.json` và không được coi là dataset hoàn tất.

GROUP_A gồm 6 ảnh; GROUP_B và GROUP_C mỗi nhóm 1 ảnh, theo xác nhận người dùng. Chúng được giữ trong CSV dataset mới. 66 ảnh cũ có nhóm vật lý chưa xác minh, và quan hệ giữa các nhóm mới với ảnh cũ vẫn chưa xác minh. Trước khi chia tập cần xử lý thông tin nhóm đó; cùng một PCB và mọi biến thể ánh sáng phải cùng tập.

Nếu sửa nhãn nháp sau khi đã xuất, lần xác nhận tiếp theo tạo phiên bản khác; dataset đã xuất giữ nguyên.

Không có model inference, gán nhãn tự động, huấn luyện hoặc tích hợp chương trình camera. Dataset 66 ảnh, ảnh nguồn và dữ liệu MobileNet được giữ nguyên.
