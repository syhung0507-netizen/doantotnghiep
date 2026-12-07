# Căn chỉnh bằng vùng chữ L298

Từ `C:\doantotnghiep` chạy:

```powershell
python src/pcb_l298_alignment_experiment/run_experiment.py
```

Mặc định sử dụng đúng 29 BMP trong audit của lần thử nghiệm bốn lỗ vít.
`--limit 2` chỉ dành cho kiểm tra triển khai trên tập nhỏ, không phải báo cáo đầy đủ.
Mỗi lần chạy tạo thư mục mới dưới `results/pcb_l298_alignment_experiment/`.

Vùng L298 được kiểm tra trực quan trên ảnh chuẩn mới, lưu trong config và ảnh minh họa.
Không sửa reference hoặc các tọa độ 25 ROI cầu hàn và 34 ROI thiếu thiếc cũ.

Bốn phương án: Template Matching đa góc/tỷ lệ; ORB và DLT không RANSAC;
ECC homography khởi tạo từ giả thuyết template; bốn tâm lỗ đã xác nhận kết hợp
kiểm chứng chữ. ORB giữ riêng điểm kiểm chứng; ECC chạy nhiều khởi tạo nhỏ để
kiểm tra tính ổn định khi ngoại suy. Không coi hộp chữ là bốn điểm tương ứng thật.

Tất cả đều kiểm chứng hình học và gradient phân bố trên PCB, loại vùng chữ ra
khỏi bằng chứng độc lập. Tìm được chữ chưa có nghĩa căn chỉnh toàn PCB PASS.
Sai lệch với phép H khác chưa phải sai số so với tâm pad thật.

Không nạp classifier, không chạy camera, không mở GUI. Các lời gọi SIFT và
`findHomography` bị chặn runtime; DLT được tính bằng SVD và không có bước chọn
mẫu ngẫu nhiên hoặc lọc outlier theo mô hình. Kết quả SIFT cũ chỉ được đọc để so sánh.
