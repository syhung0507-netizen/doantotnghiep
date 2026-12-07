# Thử nghiệm dự phòng khi SIFT không xác nhận được PCB

Chạy tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_fallback.py
```

Đây là chương trình độc lập, không dùng camera, GUI hoặc mô hình AI. Mỗi lần chạy tạo thư mục `results/scratch_fallback_<timestamp>_<uuid>` mới.

## Thiết kế so sánh

- Giữ nguyên `pcb_scratch_opencv.py`, các ngưỡng và bốn mốc sạch của lượt `scratch_opencv_20261110_190947_230142_cf731f00`.
- Kiểm tra dataset và annotation, checksum ảnh, mã nguồn và kết quả baseline trước khi thực hiện. Chạy lại **cổng căn chỉnh SIFT trên cả 77 ảnh**. Nếu trạng thái đạt/không đạt khác baseline, dừng thay vì tự sửa ngưỡng.
- Với 66 ảnh đã qua SIFT, sử dụng nguyên dự đoán/ảnh kết quả baseline sau xác minh checksum. Không chạy lại hoặc thay đổi detector chính; việc này bảo đảm phép so sánh chỉ đo phần bổ sung của dự phòng.
- Chỉ gọi `detect_fallback` trên ảnh SIFT thất bại. Không dùng nhãn hoặc annotation để tạo ứng viên. Nhãn và 96 polyline chỉ dùng để đánh giá sau phát hiện.

## Vùng PCB và tọa độ

Hàm tìm bốn lỗ hiện có xác nhận vùng foreground PCB, vị trí lỗ theo góc và hình học tứ giác, tránh lỗ jig. Tứ giác được mở rộng 10% quanh tâm, có biên an toàn, loại đĩa quanh lỗ vít. Không tìm được vùng tin cậy thì giữ `UNINSPECTABLE`. Không có phương án chọn lỗ trên toàn ảnh hoặc mặc định ảnh sạch.

Ảnh chỉ được crop trong bộ nhớ; **không resize/warp ảnh để phát hiện**. Khoảng cách lỗ trung bình cho scale tham chiếu 1296 pixel chuẩn hóa. Homography trả cho hàm đánh giá là ma trận đơn vị vì mask đã nằm trên frame gốc. `polyline_original` chứa tọa độ ảnh gốc; `points` trong log ứng viên là tọa độ crop, có offset tại `region.crop_xyxy`.

## Phát hiện và lọc

1. Giảm ảnh hưởng nền sáng bằng chia Gaussian và CLAHE, tìm đoạn bằng LSD trên pixel gốc.
2. Giữ seed ít nhất 20 pixel chuẩn hóa, rộng tối đa 10 pixel chuẩn hóa và dài/rộng ít nhất 12.
3. Kiểm tra tiết diện đường trên ảnh gốc: tâm phải sáng hơn/tối hơn **cả hai bên**, đạt trên ít nhất 60% điểm; ngưỡng tương phản là max(3 mức xám, 4 sigma nhiễu). Đốm thưa hoặc mép mạch dạng một bước sáng–tối dễ bị loại.
4. Ít nhất 95% điểm phải nằm trong vùng PCB an toàn, ngoài vùng bão hòa. Đây là kiểm tra vị trí chứ không phải chứng minh vật thể là xước.
5. Nối seed gần thẳng hàng: góc ≤7°, lệch ngang ≤2 pixel chuẩn hóa, khoảng đứt ≤9 pixel chuẩn hóa. Đường sau nối cần dài ≥60 pixel chuẩn hóa, đủ hỗ trợ thật ≥40%, và vượt kiểm tra tiết diện lần nữa.
6. Loại cụm có ít nhất bốn đường gần song song (≤3°), chồng lấp dọc ít nhất 60%, độ rộng tương tự và khoảng cách lặp đều (tỷ lệ khoảng cách lớn/nhỏ ≤1,5) trong vùng 100 pixel chuẩn hóa. Đây là giả thuyết hình học để hạn chế đường mạch; cũng có thể loại nhầm nhiều vết thật song song.
7. Loại bằng chứng trùng nhau. Xuất ứng viên, lý do loại và ảnh minh họa; không tự ghi nhãn SCRATCH/NO_SCRATCH.

Các tiêu chí chiều dài, rộng, tỷ lệ, hỗ trợ, khoảng đứt và tiết diện kế thừa thiết kế baseline. Các điều kiện song song được cố định trước lượt đánh giá, không điều chỉnh để tối đa số nét GT tìm thấy. Thiết kế không có nền sạch đối chiếu nên vẫn có thể nhầm đường mạch mảnh, sợi bẩn hoặc phản sáng kéo dài. Không tuyên bố đã phân biệt được mọi bụi thật nếu chưa có nhãn vị trí bụi.

## Trạng thái và đánh giá

- `INSPECTED`: qua SIFT, giữ nguyên kết quả baseline.
- `FALLBACK_REVIEW_ONLY`: tìm được vùng và chạy dự phòng; `conclusion=INCONCLUSIVE` kể cả không có ứng viên. **Không dùng để kết luận PCB sạch.**
- `UNINSPECTABLE`: không xác định được vùng tin cậy; không có kết luận.

Đánh giá dùng cùng dung sai 12 pixel gốc và tiêu chí phủ ≥50% mỗi polyline; tách số mảnh dự đoán gần GT khỏi số nét được phủ đủ. Báo nhầm được đếm theo cả số ảnh NO_SCRATCH có ứng viên và số ứng viên. Đây là phép so sánh trên tập phát triển đã được xem, chưa phải kiểm thử mù độc lập theo PCB vật lý.

Output gồm `summary.json`, `per_image_comparison.csv`, `comparisons/` (xanh GT, đỏ ứng viên, cam bị loại), `predictions/`, `rejections/`, `code_snapshot/`, `config.json` và `integrity_check.json`. Màu cam không chứng minh đó là bụi thật. Các ảnh qua SIFT được sao chép từ baseline; các ảnh dự phòng được vẽ trên crop gốc, giữ đúng tỷ lệ hiển thị.

Các kiểm thử chức năng trong `src/test_pcb_scratch_fallback.py` xác nhận nối đứt ngắn, loại mẫu đường song song và dừng khi không có vùng PCB. Kết quả trên ảnh thật phải được xem trong báo cáo của từng lượt chạy trước khi quyết định sử dụng.
