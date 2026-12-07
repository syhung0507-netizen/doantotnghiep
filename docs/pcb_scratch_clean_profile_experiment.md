# Thử nghiệm đối chiếu profile ứng viên với nền PCB sạch

Chạy độc lập tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_clean_profile.py
```

Chương trình tạo một thư mục `results/scratch_clean_profile_<timestamp>_<uuid>` mới. Không sửa thuật toán cũ, ảnh, annotation, dataset, GUI hoặc nhánh cầu hàn.

## Phép so sánh được kiểm soát

Baseline là `results/scratch_opencv_20261110_190947_230142_cf731f00`. Chỉ đánh giá 66 ảnh có trạng thái `INSPECTED`: 58 NO_SCRATCH và 8 SCRATCH, với 71 polyline GT. Mười một ảnh lỗi căn chỉnh bị loại khỏi phạm vi; không dùng kết quả dự phòng.

Kiểm tra checksum baseline/dataset và trùng mã nguồn/cấu hình trước khi chạy. Nạp nguyên các ứng viên đã được baseline chấp nhận, giữ nguyên tọa độ, chiều dài, độ rộng, mask, các ngưỡng và bước loại trùng. Chạy lại cùng phép căn chỉnh với mốc đã được baseline chọn để lấy ảnh/transform đúng hệ tọa độ. Dựng lại mask bằng chính cách vẽ baseline và yêu cầu độ phủ GT baseline tái lập chính xác trước khi chấp nhận phép so sánh.

Không tạo ứng viên mới, không chạy lại bước proposal, không mở rộng mask và không đưa lại các ứng viên đã bị bước loại trùng loại. Phép thử chỉ bổ sung một điều kiện sau cùng có khả năng loại ứng viên. Mọi nhãn/annotation chỉ được dùng sau quyết định profile để đánh giá.

## Điều kiện profile mới

Lấy mẫu tâm ứng viên cách 1 px chuẩn hóa. Với mỗi điểm, tính pháp tuyến cục bộ để xử lý cả cung cong. Lấy bảy giá trị theo tiết diện: `[-far-2, -far, -1, 0, 1, far, far+2]`, với `far=max(4, 1.5*width+2)` như profile baseline.

So sánh ảnh hiện tại đã căn chỉnh với **median nền sạch đã lưu của đúng mốc**. Dùng đúng năm dịch chuyển pháp tuyến `−8, −4, 0, +4, +8` px chuẩn hóa như nhánh LSD cũ. Mỗi dịch chuyển áp dụng thống nhất trên toàn ứng viên; không chọn dịch chuyển riêng để ép khớp từng điểm.

Một điểm được coi là nền giải thích được khi:

- Cả ảnh hiện tại và nền đều có ridge hai phía đủ tương phản theo `max(3 mức xám, 4 sigma nhiễu)` của baseline.
- Cùng cực tính: sáng với sáng hoặc tối với tối.
- Tương quan hình dạng tiết diện ≥0,90 sau trừ trung bình và chuẩn hóa biên độ. Nhờ vậy khác gain/offset tổng thể không tự gây bất đồng.

Loại ứng viên nếu tại một dịch chuyển, ít nhất 50% điểm đạt toàn bộ điều kiện. Ngưỡng 50%, phạm vi dịch và các ngưỡng tương phản kế thừa baseline; **0,90 là ngưỡng hình dạng mới**, cố định trước lượt đánh giá nhằm chỉ chấp nhận bằng chứng gần trùng hình dạng. Đây là lựa chọn thiết kế bảo thủ, chưa phải ngưỡng sản xuất đã được xác minh; không dò để tối ưu 71 nét GT.

Nhánh LSD cũ chỉ có kiểm tra mức hiện diện ridge của nền. Bộ kiểm tra mới đối chiếu hình dạng và cực tính cả nguồn/nền cho tất cả 29 ứng viên đã được giữ, bao gồm component và LSD; không thay điều kiện LSD đã có.

## Output và giới hạn

- `comparisons/`: 66 ảnh GT xanh / baseline đỏ / sau lọc đỏ.
- `profiles/`: số điểm khớp, độ tương phản, tương quan, dịch chuyển và quyết định từng ứng viên.
- `profile_plots/`: 29 hình profile; đường vẽ là median giá trị xám để minh họa, quyết định dùng từng điểm đã chuẩn hóa chứ không dùng median của biểu đồ.
- `predictions/`, `candidate_decisions.csv`: ứng viên trước/sau và ứng viên bị loại.
- `polyline_coverage.csv`: độ phủ từng nét và phần mất đi, cùng dung sai 12 px ảnh gốc, tiêu chí phủ ≥50% như baseline.
- `summary.json`, `config.json`, `integrity_check.json`, `code_snapshot/`: kết quả và khả năng truy vết.

Mask cấu trúc và tiền xử lý nền vẫn có thể làm mất nhiều xước thật. Post-filter chỉ loại bớt, không thể khôi phục vết đã bị baseline bỏ sót. Median nền có thể không chứa đúng profile của viền lỗ/halo dưới ánh sáng hiện tại. Gặp cấu trúc không khớp profile, chương trình giữ ứng viên thay vì tự nới phạm vi hoặc hạ ngưỡng. Không xem việc ứng viên còn lại là chứng minh chắc chắn có xước.

Các đối chứng trong `src/test_pcb_scratch_clean_profile.py` kiểm tra ridge giống nhau có thay gain/offset, ridge mới trên nền phẳng, nền dạng bước và cực tính trái ngược. Cần xem báo cáo của lượt đánh giá thực tế trước khi cân nhắc áp dụng; chưa có tích hợp GUI.
