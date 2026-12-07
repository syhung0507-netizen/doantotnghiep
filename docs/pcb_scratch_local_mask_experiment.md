# Thử nghiệm mở mask cấu trúc cục bộ

Chạy độc lập tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_local_mask.py
```

Mỗi lượt tạo thư mục `results/scratch_local_mask_<timestamp>_<uuid>` mới. Không thay thuật toán gốc, ảnh, annotation, dữ liệu MobileNet hoặc GUI.

## Mask hiện tại và vấn đề

`ScratchDetector.calibrate()` hợp các biên Canny của mọi ảnh sạch đã căn chỉnh với biên của median nền, sau đó giãn. Với canvas 1536 px và feature 1000 px, bán kính giãn là max(2, ceil(3/(1000/1536))) = 5 px. Mask này chặn tín hiệu trước morphology và vùng cho phép của LSD. Xước cắt qua cấu trúc cũng có thể bị chặn. Báo cáo trước đo 58/71 nét có ít nhất nửa đường tâm nằm trong mask.

Thử nghiệm này giữ nguyên mask ban đầu và chỉ tạm mở một số hành lang hẹp có bằng chứng ảnh, thay vì thu nhỏ mask ở mọi nơi.

## Bằng chứng để mở hành lang

1. Tìm đoạn LSD trên crop PCB ở độ phân giải camera gốc, đúng cách chuẩn hóa và dò dịch chuyển tiết diện của detector cũ.
2. Đoạn phải đạt các ngưỡng cũ: dài ≥60 px chuẩn hóa, rộng ≤10 px, dài/rộng ≥12, ridge hai phía ≥60% với ngưỡng tương phản theo nhiễu không đổi.
3. Cần ít nhất 17 px chuẩn hóa điểm neo **nằm ngoài mask gốc**, kế thừa độ dài kernel hỗ trợ hướng hiện tại. Có hai chế độ: `raw_anomaly` dùng tín hiệu bất thường của `raw_mask` cũ; `native_ridge` (mặc định) dùng profile hai phía trên pixel camera gốc với cùng ngưỡng tương phản/nhiễu. Chế độ sau giảm phụ thuộc vào mặt nạ bất thường đã bị chặn, không thay ngưỡng detector chính. Chỉ phần đường nằm giữa điểm neo đầu và cuối được xem xét mở.
4. Có pixel mask nằm giữa các neo. Dùng structure tensor của **nền sạch** tại phần bị mask để kiểm tra năng lượng gradient theo hướng đoạn. Yêu cầu tỷ lệ ≥0,50: hướng đoạn phải có bằng chứng cắt qua cấu trúc, không chỉ chạy song song với biên nền. Đây là tiêu chí định hướng bổ sung của thử nghiệm, không thay ngưỡng hình học cũ.
5. Profile nguồn chưa được nền sạch giải thích theo bộ đối chiếu 0,90/50% đã thử ở vòng trước. Không dùng annotation để quyết định mở.
6. Mở hành lang theo độ rộng ứng viên, tối đa 10 px chuẩn hóa; chỉ mở phần giao với mask gốc, trong vùng PCB và ngoài vùng bão hòa. Xếp hạng bằng profile, độ dài neo và năng lượng cắt; tổng mở không quá **5% diện tích mask gốc mỗi ảnh**. Giữ nguyên ít nhất 95% mask.

Các ngưỡng bổ sung định hướng/budget được cố định trước khi xem kết quả. Chưa phải tham số đã xác nhận cho sản xuất. Nhiều vết cong hoặc vết chạy dọc đường mạch có thể chưa đủ bằng chứng theo thiết kế này.

Lượt đầu với neo `raw_anomaly` được lưu riêng tại `results/scratch_local_mask_20261110_221856_969169_102ad38e`: không mở được pixel nào trên 66 ảnh. Vì phụ thuộc này quá chặt, thử nghiệm tiếp chuyển nguồn bằng chứng neo sang `native_ridge`, giữ nguyên các ngưỡng, hướng cắt, độ dài neo và ngân sách. Không dùng GT để chọn vị trí mở. Kết quả hai lượt được báo cáo riêng, không ghi đè lượt đầu.

## Chạy detector và ước lượng nhiễu

Gọi nguyên `ScratchDetector.detect()` trước và sau; chỉ thay `structure_mask` tạm thời. Điều kiện photometric, chiều dài, rộng, normal-ridge, morphology, LSD và loại trùng đều không đổi. Mask gốc được khôi phục cả khi lần phát hiện sau gặp lỗi.

Vùng tính sigma nhiễu luôn là vùng của mask gốc. Nếu tính lại sigma trên mask đã mở, ngưỡng tương phản sẽ trôi và phép so sánh không còn đo riêng thay đổi mask. Chương trình kiểm tra sigma gốc và chuẩn hóa trước/sau bằng nhau.

Áp dụng **cùng bộ lọc profile nền sạch** cho cả hai phía. Đối chứng chính là `scratch_clean_profile_20261110_215722_259817_79bf6e80` (mask cố định, chín ứng viên sai). Cũng báo số liệu thuật toán gốc (11 ứng viên sai) để truy vết. Mẫu sạch/cấu hình được khôi phục đúng baseline và yêu cầu ảnh median, mask trùng từng pixel. Chạy lại detector gốc phải tái lập tọa độ ứng viên và độ phủ trước khi chấp nhận kết quả mới.

## Đánh giá

Chỉ dùng 66 ảnh SIFT thành công: 58 NO_SCRATCH và tám SCRATCH với 71 polyline. Loại 11 ảnh lỗi căn chỉnh; không dùng nhánh dự phòng. Nhãn và GT chỉ được dùng sau phát hiện.

Độ phủ dùng dung sai 12 pixel gốc và tiêu chí ≥50% như trước. Ghi riêng mức tăng/giảm của từng nét, số ứng viên sai trên ảnh sạch và mảnh không được GT hỗ trợ trên ảnh SCRATCH. “Số nét bị mask che” là số polyline có ≥50% điểm tâm nằm trong mask cấu trúc, không phải số vết vật lý độc lập hoặc số trường hợp chắc chắn chỉ thất bại do mask.

Output: `summary.json`, `per_image.csv`, `polyline_comparison.csv`, `predictions/`, `seeds/`, `masks/`, `comparisons/`, `code_snapshot/` và `integrity_check.json`. Minh họa gồm GT xanh, dự đoán trước/sau đỏ, vùng mở cyan. Không tự ghi nhãn vào dataset.

## Giới hạn cần đọc cùng kết quả

Vết không có đủ neo ngoài mask sẽ không được mở. Vết nằm song song với biên mạch, cong mạnh hoặc bị chia thành các LSD ngắn có thể bỏ sót. Vùng bão hòa tiếp tục được bảo vệ vì không đủ thông tin để xác nhận đường xước. Mở mask có thể làm component nhập vào biên mạch rồi bị bộ lọc cũ loại, hoặc sinh thêm ứng viên sai; phải đo trên cả ảnh sạch và vết thật. Không dùng annotation để mở đúng vị trí cần tìm. Chưa tích hợp GUI và chưa có đánh giá Test mù độc lập theo PCB vật lý.
