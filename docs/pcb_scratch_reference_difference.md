# Thử nghiệm phát hiện xước bằng so sánh ảnh PCB sạch

Chạy độc lập tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_reference_difference.py
```

Mỗi lượt tạo thư mục `results/scratch_reference_difference_<timestamp>_<uuid>` mới. Không sửa ảnh, annotation, thuật toán cũ, MobileNet hoặc GUI.

## Ảnh tham chiếu và alignment

Dùng bốn ảnh camera gốc có nhãn NO_SCRATCH đã xác nhận, đúng các mốc IMAGE_0001/0022/0044/0066 trong baseline. Mỗi ảnh kiểm tra dùng đúng mốc mà SIFT trước đó chọn thành công, không chọn theo GT hoặc số ứng viên. **Không dùng median tổng hợp làm ảnh sạch ở thử nghiệm này.** Các file gốc và SHA-256 được lưu trong `reference_sources.json`.

Tái sử dụng nguyên cơ chế tìm vùng PCB/lỗ và xác nhận SIFT hiện tại. Chỉ dùng 66 ảnh alignment thành công của tập trước: tám SCRATCH, 58 NO_SCRATCH, 71 polyline. Không đưa 11 ảnh lỗi và 25 nét ở nhóm lỗi vào chấm như ảnh sạch.

Thêm ECC tịnh tiến toàn cục nhỏ, không biến dạng cục bộ. Chỉ nhận nếu correlation ≥0,80, sai khác đặc trưng giảm và độ dịch không vượt giới hạn suy từ RANSAC SIFT (4,608 px trên canvas 1536). Không đạt thì giữ alignment SIFT thành công và ghi rõ lý do, không nới ngưỡng.

So sánh ở canvas **2304×2304**: warp trực tiếp cả hai ảnh BMP gốc bằng homography tương ứng, tránh phóng to một ảnh trung gian đã giảm về 1536. GT vẫn lưu ở 5472×3648; homography cuối gồm hiệu chỉnh ECC và scale, mọi polyline dự đoán được quy ngược chính xác về ảnh gốc.

## Sai khác, ánh sáng và lệch nhỏ

1. Làm trơn Gaussian nhẹ hai ảnh, sigma 0,8 px theo canvas 1536 (1,2 px ở 2304).
2. Fit gain/offset cục bộ trên ROI PCB, trường ánh sáng có sigma 25 px chuẩn hóa, fit ở ảnh giảm bốn lần để tiết kiệm bộ nhớ. Dùng hai lượt hồi quy robust để tín hiệu khác biệt hẹp không chi phối trường chiếu sáng. Gain giới hạn 0,5–2; loại pixel bão hòa khỏi **phép fit ánh sáng**, không phân loại vật thể.
3. Xuất sai khác thô `abs(query-reference)` sau alignment; sai khác sau bù sáng `abs(query-matched_reference)`; sai khác chịu lệch nhỏ bằng minimum patch mean absolute difference trong lân cận giới hạn. Ở 2304, tìm dịch ±2 px, cửa sổ trung bình 5×5. Đây là tolerance phép so sánh, không phải warp cục bộ ảnh hoặc GT.
4. Đo sigma MAD của high-pass residual; ngưỡng thay đổi là max(3 mức xám, 4 sigma). Tolerance dùng cùng sigma của residual sau bù sáng, không dò theo GT.

Ba biến thể `raw`, `photometric`, `robust` đều được đánh giá. Biến thể cuối `robust` được định trước, không tự chọn biến thể cho kết quả tốt nhất sau khi xem annotation.

## Giữ vùng thay đổi dạng đường

Top-hat trên ảnh sai khác tìm thay đổi mảnh nổi trên vùng khác biệt rộng. Tiếp theo dùng hỗ trợ hướng, nối ngắt ngắn, component/skeleton và LSD trên **ảnh đáp ứng sai khác**, thay vì tìm trực tiếp trên ảnh PCB rồi mới loại cấu trúc.

Tiêu chí ban đầu kế thừa kích thước hình học tương đối của thử nghiệm trước: dài ≥60 px chuẩn hóa, rộng ≤10 px, dài/rộng ≥12. Quy đổi theo scale 1,5 sang canvas 2304; chiều dài component dùng polyline/skeleton thật. Nhánh LSD cần ≥60% điểm có bằng chứng sai khác vượt ngưỡng. Loại bằng chứng đường trùng nhau bằng overlap, không gán nhãn vật liệu.

**Không có bộ phát hiện/lọc bụi.** Không dùng bộ lọc cung lỗ, biên mạch, bộ phân loại vật thể hoặc structure mask của các thử nghiệm trước. Các điều kiện hình học chỉ chọn thay đổi dài–mảnh đúng bài toán; không xuất nhãn bụi hoặc tự gán SCRATCH/NO_SCRATCH vào dataset.

## Đánh giá và output

Độ phủ dùng cùng dung sai 12 pixel gốc, lấy mẫu cách 2 pixel, tiêu chí nét đạt ≥50%. Báo riêng ba biến thể và đối chiếu các phiên bản có mask/không mask/lọc V2 trước đó. Tách số mảnh gần GT khỏi số nét đạt đủ độ phủ; ảnh sạch có bất kỳ ứng viên nào được tính là báo nhầm.

- `references/`, `reference_sources.json`: ảnh mốc và nguồn thật.
- `frames/`: query aligned, matched reference, sai khác raw/photometric/robust và binary cuối. Các ảnh sai khác lưu cường độ thật 0–255, không nhân tương phản trong file số liệu.
- `comparisons/`: reference / GT xanh / dự đoán đỏ / heatmap sai khác robust. Heatmap nhân 4 chỉ để hiển thị (bão hòa từ khoảng 63,75 mức xám), không dùng ảnh đã tăng tương phản để chấm ngưỡng.
- `predictions/`, `candidates/`: tọa độ, phép biến đổi, profile hiệu chỉnh và lý do lọc.
- `per_image.csv`, `polyline_coverage.csv`, `summary.json`, `config.json`, `code_snapshot/`, `integrity_check.json`: kết quả và truy vết.

## Giới hạn

Ảnh sạch không được xác minh là cùng PCB vật lý trước khi gây xước. Khác chữ in, mối hàn, phản xạ và độ nét cũng là thay đổi thật giữa hai ảnh; phép trừ không tự xác định được nguyên nhân là xước. Bốn ảnh sạch đồng thời là ảnh tự đối chiếu trong tập NO_SCRATCH; báo thêm thống kê 54 ảnh sạch không tự đối chiếu.

Bù sáng có thể hấp thụ vệt rất rộng; tolerance lệch nhỏ có thể làm mất vết mảnh gần biên mạch. ECC chỉ sửa tịnh tiến nhỏ, không sửa sai lệch cục bộ hoặc mất nét. Bộ chọn đường vẫn có thể nhận biên sai khác bình thường thành xước. Không thêm lọc bụi để che hạn chế này. Tập đã được quan sát trong phát triển, chưa phải Test độc lập theo PCB vật lý.

Các đối chứng trong `src/test_pcb_scratch_reference_difference.py` kiểm tra bù sáng giữ vệt mới, bù dịch nhỏ, chiều biến đổi ECC và roundtrip tọa độ gốc. Kết quả tổng hợp không thay đánh giá trên ảnh thật. Chưa tích hợp GUI.
