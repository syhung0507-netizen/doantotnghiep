# Nhánh OpenCV phát hiện vị trí nghi có vết xước

Chạy riêng từ `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_opencv.py
```

Script dùng dataset 77 ảnh đã chỉ định, kiểm tra dữ liệu trước rồi ghi một thư mục mới `results/scratch_opencv_<timestamp>_<uuid>`. Không sửa ảnh, annotation, dataset cầu hàn, checkpoint hoặc GUI camera.

## Kiểm tra đầu vào

Đối chiếu 77 dòng CSV với ảnh gốc, bản sao, SHA-256 file/pixel và JSON annotation. Yêu cầu 11 SCRATCH, 66 NO_SCRATCH; 11 ảnh SCRATCH phải hoàn tất annotation. Đọc mọi polyline, kiểm tra điểm hữu hạn và nằm trong 5472×3648. Phát hiện lỗi thì dừng, không tự sửa dữ liệu.

## Cách hoạt động

1. Chọn cố định 16 ảnh NO_SCRATCH phân bố đều theo thứ tự CSV để làm **calibration**, không chọn bằng kết quả trên SCRATCH. Dùng 4 ảnh trong nhóm này làm các mốc ảnh sạch. Mỗi mốc cần đủ ảnh sạch căn chỉnh tin cậy để tạo nền thống kê. Đây là bản nền OpenCV, không phải huấn luyện mạng AI.
2. Tìm vùng PCB qua hình học lỗ; chỉ crop vùng tìm đặc trưng ở bộ nhớ, không lưu thay ảnh gốc. Dùng SIFT/RANSAC kiểm tra mạch/chữ in phân bố trên PCB. Không đủ hỗ trợ thì trả UNINSPECTABLE, không kết luận sạch.
3. Quy về một hệ tọa độ PCB chung cho đối chiếu nền; chọn mốc theo số inlier rồi tỷ lệ inlier, không chọn theo số vết phát hiện hay annotation. Median nền sạch, biên từng ảnh sạch và đáp ứng ridge được dùng để phân biệt đường mạch/chữ in thông thường.
4. Cân bằng nền bằng chia nền Gaussian và CLAHE; lấy ridge sáng và tối bằng top-hat/black-hat. Ngưỡng photometric có sàn lượng tử 3 gray-level và tăng theo 4 lần sigma nhiễu đo bằng MAD của high-pass, không chỉ dùng một ngưỡng sáng tuyệt đối.
5. Nhánh hình thái kiểm tra liên tục theo nhiều hướng, nối đứt đoạn ngắn, phân tích chiều dài, độ rộng, tỷ lệ dài/rộng, PCA, độ compact và tỷ lệ pixel thực sự hỗ trợ. Đốm nhỏ/khối ngắn không thể chỉ nhờ sáng hơn nền mà qua bước này.
6. Nhánh LSD tìm đường trực tiếp trên **crop PCB độ phân giải camera gốc**, tránh mất đường xước mảnh khi resize. Tọa độ crop được cộng offset về frame gốc. Hệ tọa độ chuẩn hóa chỉ dùng để đối chiếu nền và quy đổi kích thước hình học.
7. Kiểm tra tiết diện: đường mảnh phải sáng hơn hoặc tối hơn **cả hai bên** trên phần lớn chiều dài; mép đồng dạng bước sáng–tối một phía bị loại. Những đường được bản nền sạch hỗ trợ ở vị trí lân cận không được coi là xước mới. Vẫn có thể nhầm sợi/đường phản sáng dài; không tuyên bố ảnh grayscale đơn lẻ phân biệt tuyệt đối mọi trường hợp.
8. Loại bằng chứng trùng nhau giữa component và hai biên LSD; xuất polyline dự đoán về hệ pixel camera gốc. Mọi output nằm trong results, không ghi vào JSON người dùng vẽ.

## Cơ sở và giới hạn ngưỡng

Các kích thước được quy ước trên PCB canvas 1536px, khoảng cách lỗ khoảng 1296px. Nhánh native quy đổi chiều dài/độ rộng theo scale căn chỉnh tại vùng PCB, không giả định ảnh hiển thị là tọa độ thật và không suy ra mm khi chưa có hiệu chuẩn vật lý.

| Tiêu chí | Giá trị khởi đầu | Mục đích |
|---|---:|---|
| Chiều dài | ≥60px chuẩn hóa | Lớn hơn đáng kể các đốm/hạt nhỏ trong kiểm tra tổng hợp; không nhằm giữ mọi vết rất ngắn |
| Độ rộng | ≤10px chuẩn hóa | Giới hạn đối tượng mảnh, loại khối/glare rộng |
| Dài/rộng | ≥12 | Đốm tròn hoặc khối vuông không đạt |
| Aspect của rotated box | ≥4 (component) | Loại hình khối, vẫn cho cong nhẹ |
| PCA linearity | ≥6 (component) | Hạn chế mạng nhiễu phân nhánh/đám hạt |
| Circularity | ≤0,35 (component) | Giảm compact spot |
| Nối khoảng trống | kernel hướng 9px | Cho phép đứt ngắn, không nối tùy ý những hạt cách xa |
| Hỗ trợ thực | ≥40% (component) | Không coi phần lớn đường nối giả là bằng chứng |
| Tiết diện hai phía | ≥60% điểm | Đòi hỏi đặc tính ridge/valley trên đa số chiều dài |
| Đường có sẵn trên nền sạch | hỗ trợ <50% | Không coi toàn bộ một đường mạch có sẵn là xước mới |

Đây là thông số thiết kế ban đầu có đối chứng hình học và nền sạch, chưa phải thông số được xác nhận cho sản xuất. Không hạ ngưỡng để buộc cả 11 ảnh có phát hiện. Ngưỡng không thể bù cho ảnh mờ/tối hoặc sai căn chỉnh. Các đường rất ngắn, sát biên mạch/chữ hoặc phản sáng yếu có thể bị bỏ sót.

Mẫu sạch có thể khác bóng thiếc, tem hoặc điều kiện chiếu sáng; vùng loại trừ cấu trúc có thể làm mất một phần vết thật cắt qua đường mạch. Vì thế phải đọc cả đánh giá vị trí và false-positive; không kết luận tốt chỉ vì báo được “có bất thường” trên ảnh SCRATCH.

## Đánh giá

- 16 NO_SCRATCH dùng calibration được báo cáo riêng; 50 ảnh còn lại không dùng để tạo nền.
- Cả 77 ảnh đã được xem trong quá trình phát triển, nên 50 ảnh đó **không phải Test mù độc lập**. Danh tính PCB vật lý của 66 ảnh cũ chưa xác minh.
- Mỗi polyline GT được lấy mẫu cách 2 pixel **ảnh gốc**. Mặc định dung sai vị trí 12 pixel gốc; vết đạt đối chiếu nếu ít nhất 50% điểm gần mask dự đoán trong dung sai này. Không thay dung sai để làm đẹp số liệu.
- Một đoạn dự đoán được GT hỗ trợ nếu ít nhất 50% điểm centerline gần GT trong cùng dung sai. Có thể phát hiện một đoạn đúng nhưng chưa đạt độ phủ 50% toàn vết; hai con số được tách riêng.
- Annotation là centerline, không có độ rộng, nên không báo region IoU như thể đã có segmentation mask thật.
- UNINSPECTABLE được liệt kê riêng, không tính như true negative hoặc “đã kiểm tra không có xước”.
- 96 polyline là 96 annotation trên 11 **ảnh**, không nhất thiết là 96 vết vật lý độc lập: GROUP_A có nhiều ảnh của cùng PCB dưới ánh sáng khác nhau.

## Output

- `data_audit.json`: kiểm tra dataset và annotation.
- `config.json`: cấu hình và các ảnh nền calibration.
- `per_image.csv`, `summary.json`, `REPORT.md`: đánh giá toàn bộ ảnh.
- `comparisons/IMAGE_XXXX.png`: GT xanh / dự đoán đỏ / các anomaly bị loại màu cam. Cam không tự động có nghĩa là “bụi thật”.
- `predictions/`: polyline dự đoán ở tọa độ camera gốc và kết quả đối chiếu.
- `rejections/`: chiều dài, độ rộng, aspect, circularity, tiết diện và lý do loại từng ứng viên.
- `code_snapshot/`: mã dùng cho lượt chạy, để phân biệt các phiên bản thử nghiệm.
- `protected_inputs.json`: checksum dữ liệu/camera/checkpoint đã đối chiếu sau chạy.

Các thử nghiệm tổng hợp trong `src/test_pcb_scratch_opencv.py` kiểm tra đường mảnh, cong nhẹ, đường đứt, hạt tròn, khối, bụi thưa/aligned, mép đồng dạng step và quy đổi tọa độ. Kết quả tổng hợp không chứng minh đã loại được mọi bụi thật; chưa có nhãn riêng của bụi/hạt bẩn để đo chỉ số đó trên ảnh thật.

Không tích hợp nhánh này vào GUI cầu hàn khi chưa đạt kiểm tra vị trí và tỷ lệ báo nhầm phù hợp. Đọc báo cáo thực nghiệm cụ thể trước khi dùng kết luận.
