# Thử nghiệm tham chiếu đường mạch trong chính ảnh kiểm tra

Chạy tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_trace_reference_multitone.py
```

Mỗi lần chạy tạo thư mục `results/scratch_trace_reference_multitone_<timestamp>_<uuid>` mới. Đây là thử nghiệm đánh giá offline, không trả kết luận PCB sạch và không tích hợp GUI.

## Nguồn dữ liệu và căn chỉnh

Đọc manifest của dataset 77 ảnh đã xác nhận; kiểm tra file, kích thước, checksum và annotation bằng hàm audit hiện có. Chỉ đánh giá 66 ID đã căn chỉnh thành công trong `scratch_object_filter_v2_20261110_231941_228697_722a205f/per_image.csv`: 8 SCRATCH, 58 NO_SCRATCH, 71 polyline. Mười một ảnh căn chỉnh thất bại và 25 polyline ngoài phạm vi không được tính thành ảnh sạch.

Tái sử dụng đúng ma trận homography đã lưu của V2, nhân tỉ lệ 1,5 để warp ảnh BMP gốc sang mặt phẳng phân tích 2304×2304. Không chạy lại SIFT hay nới ngưỡng. Thuật toán chỉ nhận **một ảnh kiểm tra**, không nhận hoặc giải mã ảnh PCB sạch tham chiếu. Không gọi nhánh so sánh/trừ ảnh sạch. Việc dùng lại ma trận căn chỉnh không phải đối chiếu quang học với ảnh sạch.

## Cơ chế

1. Ước lượng trường sáng thô bằng Gaussian trên ảnh giảm mẫu. Bản multitone chỉ dùng vùng PCB để ước lượng trường sáng, hạn chế nền jig sáng lọt vào phép chuẩn hóa.
2. Phân vùng các bề mặt sáng rộng bằng Otsu, close/open và connected components. Các vùng có nhiều cạnh dài hoặc hình học kéo dài được coi là **giả thuyết đường mạch**, không phải nhãn đồng đã được xác minh. Cả chữ in, mối hàn và cấu trúc sáng khác vẫn có thể bị phân vùng nhầm.
3. Vùng tham chiếu gồm toàn bộ bề mặt giả thuyết và lân cận 32 pixel ở hệ PCB 1536. Không cấm điểm nằm trên, gần hoặc cắt qua đường mạch.
4. Mỗi vùng có mức sáng bề mặt/lân cận riêng. Sau chuẩn hóa hai mức sáng, xây dựng profile median/MAD theo khoảng cách có dấu tới biên và 8 hướng pháp tuyến. Biên/halo lặp lại được học thành cấu trúc bình thường từ **chính ảnh đó**. Bản multitone tách vùng sáng rộng nổi bật thành vật liệu tham chiếu riêng, nhằm tránh gộp chữ trắng với bề mặt đường mạch. Phép open chỉ tạo tham chiếu rộng; không open/xóa nét xước trên ảnh đầu vào của bộ đo bất thường.
5. Bất thường là phần sai lệch khỏi profile vượt dải 3×MAD chuẩn hóa; xét cả sáng hơn và tối hơn. Điểm không đủ mẫu tham chiếu có score bằng 0 và được ghi rõ trong `context_reliable`, không chứng minh vị trí đó sạch.
6. Từ ảnh bất thường, lấy ridge hẹp và nối khoảng đứt ngắn theo nhiều hướng. Đánh giá chiều dài, chiều rộng, tỉ lệ dài/rộng và mức bằng chứng thực sự. Kết hợp skeleton polyline cho đường hơi cong và LSD cho đoạn thẳng. Không cấm hướng song song/cắt ngang với đường mạch. Không xây dựng classifier hoặc bộ lọc bụi.

## Ngưỡng và ý nghĩa

Đơn vị dưới đây là pixel trên hệ PCB 1536; khi phân tích 2304, nhân 1,5. Không diễn giải thành mm khi chưa hiệu chuẩn camera.

- Tham chiếu rộng: open 13, diện tích ≥256, span ≥60; khoảng lân cận 32. Cần rộng hơn nét xước ứng viên để không học nét mảnh thành toàn bộ vật liệu bình thường.
- Profile: khoảng cách ±24, bin 2; ít nhất 128 mẫu, gộp các hướng cùng khoảng cách nếu thiếu mẫu.
- Ngưỡng bất thường: `max(3, 4 × MAD nhiễu cao tần)`; không dùng annotation để quyết định ngưỡng cho từng ảnh.
- Chiều dài ≥60, chiều rộng ≤10, chiều dài/rộng ≥12. Giữ các mức hình học từ cấu hình thí nghiệm có sẵn; không nới để ép đạt 71 nét.
- Directional close 9, support 17; LSD yêu cầu bằng chứng ≥60%, khoảng trống lớn nhất ≤17. Skeleton dùng support ≥40%, tỉ lệ bounding box xoay ≥4.
- Không lọc theo khoảng cách tới đường mạch, lỗ vít hoặc theo nhãn bụi. Đốm tròn có thể bị loại do không đạt hình học đường; không có mô-đun nhận dạng bụi riêng.

Đây là các giả thuyết kỹ thuật có giải thích, chưa phải bộ tham số tối ưu hoặc đã được xác nhận trên tập kiểm thử độc lập. Các ảnh hiện có là tập phát triển đánh giá lặp lại; không suy diễn khả năng tổng quát hóa hoặc độ chính xác sản xuất.

## Đánh giá và tọa độ

Annotation chỉ được đọc để tính điểm/vẽ minh họa sau dự đoán. Dùng cùng định nghĩa V2: lấy mẫu polyline gốc, điểm được phủ khi cách mask dự đoán không quá 12 pixel **ảnh camera gốc**. Một nét đạt khi ≥50% điểm được phủ. Báo cáo trung bình từng nét và trung bình trọng số chiều dài riêng. Tất cả ứng viên trên NO_SCRATCH đều được tính là sai; ứng viên trên SCRATCH có dưới 50% centerline nằm gần GT được báo là chưa được annotation hỗ trợ, không tự khẳng định chắc chắn mọi ứng viên đó đều là cấu trúc sai.

`polyline_original` được chiếu ngược bằng inverse homography; `polyline_canonical` trong nhánh này là tọa độ mặt phẳng phân tích 2304 (tên khóa được giữ để tương thích hàm đánh giá). JSON có ghi hệ tọa độ.

## Đầu ra và giới hạn

- `frames/`: ảnh đã căn chỉnh, giả thuyết đường mạch, context hình học/tin cậy, profile bình thường, score, binary.
- `models/`: vùng tham chiếu, độ tương phản, số mẫu, profile, nhiễu/ngưỡng từng ảnh.
- `candidates/`: cả ứng viên giữ và loại, lý do hình học.
- `predictions/`: đường dự đoán ở hai hệ tọa độ; `per_image.csv`, `polyline_coverage.csv`, `summary.json`.
- `comparisons/`: bốn panel vùng tham chiếu / GT / dự đoán / score. GT xanh, dự đoán đỏ. Ảnh score có khuếch đại để quan sát, không thay ngưỡng.

Không bảo đảm phát hiện mọi nét song song, trên hoặc cắt ngang đường mạch. Nét có độ tương phản thấp, profile biến thiên, nét dài chiếm phần lớn nhóm tham chiếu, chữ in và halo không lặp lại đều gây lỗi. Vùng ngoài context hoặc vật liệu không đủ tương phản bị bỏ sót. Không xem việc không có ứng viên là kết luận PCB sạch. Kết quả thực tế và quyết định có nên phát triển tiếp nằm trong báo cáo từng lượt.

Các kiểm tra hình học/điều khiển bằng ảnh tổng hợp:

```powershell
python src/test_pcb_scratch_trace_reference_multitone.py
```

Gồm nét sáng trên/sát/cắt đường mạch, nét tối, context chứa bề mặt và lân cận, halo bình thường lặp lại, tách chữ trắng rộng, trường hợp không đủ tham chiếu và phép chiếu ngược tọa độ. Không sử dụng hoặc sửa annotation thật để tạo các điều khiển này.
