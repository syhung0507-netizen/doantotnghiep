# Liên tục đường mạch với trạng thái UNKNOWN

Chạy từ `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_trace_continuity_unknown.py
```

Mỗi lượt tạo `results/scratch_trace_continuity_unknown_<timestamp>_<uuid>` mới. Đây là nhánh thử nghiệm độc lập, không mở GUI hoặc kết nối camera.

## Giữ nguyên và thay đổi

Hàm dựng hình học được gọi lại trực tiếp từ nhánh continuity cũ. Material, skeleton, distance transform, hướng tensor, chiều rộng, via, khe thiết kế và vùng artwork có cùng giá trị như cũ; có kiểm tra array equality. Không sửa nguồn hay ngưỡng của các bản cũ.

Artwork được giữ thành bản đồ trạng thái:

| Giá trị | Ý nghĩa |
|---|---|
| 0 | Khác/ngoài mô hình đường mạch |
| 1 | Phần mạch nhìn thấy được mô hình hóa |
| 2 | UNKNOWN do chữ/logo/ký hiệu che khuất |
| 3 | Via/pad/lỗ bình thường trong thiết kế |

Ảnh gốc vẫn hiển thị đầy đủ, không bị xóa pixel. UNKNOWN không mang nhãn sạch hoặc xước. Khả năng nhận vùng in vẫn dựa trên box artwork của PCB này và vùng nét sáng giả thuyết cũ, không phải OCR hay nhận dạng logo tổng quát. Chưa bảo đảm cho chữ/logo chưa thấy.

## Kiểm tra đoạn nhìn thấy hai phía

Vẫn đo profile dọc mạch tại flank ±max(12,0,75w), ±max(24,1,5w). Nếu vị trí lấy mẫu dự kiến nằm trong UNKNOWN, tìm tiếp theo hướng mạch với bước8pixel, tối đa320pixel. Vị trí thay thế phải nhìn thấy, có vật liệu, chiều rộng phù hợp trong35% và hướng tương hợp trong20°. Sau khi ra khỏi UNKNOWN chỉ cho phép thêm60pixel để tìm lại phần hình học tin cậy sát biên. Không dùng cơ chế tìm này để tự vượt khe thiết kế bình thường.

Giới hạn320pixel là giả thuyết kỹ thuật theo chiều cao vùng L298N khoảng215pixel cộng flank và margin. Không chọn lại bằng annotation từng ảnh. Đơn vị làpixel trên hệ PCB1536, chưa phải mm và chưa được xác nhận trên tập độc lập.

Hai trạng thái context ở vùng UNKNOWN:

- `UNKNOWN_WITH_COMPATIBLE_VISIBLE_ENDS`: có profile/hướng/chiều rộng hai phía nhìn thấy phù hợp.
- `UNKNOWN_WITHOUT_CONFIRMED_VISIBLE_PAIR`: chưa tìm được cặp nhìn thấy đủ tin cậy.

Cả hai vẫn UNKNOWN. Hai đầu tương hợp không chứng minh phần mạch ẩn liên tục; hai đầu không tương hợp không chứng minh có vết đứt. Không dùng cường độ ở tâm pixel bị chữ che để sinh event xước.

## Chỉ xuất bằng chứng nhìn thấy

- Event phải ở pixel mạch nhìn thấy, lệch cùng chiều so hai flank, đủ tương phản và có hướng cắt mạch ít nhất30°. Giữ các ngưỡng độ sáng/nhiễu, chiều dài/rộng và support cũ.
- Ridge ở UNKNOWN bằng0 để nét chữ không tạo bằng chứng xước.
- Đề xuất Hough có thể nối các neo qua UNKNOWN tối đa320pixel. Chỉ các đoạn nhìn thấy tham gia đo ridge và support. Vùng trống nhìn thấy vẫn bị giới hạn khoảng mất bằng chứng17pixel; không biến khe thiết kế thành đoạn xước.
- Không bác bỏ cả ứng viên vì chạm chữ. Chia thành các fragment nhìn thấy dài ít nhất17pixel; parent cần tối thiểu60pixel nhìn thấy. Chỉ các fragment này xuất tọa độ và đóng góp mask dự đoán. UNKNOWN và via luôn có mask dự đoán bằng0.
- Số ứng viên báo cáo là số fragment thực sự xuất; số parent cũng được lưu để tránh nhầm tăng fragment với tăng số vết xước vật lý.
- Không có bộ lọc bụi và không có kết luận PCB sạch.

## Đánh giá

Dùng đúng66ID alignment thành công:8SCRATCH,58NO_SCRATCH,71polyline; cùng homography đã xác nhận và cùng nguồn dữ liệu như V2/continuity cũ. Audit77ảnh/annotation trước chạy.11ảnh alignment thất bại và25polyline ngoài phạm vi không được tính sạch.

Dung sai12pixel camera gốc và mức đạt50% như trước. Bổ sung guard: điểm GT trong UNKNOWN luôn nhận điểm phát hiện0, kể cả khi nó ở gần fragment nhìn thấy trong phạm vi dung sai. Vì vậy không vô tình cộng độ phủ cho phần ẩn. Không giảm mẫu số71 hay bỏ phần UNKNOWN khỏi chiều dài GT. Guard này nghiêm hơn phép tính gần biên thông thường, được công bố để so sánh minh bạch.

Đây là tập phát triển đã đánh giá lặp; nhiều ảnh cùng PCB vật lý, không phải66PCB độc lập. Độ phủ và falsepositive phải được đọc cùng tỷ lệ UNKNOWN, không suy diễn độ chính xác sản xuất.

## Đầu ra

- `models/*_observation_state.png`: map mã0–3 nêu trên; `*_unknown.png` là mask0/255. Map raw có mức sáng thấp vì lưu mã, không phải ảnh hiển thị tăng sáng.
- `frames/*_unknown_context.png`:0=không UNKNOWN,1=UNKNOWN có hai phía tương hợp,2=UNKNOWN chưa xác nhận hai phía. Cả1và2đều chưa có kết luận phần ẩn.
- `frames/*_visible_flank_search.png`: vùng đã tìm lại flank; `*_accepted.png` không có pixel dự đoán trongUNKNOWN.
- `predictions/`: fragment ở hệ camera gốc và PCB1536, parent ID, trạng tháiứng viên; `unknown_verdict` và `scratch_verdict` để trống.
- `decisions/`, CSV từng ảnh/nét, `summary.json`, báo cáo Markdown và `integrity_check.json`.
- `comparisons/`, `contact_sheet.png`: UNKNOWNcam, via vàng, event tím, GTxanh và ứng viên đỏ.

Sau khi đánh giá có thể xuất các ví dụ chi tiết so V2 và continuity cũ:

```powershell
python src/illustrate_pcb_scratch_trace_continuity_unknown.py results/<thu_muc_ket_qua>
```

Lệnh minh họa yêu cầu thư mục `illustrations` chưa tồn tại, không ghi đè lượt cũ.

Kiểm tra9điều khiển:

```powershell
python src/test_pcb_scratch_trace_continuity_unknown.py
```

Không có dự đoán trongUNKNOWN là điều kiện bắt buộc; không xem nó là đã phát hiện được vết xước dưới chữ. Các nét dọc mạch, mặt đồng rộng, nét mờ và hình học giao nhau vẫn có thể bị bỏ sót.
