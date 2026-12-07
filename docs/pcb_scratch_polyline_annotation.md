# Đánh dấu vết xước bằng polyline

Trong `C:\doantotnghiep`, chạy một lệnh:

```powershell
python src/annotate_pcb_scratches.py
```

Công cụ đọc đúng CSV của dataset:

`datasets/pcb_scratch_v1/camera_scratch_labeled_20261110_170232_120591_5babf0dc/labels.csv`

## Thao tác

- Chỉ 8 ảnh SCRATCH xuất hiện trong luồng vẽ, giữ nguyên thứ tự CSV. Tên ảnh, nhóm PCB và đường dẫn được hiển thị.
- Giữ chuột trái và kéo theo vết xước; thả chuột để kết thúc một nét. Mỗi nét là một polyline riêng. Có thể vẽ nhiều nét trên mỗi ảnh.
- Vết xước thẳng: giữ **Shift trước khi nhấn chuột trái**, kéo từ đầu đến cuối rồi thả chuột. Công cụ nối thẳng hai đầu, bỏ qua rung tay ở giữa; JSON lưu polyline gồm hai điểm ảnh gốc. Vết xước cong vẫn dùng chuột trái không giữ Shift.
- Cuộn chuột hoặc dùng nút Phóng to/Thu nhỏ để zoom.
- Giữ chuột giữa và kéo, hoặc giữ Space rồi kéo chuột trái để di chuyển ảnh. Các thao tác kéo ảnh không tạo nét.
- `F` hoặc Vừa khung để thu ảnh vừa cửa sổ.
- Hoàn tác nét vừa vẽ (`Ctrl+Z`) xóa polyline cuối trên ảnh hiện tại.
- Xóa toàn bộ nét chỉ tác động annotation của ảnh hiện tại, không tác động ảnh.
- Ảnh trước / Ảnh tiếp theo, hoặc phím mũi tên, cho phép quay lại bổ sung/sửa.

## Lưu và mở tiếp

Mỗi nét hoàn chỉnh, thao tác hoàn tác hoặc xóa đều tự lưu JSON bằng ghi nguyên tử. Đóng rồi mở lại cùng lệnh để tiếp tục ở ảnh đầu tiên chưa có nét. Các nét đã lưu hiển thị lại.

Sau khi đánh dấu đủ vết xước trên tất cả ảnh, bấm **Lưu và hoàn tất** và xác nhận. Nút này chỉ bật khi mỗi ảnh SCRATCH có ít nhất một polyline; công cụ không thể tự biết người dùng đã đánh dấu hết mọi vết xước. Vẫn có thể mở lại và sửa; thay đổi mới sẽ đưa trạng thái tổng thể về chưa hoàn tất để xác nhận lại.

JSON lưu riêng tại:

`datasets/pcb_scratch_v1/annotations/polylines/camera_scratch_labeled_20261110_170232_120591_5babf0dc/annotations.json`

JSON có đủ 74 bản ghi, gồm tên ảnh, đường dẫn gốc, SHA-256, nhãn từ CSV, width/height, nhóm PCB và danh sách polylines. Mỗi polyline gồm `polyline_id` và `points: [[x, y], ...]`. 66 ảnh NO_SCRATCH có `annotation_status: not_required` và `polylines: []`; không được yêu cầu vẽ. 8 ảnh SCRATCH ban đầu là pending với danh sách nét rỗng.

Tọa độ dùng pixel ảnh gốc, gốc trên-trái, x tăng sang phải, y tăng xuống dưới; số thực giữ độ chính xác khi zoom. X nằm trong `[0, 5471]`, Y trong `[0, 3647]` đối với dataset này. Ảnh hiển thị bằng pixmap gốc với device pixel ratio 1; điểm chuột được ánh xạ ngược từ viewport qua scene về image item. Không dùng kích thước cửa sổ hoặc một hệ số resize cố định để lưu tọa độ.

Nét đang vẽ sẽ dừng khi đi ra ngoài ảnh, tránh nối qua vùng ngoài ảnh. Một lần nhấp không kéo không tạo polyline. Độ dày nét đỏ chỉ phục vụ hiển thị, không thay đổi tọa độ hoặc ảnh nguồn.

JSON có lock chống hai phiên ghi đồng thời, kiểm tra thay đổi bên ngoài, và bản sao lưu trước lần sửa đầu của mỗi phiên. CSV và ảnh gốc được kiểm tra checksum khi mở; ảnh được kiểm tra lại trước khi hoàn tất. Không tự thay nhãn khi CSV/nguồn khác dữ liệu đã lưu.

Không lưu annotation vào dataset 74 ảnh, không sửa ảnh/nhãn/dữ liệu cầu hàn, không huấn luyện hoặc tích hợp camera.

## Kiểm tra

`src/test_annotate_pcb_scratches.py` dùng ảnh giả: kiểm tra quy đổi tọa độ ở chế độ vừa khung, zoom 2,5 lần và sau pan; thao tác Space+trái không vẽ; nhấp không tạo nét; lưu/mở lại nhiều polyline với tọa độ thực; hoàn tác/xóa/trạng thái hoàn tất; chặn điểm ngoài biên, NaN và JSON sửa bên ngoài.

7 kiểm thử đạt. Kiểm tra GUI offscreen đã mở được cả 8 ảnh thật mà không thêm nét; annotation khởi tạo vẫn có 0 polyline. Không chỉnh sửa ảnh thật để thử vẽ.
