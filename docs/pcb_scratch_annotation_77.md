# Dataset 77 ảnh và công cụ đánh dấu vết xước

Trong `C:\doantotnghiep`, chạy một lệnh:

```powershell
python src/annotate_pcb_scratches_77.py
```

Dataset mới:

`datasets/pcb_scratch_v1/camera_scratch_77_20261110_175948_994994_57e8675c`

- `labels.csv`: 77 ảnh, 11 SCRATCH và 66 NO_SCRATCH.
- `annotations/annotations.json`: polyline trong hệ tọa độ ảnh gốc.
- `REPORT.md`, `summary.json`, `integrity_report.json`: nguồn, thống kê và toàn vẹn.

74 ảnh/nhãn cũ được giữ nguyên. Ba ảnh BMP mới nhất gán SCRATCH theo xác nhận người dùng:

- PCB_20261110_175138_055691.bmp
- PCB_20261110_175224_407369.bmp
- PCB_20261110_175229_453858.bmp

Công cụ chỉ hiển thị 11 ảnh SCRATCH. Đã chuyển nguyên 60 nét người dùng vẽ trên 8 ảnh cũ; ba ảnh mới chưa có nét. Khi mở, công cụ tiếp tục ở ảnh thứ 9/11, vẫn có thể dùng Ảnh trước để sửa các ảnh cũ trong bản annotation mới. Annotation phiên bản cũ không bị sửa.

## Thao tác

- Giữ chuột trái và kéo theo vết xước để tạo một nét tự do. Thả chuột kết thúc nét; có thể vẽ nhiều nét trên mỗi ảnh.
- Giữ Shift trước khi kéo chuột trái để vẽ đường thẳng từ điểm đầu tới điểm cuối.
- Cuộn chuột để zoom; chuột giữa + kéo hoặc Space + kéo chuột trái để di chuyển ảnh.
- F để vừa khung; Ctrl+Z hoặc Hoàn tác để xóa nét cuối.
- Xóa toàn bộ annotation chỉ xóa nét của ảnh hiện tại trong JSON mới.
- Ảnh trước/Ảnh tiếp theo hoặc mũi tên để chuyển ảnh.
- Trạng thái Đã đánh dấu/Chưa đánh dấu và tiến độ được hiển thị.
- Mỗi nét hoàn chỉnh hoặc thao tác xóa/hoàn tác đều tự lưu. Đóng rồi mở cùng lệnh để tiếp tục.
- Sau khi đánh dấu đủ, bấm Lưu và hoàn tất và xác nhận.

Ảnh hiển thị bằng pixmap gốc, không tạo ảnh resize thay thế nguồn. Tọa độ chuột được quy đổi từ viewport qua scene về image item, lưu số thực [x, y] trên ảnh 5472×3648; zoom, fit hoặc pan không đổi hệ tọa độ. JSON chứa tên file, đường dẫn gốc, nhãn, kích thước, nguồn, nhóm PCB và danh sách polylines. Mỗi nét có polyline_id và danh sách điểm. 66 NO_SCRATCH có polylines rỗng và trạng thái not_required.

GROUP_A/B/C được giữ nguyên cho tám ảnh cũ. Nhóm vật lý của ba ảnh mới chưa xác minh, không suy đoán từ thời gian chụp. Chưa chia tập hoặc huấn luyện.

## Kiểm tra bàn giao

- Đủ 77 BMP gốc 5472×3648, 11 SCRATCH và 66 NO_SCRATCH.
- Không trùng checksum file hoặc pixel; bản sao khớp ảnh nguồn.
- 74 dòng manifest cũ giữ nguyên; 60 nét cũ giữ nguyên từng điểm và ID.
- 9 kiểm thử bằng ảnh giả đạt: tọa độ khi thu nhỏ/zoom/pan, nét thẳng, lưu/mở lại, và thư mục annotations riêng trong dataset mới.
- GUI offscreen mở được đủ 11 ảnh SCRATCH, không đưa NO_SCRATCH vào luồng vẽ; JSON mở lại thành công và không tự thêm nét.
- Giữ nguyên ảnh nguồn, dataset/annotation cũ, code camera và checkpoint; không huấn luyện.
