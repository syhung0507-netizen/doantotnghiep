# Rà soát thủ công hình học 43 ROI

Công cụ riêng, chạy offline. Không tải MobileNet, không kết nối camera và không sửa GUI. Không thay reference, tọa độ ROI, checkpoint hoặc ngưỡng xác nhận hiện tại.

## Chạy

Tại `C:\doantotnghiep`:

```powershell
python src/roi_pad_geometry_review.py
```

Mặc định mở batch đã chuẩn bị mới nhất trong `results/roi_geometry_manual_review`. Chọn batch cụ thể bằng `--batch <đường dẫn>`. `--prepare` tạo một batch mới hoàn toàn; không dùng khi chỉ muốn tiếp tục phiên cũ.

## Đánh dấu

1. Chọn ảnh, ROI và pad ở hàng trên. Bên trái là reference, bên phải là ảnh cần duyệt. Khung/tâm cyan là tọa độ danh nghĩa, **không phải annotation thực tế**.
2. Chọn **Đặt tâm**, nhấp chuột trái vào tâm pad/chân hàn thực tế bên phải.
3. Chọn **Vẽ đường bao**, nhấp lần lượt các đỉnh quanh vùng pad/chân hàn thực tế cần được giữ trong crop. Nhấn Enter để kết thúc. Không cần giữ chuột vẽ thẳng. Vẽ đường bao theo cùng một quy ước trên mọi ảnh, không bao thêm nền, đường mạch hoặc quầng sáng. Nếu không thấy rõ ranh giới, chọn UNKNOWN.
4. Lặp lại cho pad còn lại, rồi bấm **Xác nhận hai pad**. Có thể chọn lại tâm hoặc vẽ lại đường bao để sửa.
5. Lăn chuột để zoom; giữ chuột phải hoặc giữa để di chuyển. Tọa độ được ánh xạ từ scene về ảnh aligned 2467×2467, không phụ thuộc zoom/pan. JSON xuất báo cáo có cả tọa độ quy ngược về ảnh camera qua homography.
6. **Ảnh/ROI tiếp** duyệt liên tục qua 43 ROI rồi sang ảnh sau. Danh sách phía trên cho phép đi thẳng đến ROI_032/ROI_033.
7. Bấm **Xuất báo cáo** khi cần. Đóng công cụ cũng lưu annotation và xuất một báo cáo mới.

Các thao tác đặt tâm, lưu đường bao, nhấp đỉnh nháp và xác nhận trạng thái được tự lưu. Nét nháp chưa Enter vẫn được giữ để tiếp tục sau khi chuyển ROI hoặc mở lại. Không thể xác nhận ROI nếu còn nét nháp của một trong hai pad. Esc bỏ đường bao nháp. Mỗi lần lưu có bản sao annotation trước đó trong `annotation_backups/`.

Pad dùng chung giữa các ROI chỉ có một annotation trên mỗi ảnh. Sửa pad sẽ chuyển những ROI đã xác nhận có dùng pad đó về UNREVIEWED để duyệt lại. Chỉ một phiên biên tập được mở cho mỗi batch.

## Trạng thái và báo cáo

- **UNREVIEWED**: chưa xác nhận; không xem là ROI sai.
- **UNKNOWN**: người dùng chưa xác định chắc chắn; không xem là ROI sai.
- **CONFIRMED**: người dùng xác nhận đã đánh dấu đúng cả hai pad; không phải nhãn OK/BRIDGE.

Chỉ CONFIRMED được tính sai lệch. Báo cáo `per_roi_pad_errors.csv` có dx, dy, sai lệch tâm và khoảng hở thực tế tới cạnh crop. `per_roi_summary.csv` tổng hợp từng ROI. Ô chưa đo để trống. Khoảng hở âm cho biết vùng pad được người dùng xác nhận nằm một phần ngoài crop, không kết luận lỗi cầu hàn.

Hai ROI_032 (CTRL_AUX1–CTRL2, crop 307×105) và ROI_033 (CTRL5–CTRL_AUX2, crop 309×105) dùng envelope bán kính danh nghĩa 50 px và margin khai báo 2 px. Đây là vùng nhạy cảm; cần vẽ cả ranh giới ngoài khung nếu có. Công cụ thêm 64 px ngữ cảnh, không thay kích thước crop gốc. Kết quả riêng nằm trong `margin_2px_ROI_032_033.csv` và `ROI_032_033_reference_comparison.jpg`.

Không chọn ngưỡng mới từ số liệu chưa duyệt hoặc cố đạt 43/43. Sau khi có annotation, dùng độ lệch tâm/đường bao thực tế để đánh giá lại bộ local matching; chưa tự động sửa bộ xác nhận trong bước này. Với chỉ bốn ảnh, đây là hiệu chuẩn ban đầu, chưa đủ chứng minh khả năng tổng quát.

## Nguồn và bảo toàn

Batch có manifest ghi ảnh gốc, bằng chứng nhãn OK/BRIDGE, homography từ bốn tâm lỗ đã xác nhận, SIFT chẩn đoán, fixed ROI và SHA-256. Không dùng dự đoán của mô hình làm nhãn vật lý. Ảnh SIFT thấp chỉ phục vụ rà soát, không được công cụ này cho phép MobileNet kiểm tra.

Annotation mới: `pad_annotations.json`. Báo cáo mới mỗi lần: `reports/report_<timestamp_uuid>/`. Ảnh dẫn xuất mới: từng thư mục tên ảnh trong batch. Không ghi vào nhãn/dataset gốc.

Kiểm tra offscreen, không mở camera:

```powershell
python -m unittest discover -s src -p test_roi_pad_geometry_review.py -v
```

Điểm giả trong kiểm thử chỉ ở thư mục tạm, không được đưa vào annotation người dùng.
