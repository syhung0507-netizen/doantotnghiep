# Căn chỉnh PCB bằng điểm tương ứng — offline

Tại `C:\doantotnghiep`, chạy một lệnh:

```powershell
python src/align_pcb_manual_points.py
```

Mặc định tiếp tục phiên mới nhất trong `results/pcb_manual_correspondence/`. Nếu chưa có phiên, chương trình tìm đúng BMP `PCB_20261117_175320_457939.bmp`, xác minh reference 2467×2467 và đọc nguyên JSON 43 ROI hiện tại. Không mở camera/GUI chính hoặc tải mô hình.

## Chế độ mới: nhấp gần lỗ vít, xác nhận tâm tự fit

Phiên mới mặc định bật **Tìm và xác nhận tâm lỗ quanh lần nhấp (4 cặp)**. Bạn không cần nhấp chính xác tâm:

1. Nhấp gần lỗ trên ảnh chuẩn bên trái. OpenCV chỉ tìm trong một vùng nhỏ quanh điểm nhấp, fit ellipse/vòng tròn qua nhiều ngưỡng ảnh.
2. Cửa sổ phóng to hiển thị **xanh = biên và tâm fit**, **vàng = vị trí bạn nhấp**. Xem đúng lỗ và đúng tâm rồi bấm **Dùng tâm này**. Nếu không đúng, bấm **Chọn lại**.
3. Nhấp gần **cùng lỗ** trên ảnh mới bên phải và xác nhận tương tự. Lặp đủ bốn cặp, có thể theo thứ tự trên trái → trên phải → dưới phải → dưới trái.
4. Bấm **Tính H / xem overlay**, kiểm tra 43 ROI. Trong chế độ lỗ, công cụ yêu cầu bốn cặp đều có tâm fit và xác nhận trên cả hai ảnh.

Nếu không có đủ biên, nhiều tâm khác nhau hoặc tâm không ổn định, công cụ báo chọn lại, không nhận điểm và không tự chuyển sang cặp tiếp theo. **Không có fallback lấy vị trí nhấp hoặc tâm Hough thô.** Tâm dùng tính H là tâm fit, không phải điểm nhấp.

Bộ fit dùng contour ellipse qua ít nhất ba ngưỡng, kiểm tra kích thước/độ tròn, độ phủ biên, sai số fit, tương phản và dao động tâm. Cho phép tâm từ biên trong hoặc ngoài có bằng chứng, không bắt buộc thấy đủ hai biên. Màu bên trong lỗ có thể sáng do nền jig; không chỉ dựa vào việc lỗ phải đen.

Đây là kiểm chứng hình dạng cục bộ, chưa chứng minh tuyệt đối đó là đúng lỗ vật lý. Cửa sổ xác nhận của bạn là bước cần thiết. Dao động tâm 2–3 px vẫn có thể đáng kể với ROI margin 2 px; luôn kiểm tra overlay và không tự xác nhận ROI.

Lăn chuột zoom, giữ chuột phải/giữa pan như cũ. Có thể tắt chế độ lỗ để thêm hai góc đường mạch bằng tay sau bốn cặp lỗ. Tối đa sáu cặp. Phiên có điểm thủ công cũ vẫn giữ nguyên và mở ở chế độ thủ công; muốn thử sạch, dùng `--new`. Không tự chuyển sáu điểm cũ sang tâm fit.

## Chọn điểm thủ công (khi tắt chế độ lỗ)

1. Nhấp chuột trái vào một chi tiết cố định trên ảnh chuẩn bên trái, sau đó nhấp **cùng chi tiết vật lý** trên ảnh mới bên phải. Chương trình đánh số và dùng cùng màu, nối cặp bằng đường nét đứt. Lặp lại 4–6 cặp; ưu tiên 6.
2. Chọn điểm quanh PCB: phía trên/dưới/trái/phải, thêm 1–2 điểm kiểm tra ở giữa. Các giao góc đường mạch rõ hoặc góc cấu trúc cố định thường dễ xác định hơn vùng đồng nhất. Chi tiết thiết kế khác giữa hai bo không phải điểm tương ứng.
3. **Không chọn mối hàn, tem hoặc vùng phản sáng.** Các đối tượng này có thể thay đổi hoặc nhô khỏi mặt phẳng PCB. Công cụ không thể tự chứng minh người dùng đã chọn đúng loại điểm.
4. Lăn chuột để zoom. Giữ chuột phải hoặc giữa để pan. Chọn ở mức zoom đủ thấy chính xác chi tiết. Nút **Vừa ảnh** đưa hai ảnh về khung nhìn đầy đủ.
5. Bảng điểm hiển thị tọa độ ảnh gốc, không phải tọa độ cửa sổ. Có thể tắt **Nối cặp điểm** hoặc **Hiện 43 ROI** nếu đường vẽ che chi tiết.

## Sửa điểm

Chọn hàng trong bảng, bấm **Chọn lại điểm CHUẨN** hoặc **Chọn lại điểm MỚI**, rồi nhấp điểm thay thế trên đúng ảnh. **Xóa cặp đang chọn** xóa cả hai điểm; các cặp được đánh số lại. **Hoàn tác / Ctrl+Z** khôi phục thao tác vừa sửa/xóa/chọn.

Mỗi thao tác lưu ngay `points.json`; bản trước đó vào `point_backups/`. Đóng rồi mở lại tiếp tục phiên cũ, kể cả cặp chưa chọn xong. Không tự xuất kết quả khi chỉ đóng cửa sổ.

## Tính và xem overlay

### Kiểm chứng cấu trúc độc lập tự động

Trong chế độ lỗ, nút **Tính H / xem overlay** chỉ dùng đúng **bốn cặp tâm lỗ đã fit và được bạn xác nhận** để tính H. Các điểm thủ công bổ sung cũ (nếu có) không được đưa vào phép fit này. Không cần nhấp thêm điểm.

Sau đó worker riêng kiểm chứng H bằng cấu trúc PCB trong chín vùng 3×3. H được giữ nguyên. Vùng lỗ, pad/mối hàn, chữ in, tem và phản sáng bị mask; toàn bộ vùng hỗ trợ descriptor/patch phải tránh mask. Kiểm tra dùng SIFT cục bộ và các góc cấu trúc với patch khớp xuôi–ngược. Không có ngưỡng SIFT toàn PCB 45%.

- **PASS**: đủ bằng chứng tương ứng độc lập và sai lệch trong giới hạn.
- **FAIL**: có bằng chứng cấu trúc tương ứng đáng tin cậy nhưng vị trí bị lệch vượt giới hạn.
- **UNCERTAIN**: thiếu đặc trưng hoặc chưa định vị được tương ứng chắc chắn; không kết luận H sai hay PCB lỗi.

Checkbox **Vùng kiểm chứng** bật/tắt lưới trạng thái trên hai ảnh. Status hiển thị số PASS/FAIL/UNCERTAIN và median/max từ matching được kiểm chứng, tách khỏi sai số tại bốn điểm fit. Nếu không có bằng chứng đủ tin cậy, số đo là **N/A**, không giả định 0 px.

Chỉ khi bằng chứng PASS trải rộng toàn PCB và mọi ROI có hỗ trợ độc lập gần cả hai pad, phù hợp margin gốc (kể cả 2 px), mới có trạng thái xác nhận hình học độc lập. Nếu chưa đủ, cả bộ 43 ROI giữ CHƯA XÁC NHẬN. Xác nhận hình học không phải nhãn chất lượng mối hàn; công cụ không gọi MobileNet và không cho phép pipeline camera tự kiểm tra.

Các giới hạn trong `src/pcb_manual_independent_verification.py` là guard thử nghiệm, chưa phải chứng nhận đo lường. Không tự điều chỉnh theo ảnh để đạt PASS. Mask có thể bảo thủ hoặc ảnh tham chiếu có đặc trưng yếu; xem ảnh mask và đối chiếu từng vùng để đánh giá.

Khi xuất, thư mục `independent_verification/` chứa:

- `regions_on_original.jpg`, `regions_aligned.jpg`: overlay vùng và vector sai lệch.
- `region_errors.csv`: trạng thái/lý do, sai lệch median/max theo reference và ảnh camera.
- `roi_independent_support.csv`, `verification.json`: bằng chứng của 43 ROI.
- `reference_exclusion_mask.png`, `aligned_target_exclusion_mask.png`: trắng = không được dùng.
- `V01_comparison.jpg` … `V09_comparison.jpg`: vùng kiểm chứng; phần loại trừ được làm tối.
- `BAO_CAO_KIEM_CHUNG.md`: kết luận và giới hạn.

Các cột `unverified_candidate_*` chỉ là matching đề xuất, không phải sai lệch căn chỉnh được xác nhận. Không đọc các số này như bằng chứng H sai. Sai số 0 px tại bốn lỗ không được dùng xác nhận 43 ROI.

Chạy lại offline với bốn cặp đã lưu, không mở cửa sổ và không sửa điểm:

```powershell
python src/align_pcb_manual_points.py --verify-only
```

Lệnh này tạo thư mục export mới mỗi lần. Không chạy camera hoặc GUI chính.

Bấm **Tính H / xem overlay** sau khi có đủ cặp. Bước fit dùng OpenCV `findHomography()` + RANSAC, ngưỡng reprojection **5 px ảnh mới**, seed 42. SIFT không tham gia fit H; chỉ dùng trong bước kiểm chứng độc lập. Tâm lỗ phải được người dùng chọn vùng và xác nhận như trên.

43 ROI được chiếu từ reference sang ảnh mới bằng H. Khung cam luôn có nghĩa **chưa xác nhận**, không phải BRIDGE. Khung ra ngoài ảnh có màu đỏ. Bảng hiển thị INLIER/LOẠI và sai số reprojection từng cặp. Kết quả cũ bị xóa ngay khi sửa điểm, phải tính lại trước khi xuất.

Công cụ kiểm tra phân bố điểm, hull, sai số và leave-one-out khi có ít nhất năm inlier. Bốn điểm có thể fit chính xác dù chọn sai; không có điểm dư để kiểm chứng. Với sáu điểm, RANSAC vẫn có thể chọn tập sai nếu nhiều tương ứng sai. Sai số nhỏ tại các điểm đã chọn **không chứng minh** hai pad trong từng ROI đã khớp.

Guard tại điểm fit chỉ hỗ trợ chẩn đoán, không tự cấp quyền kiểm tra PCB. ROI chưa đủ bằng chứng độc lập là `UNCONFIRMED`; ROI có hình học không hợp lệ là `REJECTED_GEOMETRY`. Chỉ bộ kiểm chứng độc lập đủ điều kiện mới có `INDEPENDENT_GEOMETRY_CONFIRMED`. Không có nhãn OK/BRIDGE hoặc đánh giá mô hình nào được chạy.

## Xuất và dừng

Bấm **Xuất kết quả và đóng** sau khi đã xem overlay. Nếu H có cảnh báo nhưng còn tính được, vẫn cho xuất chẩn đoán và ghi đầy đủ cảnh báo; không xác nhận các ROI đó. Sau thông báo đường dẫn, công cụ **đóng để dừng**, không chạy bước tiếp theo.

Mỗi lần xuất tạo thư mục mới `exports/export_<timestamp_uuid>/`, gồm:

- `overlay_43_roi_target.png`, `overlay_preview.jpg`: ảnh camera có 43 ROI và điểm đã chọn.
- `point_correspondences.jpg`: hai ảnh với đường nối cặp; xanh=inlier, đỏ=điểm bị RANSAC loại.
- `point_errors.csv`, `homography_report.json`: tọa độ, sai số xuôi (px ảnh mới), ngược (px reference), leave-one-out và danh sách outlier.
- `point_selection_evidence.json`: vị trí nhấp, tâm fit, các thông số bằng chứng và trạng thái xác nhận người dùng. Các điểm cũ được ghi nhận là thủ công.
- `rois_transformed.json`: polygon và tâm pad đã chiếu trên ảnh mới, kích thước crop gốc giữ nguyên, ma trận từ ảnh mới về crop gốc; **không thay JSON ROI gốc**.
- `reference_and_warped.jpg`, `target_warped_to_reference.png`: đối chiếu reference với ảnh mới warp về reference.
- `BAO_CAO_CAN_CHINH.md`, `preservation_check.json`: kết luận chẩn đoán và SHA-256 nguồn.

ROI ngoài vùng hull của điểm chọn có thông tin khoảng ngoại suy trong JSON. Đó là vùng cần xem kỹ. Với margin chỉ 2 px ở ROI_032/033, cần kiểm tra cả hai biên pad, không chỉ tâm.

Muốn tạo phiên điểm mới, giữ phiên cũ:

```powershell
python src/align_pcb_manual_points.py --new
```

Hoặc mở phiên cụ thể bằng `--session <đường dẫn phiên>`. Không mở hai công cụ cùng một phiên; chương trình có khóa phiên để bảo vệ dữ liệu điểm.

## Kiểm thử

```powershell
python -m unittest discover -s src -p test_pcb_manual_correspondence.py -v
python -m unittest discover -s src -p test_manual_hole_snap.py -v
python -m unittest discover -s src -p test_manual_independent_verification.py -v
```

Điểm giả và ảnh overlay giả trong kiểm thử chỉ ở thư mục tạm; không được ghi vào phiên người dùng hoặc dữ liệu huấn luyện.
