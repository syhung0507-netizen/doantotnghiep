# Công cụ gán nhãn thiếu thiếc

**Phiên bản mới nhất:** hỗ trợ thử loại vùng tem và xác nhận theo vùng, giữ ngưỡng
45%. Ảnh có tem vẫn bị từ chối; 34 crop không tem được tái sử dụng tại đúng đường
dẫn cũ. Có thể gán nhãn chúng trong batch `PARTIAL_READY`, với cảnh báo ảnh bị chặn:

```powershell
python src/label_insufficient_solder.py --batch datasets/pcb_insufficient_solder_v1/batch_20261116_171232_404709_85a50b8f
```

Báo cáo mới nhất:
`results/insufficient_solder_occlusion_review_20261116_170750_048710_b6f10682/BAO_CAO_TEM_VA_GAN_NHAN.md`.
Các mô tả batch chưa mở được bên dưới là lịch sử trước bản cập nhật này.

**Cập nhật căn chỉnh:** công cụ hiện dùng đúng pipeline bốn lỗ vít và xác nhận
SIFT của camera, sau đó đổi về hệ tọa độ 34 ROI cũ. Ảnh không tem đã xuất được
34 crop; ảnh có tem vẫn bị bộ xác nhận camera từ chối nên batch chưa READY.
Xem báo cáo mới:
`results/insufficient_solder_alignment_fix_20261116_165614_487130_95206ba1/SO_SANH_CAN_CHINH.md`.
Phần mô tả SIFT trực tiếp và lần chạy 0 crop bên dưới là lịch sử trước lần sửa này.

Script riêng: `src/label_insufficient_solder.py`. Không sửa công cụ cầu hàn,
GUI camera, MobileNet hoặc checkpoint.

## Đầu vào và ROI

Chỉ tìm chính xác hai tên BMP trong `results/mobilenet_camera_inspection`:

- `PCB_20261116_163527_203566.bmp`
- `PCB_20261116_163405_719480.bmp`

Nếu thiếu hoặc có nhiều file cùng tên, chương trình báo lỗi, không chọn ảnh khác.

Bộ ROI sử dụng:
`results/individual_solder_rois/PCB_20261024_103452_281760/20261027_100914_705301/individual_rois.json`.
Đây là 34 ROI đơn, ID 1–34, hiển thị `ROI_01`–`ROI_34`, gắn với ảnh tham chiếu
`results/pcb_outline/PCB_20261024_103452_281760/20261027_000457_321453/07_board_aligned.png`
2258×2258. Bản lưu lúc `100854_762526` có cùng tọa độ ROI. Không dùng 43 pair ROI.

## Chuẩn bị và mở lại

Tại `C:\doantotnghiep`, chuẩn bị một batch mới:

```powershell
python src/label_insufficient_solder.py --prepare
```

Lệnh này gọi trực tiếp `features` và `align` trong `build_ok_v2_aligned_crops.py`;
giữ nguyên SIFT, CLAHE, Lowe ratio, RANSAC và điều kiện xác nhận. SIFT homography
xử lý cả hướng xoay; không áp dụng phép co giãn thủ công lên tọa độ ROI.
Chỉ xuất crop nếu cả hai ảnh đạt điều kiện và đủ 34 vùng hợp lệ mỗi ảnh.
Không giảm ngưỡng nếu căn chỉnh thất bại.

Khi có batch `READY`, mở công cụ:

```powershell
python src/label_insufficient_solder.py
```

Mặc định mở batch `READY` mới nhất trong nhánh thiếu thiếc. Có thể chỉ định chính xác:

```powershell
python src/label_insufficient_solder.py --batch datasets/pcb_insufficient_solder_v1/<batch>
```

- `1`: OK — đủ thiếc.
- `2`: INSUFFICIENT_SOLDER — thiếu thiếc.
- `3`: UNCERTAIN — chưa xác định.
- Phím trái/phải hoặc nút trước/tiếp theo: xem lại; bấm nhãn khác để sửa.
- Con lăn: zoom; kéo ảnh: pan; `F`: vừa khung.
- Không tự chuyển ảnh khi chọn nhãn; nhãn đang lưu và thống kê hiện trên cửa sổ.
- Mỗi lựa chọn ghi CSV nguyên tử, giữ bản sao CSV trước đó; khóa chống hai phiên ghi
  đồng thời và từ chối nếu CSV bị chỉnh bên ngoài hoặc checksum crop không khớp.
- Mở lại kiểm tra manifest, checksum ảnh nguồn/reference/ROI và crop; tiếp tục ở mẫu
  chưa gán đầu tiên. Không tự gán bất kỳ nhãn nào.

## Đường dẫn đầu ra khi chuẩn bị thành công

Trong batch mới `datasets/pcb_insufficient_solder_v1/batch_<thời gian>_<id>/`:

- `crops/<tên ảnh>/ROI_01.png` … `ROI_34.png`: crop không vẽ chú thích.
- `aligned/<tên ảnh>.png`: ảnh đã căn chỉnh.
- `aligned/<tên ảnh>_contact_sheet.png`: tổng hợp 34 crop.
- `manifest.json`: đường dẫn, ID và checksum.
- `annotations/labels.csv`: nhãn ban đầu trống, chỉ cập nhật bởi thao tác người dùng.
- `annotations/backups/`: phiên bản CSV trước mỗi lần lưu.
- `preparation_report.json`: thông tin căn chỉnh và kiểm tra bảo toàn.

## Tình trạng hai ảnh hiện tại

Lần chạy thật đã dừng đúng tại điều kiện xác nhận SIFT:

| Ảnh | Inlier | Tỷ lệ | Phủ đặc trưng | Kết quả |
| --- | ---: | ---: | ---: | --- |
| 163527_203566 | 26 | 0.338 | 0.369 | Không đạt tối thiểu 60 inlier |
| 163405_719480 | 17 | 0.258 | 0.256 | Không đạt tối thiểu 60 inlier |

Batch báo lỗi:
`datasets/pcb_insufficient_solder_v1/batch_20261116_164626_493404_91f03dc8/`.
Chỉ có báo cáo; **0 crop, chưa tạo CSV nhãn**. Công cụ không cho mở batch này
để tránh gán nhãn sai vị trí. Cần giải quyết/xác minh căn chỉnh với hệ tọa độ tham
chiếu 34 ROI trước khi tạo bộ dữ liệu thực tế. Không tự thay ROI hoặc ảnh tham chiếu.

Kiểm tra bổ sung chỉ đọc cho thấy outline cũ bị từ chối vì nhiều biên cạnh tranh;
phương án bốn lỗ vít với ảnh xoay 180° vẫn không qua bộ xác nhận ORB cũ.
Hai ảnh đặt ngược hướng với reference và khác ánh sáng rõ rệt, nhưng chưa đủ bằng
chứng để quy lỗi hoàn toàn cho ánh sáng. Các ngưỡng cũ không bị sửa.

Kiểm tra GUI offscreen bằng dữ liệu thử tạm, tách khỏi dataset: khởi tạo, phím
1/2/3, điều hướng, sửa nhãn, lưu/đọc lại, thống kê và từ chối crop sai checksum đều
đạt. Dữ liệu thử đã được dọn sau kiểm tra, không dùng thay hai ảnh thật.
Kết quả: `results/insufficient_solder_labeler_verification_20261116/verification.json`.
