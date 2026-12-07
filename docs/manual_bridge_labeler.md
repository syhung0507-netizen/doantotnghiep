# Công cụ gán nhãn thủ công cho crop PCB v2

Đây là ứng dụng PyQt5 độc lập, không import camera, SDK HIKROBOT, mô hình
hoặc chương trình kiểm tra PCB.

## Vị trí dữ liệu

Ảnh chỉ được đọc từ:

```text
datasets/pcb_pairs_v2/crops/BRIDGE_candidates/
  bridge_candidates_20261030_203735_941265_121dd8ab/
    PCB_20261030_201703_566991/ROI_001.png ... ROI_043.png
    PCB_20261030_202700_960093/ROI_001.png ... ROI_043.png
    PCB_20261030_202755_778761/ROI_001.png ... ROI_043.png
```

Tổng 129 ảnh. Nhãn được lưu riêng, ổn định qua các lần mở:

```text
datasets/pcb_pairs_v2/annotations/manual_labels/
  bridge_candidates_20261030_203735_941265_121dd8ab/labels.csv
```

## Chạy

Tại `C:\doantotnghiep`:

```powershell
python src/label_bridge_candidates.py
```

Lệnh mặc định trên tiếp tục bộ **129 crop cũ**, đọc đúng CSV đã gán trước đó.
Để gán nhãn bộ **172 crop mới**:

```powershell
python src/label_bridge_candidates.py --batch new
```

Bộ mới đọc ảnh từ
`datasets/pcb_pairs_v2/crops/BRIDGE_candidates/bridge_candidates_20261103_003845_616264_b57bb797/`
và tự lưu riêng vào
`datasets/pcb_pairs_v2/annotations/manual_labels/bridge_candidates_20261103_003845_616264_b57bb797/labels.csv`.
Mở lại bằng cùng lệnh `--batch new` để tiếp tục. CSV của bộ cũ không bị đổi.
Chọn rõ bộ cũ bằng `--batch old`. Tham số `--images <thư mục>` vẫn được hỗ
trợ để mở các bộ khác; không dùng cùng lúc với `--batch`.

Ứng dụng hiển thị tên PCB, ROI, số thứ tự, độ phân giải và đường dẫn ảnh.
Ảnh tự vừa khung, giữ tỷ lệ. Cuộn chuột hoặc bấm +/− để phóng to/thu nhỏ;
kéo ảnh để di chuyển; nhấn F để vừa khung.

- Chọn **OK** hoặc nhấn **1**: không có cầu hàn trong cặp đang xem.
- Chọn **BRIDGE** hoặc nhấn **2**: có cầu hàn nối hai mối hàn.
- Chọn **UNCERTAIN** hoặc nhấn **3**: chưa thể kết luận chắc chắn.
- Dùng **Ảnh trước / Ảnh tiếp theo** hoặc phím mũi tên trái/phải.

Lưu ngay sau mỗi lựa chọn; không tự gán nhãn hoặc tự chuyển ảnh. Có thể
quay lại và chọn nhãn khác để sửa. Mở lại sẽ đọc CSV và bắt đầu từ ảnh chưa
gán nhãn đầu tiên; nếu đã gán hết sẽ mở từ ảnh đầu để kiểm tra/sửa.
Chuyển ảnh hoặc đóng cửa sổ không tự gán nhãn cho ảnh đang xem.

CSV có mã mẫu duy nhất theo PCB + ROI, đường dẫn, SHA-256, nhãn và thời
điểm gán nhãn theo giờ Việt Nam. Ban đầu 129 dòng đều có nhãn trống.
UNCERTAIN chỉ là kết quả duyệt; công cụ chưa xuất tập huấn luyện.

## Bảo toàn dữ liệu

Không di chuyển, đổi tên, chỉnh sửa hoặc ghi đè ảnh. CSV nhãn là file duy
nhất được cập nhật. Mỗi phiên sửa CSV cũ có bản sao trong `backups/`.
Ghi CSV qua file tạm và thay thế nguyên tử; nếu ghi thất bại, nhãn cũ được
giữ và giao diện thông báo lỗi. Hai phiên ứng dụng không được cùng ghi một
CSV. Nếu file CSV bị sửa từ bên ngoài, công cụ yêu cầu mở lại thay vì ghi
đè bản sửa đó. Nên đóng CSV trong Excel trước khi chọn nhãn trên ứng dụng.

Các manifest, nhãn OK và contact sheet cũ không bị thay đổi. Không tự
đồng bộ nhãn từ tên thư mục hoặc từ các cảnh báo chất lượng trước đó.

Kiểm tra khởi tạo CSV mà không mở cửa sổ:

```powershell
python src/label_bridge_candidates.py --init-only
```

Kiểm thử bằng ảnh tạm, không gán nhãn dữ liệu thật:

```powershell
python -m unittest discover -s src -p test_manual_crop_labeler.py -v
```
