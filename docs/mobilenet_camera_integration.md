# Kiểm tra MobileNetV3-Small lần 2 trong giao diện gốc

## Các file của đợt tích hợp

Đã sửa:

- `src/test_2.py`: worker khởi tạo, worker kiểm tra, callback snapshot,
  khóa nút Chụp, hiển thị 43 nhãn, lỗi và chờ đóng cửa sổ.
- `src/mvs_capture.py`: thêm `FrameSnapshot`/`snapshot_frame`; giữ hàm
  `save_frame` và cơ chế SDK lưu ảnh hiện có.
- `src/test_reference_capture_qt.py`, `src/test_pyqt_bridge_test.py`:
  cập nhật kiểm thử cho default MobileNet và chế độ thu thập tường minh.
- `README.md`, `docs/pcb_ok_reference_capture.md`: cập nhật cách chạy.

Đã tạo:

- `src/mobilenet_bridge_inference.py`: predictor checkpoint lần 2.
- `src/pcb_mobilenet_inspection.py`: căn chỉnh, 43 ROI, suy luận và xuất kết quả.
- `src/test_mobilenet_bridge_inference.py`: 3 kiểm thử predictor/chuẩn hóa.
- `src/test_pcb_mobilenet_inspection.py`: 6 kiểm thử pipeline/điều kiện lỗi.
- `src/test_mobilenet_camera_qt.py`: 8 kiểm thử Qt/snapshot/vòng đời worker.
- `docs/mobilenet_camera_integration.md`: tài liệu này.

Tổng 36 kiểm thử phù hợp đã đạt (gồm 5 regression thu thập ảnh và 14 regression
thử nghiệm cũ), ba chế độ smoke-test đã đạt. Kiểm thử lại hai ảnh 20 MP qua
GUI gốc với checkpoint thật trả đủ 43 ROI và cùng một service được dùng lại.
Checksum 2.397 file dữ liệu/kết quả cũ không đổi trong lần kiểm tra phát lại;
hai checkpoint và toàn bộ provenance huấn luyện cũng được đối chiếu lại.

## Chạy chương trình

Tại `C:\doantotnghiep`, đóng cửa sổ phiên cũ rồi chạy:

```powershell
python src/test_2.py
```

`--inspect-pcb` là alias cho chế độ này. Bố cục, nút Chụp và các hàm
kết nối/lấy ảnh/live của camera được giữ lại. Các điều khiển 29 cặp cũ vẫn
ở vị trí cũ nhưng được bỏ chọn và khóa trong chế độ MobileNet; luồng mới
không gọi các bộ dò/tracking/thử nghiệm 29 cặp.

## Khởi động và thao tác

Một worker khởi tạo service, đọc JSON/reference, tính các mốc reference
và nạp checkpoint lần 2 đúng một lần trong mỗi phiên ứng dụng:

`results/mobilenet_v3_small_20261103_005558_369520_229ca4ee/best_model.pt`

Chờ thông báo MobileNet sẵn sàng, kết nối camera và bắt đầu xem. Nút Chụp
chỉ được bật khi có camera đang lấy ảnh, service sẵn sàng và không có tác
vụ kiểm tra khác. Thiếu checkpoint/ROI/reference sẽ báo lỗi và khóa Chụp,
không chuyển sang pipeline cũ.

Khi bấm Chụp, ngay trong callback Qt, chương trình khóa nút và sao chép
toàn bộ buffer cùng kích thước, kiểu pixel và frame number dưới `buf_lock`.
Frame được sao chép là **frame hoàn chỉnh mới nhất đã tới buffer khi xử lý
sự kiện bấm**. Đây không phải lệnh trigger tạo exposure mới đúng thời điểm
vật lý bấm chuột, và không thay đổi chế độ lấy ảnh camera hiện có.

Worker sau đó dùng SDK encoder hiện có để lưu từ bản sao riêng, không
đọc lại live buffer. OpenCV/PyTorch chỉ đọc đúng ảnh đã lưu đó. Metadata
ghi thời điểm snapshot, frame number và SHA-256 của pixel buffer để truy vết.
Camera vẫn cập nhật live độc lập. Dừng/ngắt camera bị chặn lúc SDK đang lưu;
sau khi lưu xong có thể dừng/ngắt, còn Chụp vẫn khóa đến khi kiểm tra kết thúc.

Đóng cửa sổ khi đang nạp mô hình/kiểm tra sẽ chờ worker hoàn tất trước khi
giải phóng camera/SDK. Không dùng terminate QThread.

## Xử lý và hiển thị

1. Căn chỉnh bằng bốn lỗ bắt vít và homography giống pipeline chuẩn bị dữ liệu.
2. Kiểm tra độc lập độ khớp/hướng PCB bằng SIFT trên vùng mạch/chữ in, loại
   các vùng mối hàn và vòng lỗ khỏi kiểm tra này. Sai số fit bốn mốc gần 0
   không tự được coi là bằng chứng căn chỉnh đúng. Ngưỡng kiểm tra là
   heuristic, không phải xác suất hiệu chuẩn; trường hợp không đủ chắc chắn
   được báo lỗi thay vì tiếp tục kết luận.
3. Cắt đúng 43 ROI từ
   `annotations/whole_board_20261030_111020_471332_0c4af20a/pair_rois.json`
   dưới `datasets/pcb_pairs_v2/`. Kiểm tra ID, ma trận/polygon, kích thước,
   vùng pixel nguồn hợp lệ >=99,9% cho từng crop.
4. Grayscale → RGB, letterbox 224×224 bilinear giữ tỷ lệ với đệm
   `(124,116,104)`, chia 255, chuẩn hóa mean `[.485,.456,.406]`,
   std `[.229,.224,.225]`. Không augmentation hoặc center crop.
5. Model `weights=None` + toàn bộ state_dict checkpoint, `eval()` và
   `inference_mode()`. Chạy CPU với batch tối đa 16; đầu ra argmax hai lớp
   OK=0, BRIDGE=1. Không tải ImageNet lần nữa và không huấn luyện.
6. Khung ảnh bên phải phủ ROI và nhãn: xanh OK, đỏ BRIDGE. Dòng kết quả
   hiện số OK/BRIDGE, đủ 43/43 cặp. Hover dòng kết quả/ảnh để xem danh sách
   từng ROI và P(BRIDGE); file PNG gốc giữ độ phân giải đầy đủ để xem kỹ.

Nếu thiếu mốc/ROI, sai hướng, crop thiếu pixel, lỗi suy luận hoặc lỗi ghi
kết quả: xóa trạng thái/ảnh kết quả cũ, báo chưa có kết luận; không hiển
thị PCB đạt. Khi thành công, kết quả chỉ nói về cầu hàn trong 43 ROI,
không chứng nhận các loại lỗi PCB khác.

## Nơi lưu

```text
results/mobilenet_camera_inspection/<timestamp_uuid>/
  PCB_<timestamp>.bmp
  pcb_aligned.png
  valid_pixel_mask.png
  crops/ROI_001.png ... ROI_043.png
  roi_predictions.png
  predictions.csv
  report.json
```

Các thư mục mỗi lần chạy được tạo độc quyền, không ghi đè. Khi lỗi có thể
chỉ có ảnh gốc và report lỗi. Không sửa nhãn/dataset/checkpoint hoặc các
thư mục kết quả huấn luyện.

## Thu thập dữ liệu vẫn dùng nút cũ

```powershell
python src/test_2.py --capture-ok
python src/test_2.py --capture-bridge
```

Chọn một lệnh mỗi lần. Hai cờ này chỉ thu thập ảnh vào thư mục nguồn như
trước, cũng dùng snapshot tại callback Chụp; không tự gán nhãn crop. Chạy
không cờ sẽ kiểm tra MobileNet, thay cho mặc định thu thập BRIDGE trước đây.

## Kiểm thử

```powershell
python -m unittest discover -s src -p test_mobilenet_bridge_inference.py -v
python -m unittest discover -s src -p test_pcb_mobilenet_inspection.py -v
python -m unittest discover -s src -p test_mobilenet_camera_qt.py -v
python -m unittest discover -s src -p test_reference_capture_qt.py -v
python src/test_2.py --smoke-test
```

Kiểm thử Qt mô phỏng buffer liên tục thay đổi để chứng minh frame không
bị tráo giữa click/lưu/kiểm tra, nút Chụp giữ khóa đến cuối, giao diện vẫn
phản hồi, mô hình chỉ khởi tạo một lần và lỗi không chạy pipeline 29 cặp.
Kiểm thử đầy đủ trên ảnh chụp sẵn dùng checkpoint thật và GUI gốc được
lưu ở `results/mobilenet_gui_replay_check_20261103_013113_420257/`.
Đây là phát lại byte ảnh qua buffer mô phỏng, **không phải chụp phần cứng
thật**. Chưa xác nhận tốc độ/live và một lần chụp thực tế trên MV-CE200-10GM
trong đợt triển khai này.
