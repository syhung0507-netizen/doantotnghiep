# Thử nghiệm MobileNetV3-Small PCB v2

Chạy riêng, không khởi động camera hoặc PyQt:

```powershell
python src/train_mobilenet_v3_experiment.py
```

Mặc định dùng bộ `mobilenet_v3_small_20261102_202113_737505_384313e1`, seed 42,
30 epoch tối đa, batch 16, early stopping patience 8. CPU dùng 4 thread;
CUDA được chọn tự động nếu có. Chọn rõ CPU bằng `--device cpu`.

Ví dụ thay đổi tham số cho một đợt chạy mới:

```powershell
python src/train_mobilenet_v3_experiment.py --epochs 30 --seed 42 --batch-size 16 --device cpu
```

Mỗi lần tạo thư mục mới trong `results/mobilenet_v3_small_<timestamp>_<uuid>/`.
Trọng số ImageNet chính thức được cache ở `results/pretrained_weights/`.
Không sửa dữ liệu/CSV nhãn, camera hoặc giao diện hiện có.

## Phương pháp

- Torchvision MobileNetV3-Small với `IMAGENET1K_V1`, thay linear cuối thành
  2 đầu ra: OK=0, BRIDGE=1. Fine-tune toàn bộ mạng.
- AdamW: backbone lr 1e-5, classifier lr 1e-3, weight decay 1e-3.
- Weighted CrossEntropy, class weight tính **chỉ từ Train** theo N/(2*n_class).
  Không resample Test hoặc thay đổi nhãn để cân bằng.
- Train: lật ngang xác suất 0,5; brightness/contrast jitter ±15%.
  Không random crop/resize/rotation làm mất hai mối hàn.
- Validation/Test: ToTensor, chuẩn hóa mean/std đã ghi trong dataset config;
  không augmentation, không center-crop lần nữa.
- Theo dõi loss có trọng số, accuracy và macro F1 qua từng epoch.
  Loss epoch được tổng hợp theo tổng trọng số mẫu, không lấy trung bình
  không trọng số của các loss batch.
- Chọn checkpoint bằng Validation macro F1; nếu bằng nhau chọn loss thấp hơn.
  Test chỉ được đánh giá sau khi tải lại best checkpoint, dùng argmax cố định.
- Seed cho Python/NumPy/PyTorch, DataLoader generator/worker, bật deterministic
  algorithms và tắt cuDNN benchmark. Môi trường được ghi lại. Không hứa bitwise
  giống nhau khi đổi phiên bản thư viện hoặc CPU/GPU.

## Kết quả được lưu

`best_model.pt` chứa state_dict, optimizer, class mapping, chuẩn hóa, epoch,
cấu hình và validation metrics. Không phải mô hình đã tích hợp camera.

`history.csv/json`, `learning_curves.png`, `metrics.json`,
`test_confusion_matrix.csv/png`, `test_predictions.csv`, `REPORT.md`,
`run_config.json` và `dataset_provenance.json` ghi lịch sử và truy vết.

Confusion Matrix có **hàng là nhãn thật, cột là dự đoán**, thứ tự OK, BRIDGE.
Precision/Recall/F1 tính riêng từng lớp; chia cho 0 trả 0 và được ghi rõ.

Đánh giá overfitting dựa trên khoảng cách clean Train–Validation của checkpoint
tốt nhất và xu hướng train loss giảm trong khi val loss tăng. Không tự huấn
luyện lại sau khi xem Test để cải thiện điểm Test.

Train chỉ có 6 BRIDGE, Validation/Test mỗi tập có 5 BRIDGE. Các tập tách theo
ảnh nguồn, nhưng chưa xác nhận độc lập PCB/lỗi vật lý. Chụp lại cùng một lỗi
có thể làm kết quả lạc quan. Đây là thử nghiệm thăm dò, cần thêm các PCB/lỗi
độc lập trước khi kết luận về khả năng tổng quát.

Kiểm thử:

```powershell
python -m unittest discover -s src -p test_mobilenet_experiment.py -v
```
