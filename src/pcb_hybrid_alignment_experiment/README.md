# PCB Hybrid Alignment (offline)

Từ `C:\doantotnghiep`:

```powershell
python src/pcb_hybrid_alignment_experiment/evaluate_hybrid.py
```

Mặc định dùng đúng 29 BMP camera ngày 07/12/2026 từ audit của thí nghiệm bốn lỗ.
Mỗi lần chạy tạo thư mục mới trong `results/pcb_hybrid_alignment_experiment`.

- A: bốn tâm vòng lỗ đã xác nhận; bốn thứ tự quay.
- B: nhiều giả thuyết biên PCB, fit đường thẳng TLS và giao điểm; không lấy jig làm PCB mặc định.
- C: kiểm tra chéo và DLT có trọng số trên bốn lỗ + bốn góc, không RANSAC.
- D: khởi tạo hình học kết hợp, ECC gradient toàn PCB, kiểm chứng ở vùng không dùng fit và L298N.

Vùng fit ECC và vùng xác minh tách theo lưới không gian, tránh pad, vòng lỗ và chữ.
Các đường mạch lớn dùng kiểm tra profile pháp tuyến; vị trí dọc đường thẳng không
được coi như một điểm 2D đã xác nhận. Các ROI vẫn cần kiểm chứng gradient 2D phân bố.

Không snap góc ảnh về hướng cố định. Bốn ghép chu kỳ xử lý thứ tự điểm khi xoay;
đường thẳng và tâm lỗ giữ góc liên tục. Một ảnh có probe 0/90/180/270/23 độ trong RAM,
tách khỏi thống kê 29 ảnh. Có thể bỏ probe bằng `--skip-rotation-probe`.
`--limit 2 --skip-rotation-probe` chỉ kiểm tra triển khai trên tập nhỏ.

Không có nhãn tâm pad thật cho toàn bộ ảnh. PASS là đạt kiểm chứng tự động;
FAIL/UNCERTAIN không phải kết luận PCB có lỗi. Không chạy MobileNet/EfficientNet.
Không sửa GUI, reference, ROI, dataset hoặc checkpoint. Các API SIFT/findHomography
bị chặn để tránh gọi nhầm; chỉ DLT SVD/getPerspectiveTransform/ECC được dùng.
