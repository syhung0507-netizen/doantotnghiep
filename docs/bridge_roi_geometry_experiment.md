# Thử nghiệm geometry 43 ROI — chỉ offline

Các file `pcb_bridge_roi_geometry_experiment.py` và
`evaluate_bridge_roi_geometry_experiment.py` tạo một nhánh riêng; GUI không
import chúng. Bốn tâm được xác nhận tạo H toàn cục; không dùng SIFT 45% làm
veto; kiểm tra đủ 43 ROI bằng ngữ cảnh PCB masked và độ bao pad trước model.

Lượt thử trên 17 ảnh: 15 có đủ bốn tâm, **0 có đủ 43 ROI được xác nhận**;
MobileNet không chạy. Bộ kiểm tra local còn quá bảo thủ và chưa hiệu chuẩn
trên nhãn vị trí; không triển khai hoặc coi vùng đỏ là lỗi cầu hàn.

Chạy từ `C:\doantotnghiep`, dùng thư mục kết quả chưa tồn tại:

```powershell
python src/evaluate_bridge_roi_geometry_experiment.py --output results/bridge_roi_geometry_rerun_01
```

Kiểm thử gate:

```powershell
python src/test_bridge_roi_geometry_experiment.py
```

Báo cáo hiện tại:
`results/bridge_roi_geometry_experiment_20261117_180244_122910_bcf48b57/BAO_CAO_ROI_GEOMETRY.md`.

Không thay reference, 43 ROI, checkpoint, preprocessing, nhãn hoặc dữ liệu cũ.
Kết quả chính thức ở `evaluation_final/`. Chỉ cắt trong bộ nhớ nếu cần kiểm
tra coverage hoặc nếu đủ gate để inference; không tạo bộ crop huấn luyện.
