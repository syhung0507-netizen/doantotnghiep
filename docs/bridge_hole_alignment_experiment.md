# Bộ xác nhận tâm lỗ cầu hàn: chưa triển khai vào GUI

`src/pcb_bridge_hole_alignment.py` là bản thử nghiệm độc lập. GUI và service
hiện tại không import file này. Nhánh xước V2 và bộ căn chỉnh dùng chung cũ
không bị sửa.

Bản cập nhật cho phép xác nhận tâm từ biên trong ổn định, không bắt buộc nhìn
thấy đủ hai biên vòng khuyên. Nhánh cặp vòng cũ được giữ nguyên để bảo toàn các
trường hợp đã tốt. Nhánh biên trong yêu cầu ít nhất 3 mức xám khác nhau, ellipse
gần trọn vòng, sai số fit nhỏ, tâm và hai bán trục ổn định; có chuyển sáng từ
lòng lỗ tối ra vùng sáng bên ngoài. Không dùng tâm Hough chưa xác nhận.

Kết quả trên 14 ảnh cũ: 12 ảnh đủ bốn tâm, 10 ảnh qua cả xác nhận SIFT; chín ảnh
đã đạt ở bản cặp vòng giữ nguyên pixel. Khôi phục tâm cho 3/5 ảnh hồi quy, nhưng
hai trong số đó còn vượt median sai lệch 12 px. Hai ảnh còn lại thiếu biên trong
đủ ổn định nên bị chặn trước homography.

Ảnh lỗi `PCB_20261117_163213_860755.bmp` vẫn đạt 31,33% so với yêu cầu 45%.
Giữ nguyên mọi ngưỡng SIFT, reference, ROI và checkpoint. Chưa tích hợp GUI.

Kiểm thử mã:

```powershell
python src/test_pcb_bridge_hole_alignment.py
```

Báo cáo hiện tại:
`results/bridge_inner_boundary_fix_20261117_171447_957005_79330e00/BAO_CAO_BIEN_TRONG.md`.

Báo cáo trước cập nhật (giữ nguyên):
`results/bridge_hole_fix_20261117_164951_912765_43350b11/BAO_CAO_SUA_TAM_LO.md`.

Giữ nguyên reference, 43 ROI, ngưỡng SIFT và checkpoint. Không xuất crop hoặc
kết luận PCB đạt nếu chưa đủ bốn tâm hợp lệ và chưa qua xác nhận nội dung.
