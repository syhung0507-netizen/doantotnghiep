# Thử nghiệm bốn lỗ vít với reference mới

Chạy từ `C:\doantotnghiep`:

```powershell
python src/pcb_four_hole_reference_experiment/evaluate.py --date 2026-12-07
```

Chương trình dùng danh sách camera đã xác minh của lần đánh giá SIFT gần nhất,
lọc theo thời điểm chụp trong metadata. Mỗi lần chạy tạo một thư mục mới dưới
`results/pcb_four_hole_reference_experiment/`.

Detector lỗ hiện có xác nhận tâm bằng vòng khuyên hoặc ellipse biên trong ổn định.
Homography được tính trực tiếp bằng `getPerspectiveTransform` từ bốn cặp tâm.
Thử bốn thứ tự ghép theo chu kỳ để xử lý PCB quay; kiểm tra hướng và nội dung
bằng đối chiếu gradient ngoài vùng chân hàn và lỗ vít. Không dùng SIFT,
`findHomography`, RANSAC hoặc inlier để quyết định nhánh mới.

Các phép chuyển hệ tọa độ reference được đọc nguyên trạng từ báo cáo đã lưu.
Chúng phục vụ giữ đúng bộ 25 ROI hiện tại và bộ 34 ROI thiếu thiếc cũ, không được
ước lượng lại trong thí nghiệm. Bộ 34 khác bộ 32 ROI đang sử dụng trong GUI.

`PASS` nghĩa là vượt kiểm tra tự động; chưa chứng nhận tâm pad bằng ground truth
thủ công. `UNCERTAIN` không được coi là PCB sạch. Sai số fit bốn điểm gần 0
không phải bằng chứng căn chỉnh nội dung chính xác. Sai lệch với phép H SIFT
đã lưu cũng không phải sai số tuyệt đối.

Không chạy classifier, không mở camera hoặc GUI và không ghi vào dữ liệu gốc.
