# Thử nghiệm bỏ hoàn toàn structure mask

Chạy tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_no_structure.py
```

Mỗi lượt tạo thư mục `results/scratch_no_structure_<timestamp>_<uuid>` mới. Không sửa thuật toán gốc, dataset, annotation, nhánh MobileNet hoặc GUI.

## Không có structure mask ở đâu?

`NoStructureMaskDetector` không có thuộc tính `structure_mask`. Nó không tạo biên Canny/hợp biên/giãn biên trong calibration, không đọc mask cấu trúc đã lưu, không tạo mask toàn-zero để thay thế và không dùng loại cấu trúc trong tính nhiễu hoặc phát hiện.

Vẫn giữ **ROI không gian giới hạn PCB**, ROI giới hạn đặc trưng SIFT, vùng bão hòa và các ảnh nhị phân tín hiệu/kết quả. Những đối tượng này không phải structure mask: chúng không phân loại đường mạch/chữ/mối hàn thành vùng cấm. Alignment và bước tìm lỗ có thể dùng biên để xác định vị trí lỗ như cũ; biên này không dùng để chặn pixel phát hiện xước.

Giữ các template thống kê nền sạch, normal-ridge và đối chiếu profile vì đây là những bước khác được yêu cầu giữ nguyên. Không đồng nhất bỏ mask với bỏ toàn bộ đối chiếu nền sạch.

## Phần thay đổi

Calibration chỉ tạo median ảnh sạch, q90 ridge, ROI PCB và sigma nhiễu. Không tạo cấu trúc biên.

Hàm `detect()` được sao chép từ bản gốc với đúng hai thay đổi: vùng hợp lệ không còn giao với phủ định structure mask; kết quả không còn trường structure mask. Có kiểm tra mã nguồn và lưu diff để bảo đảm phần còn lại không bị chỉnh sửa.

Tính sigma dùng cùng residual high-pass, MAD ×1,4826, sàn tương phản và hệ số nhiễu. **Miền lấy mẫu là toàn ROI PCB**, vì không được loại pixel theo cấu trúc. Do đó số sigma và các ngưỡng thích nghi theo ảnh có thể khác đối chứng. Không thay tham số cố định hoặc dò ngưỡng theo GT; ghi sigma đối chứng và sigma mới trong CSV. Đây là hệ quả của loại structure mask ở mọi bước, không phải phép thử cố định mọi giá trị thích nghi của bản còn mask.

Giữ các ngưỡng chiều dài, rộng, tỷ lệ, hình dạng, hỗ trợ, normal-profile, SIFT, preprocessing và loại trùng. Bộ đối chiếu profile hình dạng 0,90/50% cũng được áp dụng như đối chứng gần nhất.

## Đánh giá

Chỉ đánh giá 66 ảnh có alignment thành công từ baseline: tám SCRATCH và 58 NO_SCRATCH, gồm 71 polyline. Loại 11 ảnh thất bại và 25 polyline trong nhóm thất bại; không dùng nhánh dự phòng.

Mốc tham chiếu trực tiếp là kết quả giữ mask của `scratch_local_mask_20261110_222402_795876_21018863`, bằng phiên bản fixed-mask + clean-profile do lượt đó không mở được pixel nào. Dùng kết quả đối chứng đã lưu; **không chạy detector có structure mask trong chương trình thí nghiệm**. Chỉ tái dựng mask dự đoán (ảnh kết quả phát hiện, không phải mask cấu trúc) để đối chiếu cùng tọa độ. Kiểm tra độ phủ đối chứng tái lập chính xác trên 71 nét.

GT chỉ dùng sau dự đoán: lấy mẫu cách 2 pixel gốc, dung sai 12 pixel gốc, mỗi nét đạt khi phủ ≥50%. Báo riêng độ phủ trung bình, có trọng số chiều dài, số nét tăng/giảm, số mảnh gần GT và số ứng viên sai trên ảnh sạch. Không gọi mọi ứng viên trên SCRATCH là phát hiện đúng.

## Output và kiểm tra

- `summary.json`, `per_image.csv`, `polyline_coverage.csv`: số liệu trước/sau.
- `comparisons/`: 66 ảnh GT xanh, đối chứng đỏ và bản không structure mask đỏ. Tiêu đề renderer dùng chung có thể là `BASELINE`/`AFTER CLEAN PROFILE`; nội dung cột cuối là kết quả không structure mask sau **cùng** profile filter.
- `predictions/`, `rejections/`, `candidate_profiles/`: tọa độ gốc và lý do lọc.
- `detect_source_delta.diff`: đúng hai thay đổi của hàm detect.
- `code_snapshot/`, `config.json`, `integrity_check.json`: mã nguồn/tham số/bảo toàn dữ liệu.

Ba kiểm thử tại `src/test_pcb_scratch_no_structure.py` kiểm tra diff hàm detect, calibration không tạo biên cấu trúc và phát hiện không cần thuộc tính structure mask nhưng vẫn giữ ROI PCB. Chưa tích hợp GUI. Đọc báo cáo kết quả từng lượt trước khi cân nhắc sử dụng; tập này là tập phát triển đã được xem, chưa phải Test mù độc lập theo PCB vật lý.
