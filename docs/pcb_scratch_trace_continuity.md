# Nhánh thử nghiệm tính liên tục đường mạch

Chạy từ `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_trace_continuity.py
```

Lệnh tạo thư mục mới trong `results/scratch_trace_continuity_<timestamp>_<uuid>`. Không kết nối camera hoặc mở GUI. Không thay thế nhánh V2, tham chiếu đường mạch hay MobileNet.

## Thiết kế

- Template median sạch đã tồn tại cung cấp **hình học thiết kế**: bề mặt mạch, skeleton, hướng và chiều rộng, vị trí khe, các vùng via/pad/lỗ bình thường. Đây là mô hình từ ảnh, không phải CAD/Gerber đã được xác minh.
- Chiều rộng ước lượng bằng hai lần distance transform tại skeleton. Hướng lấy từ structure tensor; chỉ dùng skeleton có coherence ≥0,4 và rộng6–120pixel canonical. Hướng/chiều rộng được truyền từ skeleton đáng tin ra phần bề mặt bên trong. Không xem halo biên là tâm mạch.
- Ảnh kiểm tra được chuẩn hóa bằng hàm cũ. Đo tín hiệu ở giữa và hai bên theo hướng dọc mạch, với các flank ở ±max(12,0,75w) và ±max(24,1,5w). Phải có mạch thiết kế liên tục, thay đổi chiều rộng≤35%, tương phản mạch đủ ở cả hai phía và sai lệch giữa đoạn cùng chiều so với cả trước/sau.
- Không tính ảnh kiểm tra trừ ảnh sạch. Dấu hiệu cục bộ trên chính ảnh kiểm tra mới quyết định gián đoạn; template là điều kiện hình học để không xem khe thiết kế có sẵn là mất mạch mới.
- Ứng viên đường dài/mảnh lấy bằng skeleton/LSD từ ridge sáng hoặc tối trên ảnh kiểm tra. Thêm Hough trên các điểm gián đoạn có ridge để nối crossing rời rạc. Giới hạn khoảng cách neo bằng chiều rộng mạch tối đa120; vẫn phải có bằng chứng ridge thực sự ≥60% chiều dài, khoảng mất bằng chứng lớn nhất≤17. Việc nối neo không tự tạo đoạn xước ở vùng ảnh không hỗ trợ.
- Chỉ giữ ứng viên có góc với mạch≥30°, ít nhất12 mẫu được dấu hiệu gián đoạn hỗ trợ và tỷ lệ≥12% trong dung sai4pixel canonical. Các giới hạn dài≥60, rộng≤10, dài/rộng≥12 lấy từ bộ sinh hình học có sẵn. Không dùng annotation để chọn điểm hay thay ngưỡng từng ảnh.

Các tham số là giả thuyết kỹ thuật cho thử nghiệm phát triển; chưa phải tham số xác nhận trên tập độc lập và không được diễn giải thành mm khi chưa hiệu chuẩn.

## Loại chữ và cấu trúc bình thường

Phần chữ L298N, OUT hai bên và ký hiệu nguồn được xác định bằng box của **thiết kế PCB này**, không dùng nhãn vị trí xước. Loại cả box cộng biên bảo vệ để không coi đường mạch bị chữ che là đứt mạch. Ngoài ra, các nét sáng nhỏ gọn trên template được loại bảo thủ như vùng có thể là in/logo/ký hiệu. Đây không phải OCR hay thuật toán nhận dạng logo tổng quát. Không bảo đảm loại đúng logo tối hoặc logo chưa thấy.

Các cavity tròn trên template được xem là vùng via/pad/lỗ bình thường và loại cùng biên lân cận. Không đo đốm nhỏ trên ảnh kiểm tra để gán nhãn bụi; không có bộ lọc bụi.

Các vùng bị loại là **không đánh giá được bằng nhánh này**, không phải đã được kiểm tra sạch. Một vết xước thật qua chữ hoặc gần via cũng có thể bị loại; số annotation bị ảnh hưởng được ghi trong CSV và báo cáo. Chiều rộng/hướng gần giao điểm hoặc góc gấp có thể không đáng tin, nên nhánh này cũng có vùng không được mô hình hóa.

## Phạm vi đánh giá

Audit77ảnh gốc và annotation trước chạy. Dùng đúng66 ID đã căn chỉnh thành công của V2:8SCRATCH,58NO_SCRATCH,71polyline. Dùng lại cùng homography đã xác nhận, không nới ngưỡng SIFT.11ảnh alignment thất bại và25nét tương ứng không bị tính là ảnh sạch. Không thay annotation hay dataset.

Đo độ phủ với dung sai12pixel trên ảnh camera gốc; nét đạt khi ít nhất50% điểm GT nằm gần mask dự đoán, cùng hàm đánh giá V2. So sánh với V2, nhánh tham chiếu đầu và multitone hiện tại. Các ảnh cùng PCB không phải mẫu độc lập; đây là đánh giá lặp trên tập phát triển.

## Đầu ra

- `config.json`, `code_snapshot/`: cấu hình và mã thực sự đã chạy.
- `models/`: hình học bề mặt, skeleton, vùng chữ/via loại trừ, bản đồ chiều rộng; metadata nguồn template và checksum.
- `frames/`: ảnh căn chỉnh, điểm dấu hiệu gián đoạn và mask dự đoán.
- `predictions/`: đường ứng viên trong tọa độ camera gốc và canonical; `scratch_verdict` để trống.
- `decisions/`: lý do giữ/loại và tỷ lệ bằng chứng từng ứng viên.
- `comparisons/`, `contact_sheet.png`: vùng mạch/chữ/via, dấu hiệu gián đoạn, GT xanh/ứng viên đỏ và ứng viên bị loại xanh dương.
- `per_image.csv`, `polyline_coverage.csv`, `summary.json`, `BAO_CAO_LIEN_TUC_DUONG_MACH.md`: số liệu và so sánh.
- `integrity_check.json`: kiểm tra SHA-256 bảo toàn dữ liệu và mã/kết quả cũ sau chạy.

Kiểm tra điều khiển bằng ảnh tổng hợp:

```powershell
python src/test_pcb_scratch_trace_continuity.py
```

Nhánh chỉ tạo ứng viên. Không thấy gián đoạn không chứng minh không có xước, đặc biệt với xước dọc mạch, xước trên mặt đồng rộng, vết rất mờ hoặc vùng bị chữ che. Không tích hợp GUI khi chưa đánh giá được các giới hạn này.
