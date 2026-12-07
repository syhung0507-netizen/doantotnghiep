# Bộ lọc ứng viên xước — thử nghiệm độc lập

Chạy tại `C:\doantotnghiep`:

```powershell
python src/evaluate_pcb_scratch_candidate_filter.py
```

Chương trình tạo thư mục `results/scratch_object_filter_<timestamp>_<uuid>` mới, không ghi đè bản trước hoặc thay dữ liệu/GUI/MobileNet.

## Phạm vi kiểm soát

Dùng nguyên **229 ứng viên đã lưu sau các bộ lọc của bản không structure mask** `scratch_no_structure_20261110_224210_640032_79101ebd`: 168 ứng viên trên NO_SCRATCH, 61 trên SCRATCH. Không sinh lại đường, không thay tọa độ, độ rộng hoặc các sigma đã lưu. Đây là post-filter, chỉ có thể bỏ bớt ứng viên; không tăng độ phủ bằng cách vẽ thêm đoạn.

Cùng 66 ảnh alignment thành công: 58 NO_SCRATCH và tám SCRATCH với 71 polyline. So sánh ba phía: kết quả có mask đã lưu, không mask đã lưu và không mask + lọc mới. Tọa độ/transform dùng nguyên bản không mask. Mỗi phía được chấm lại cùng dung sai 12 px gốc và tiêu chí phủ ≥50%; các số liệu đối chứng phải tái lập chính xác.

Annotation/nhãn chỉ dùng sau khi quyết định lọc. Hàm lọc chỉ nhận ảnh, nền sạch, vị trí lỗ, ứng viên và sigma. Không có ngoại lệ theo ID, ROI hoặc nhãn, không có bản đồ cấm vùng mạch/chữ/mối hàn.

## Các bằng chứng lọc

### Hình học và liên tục

Đo lại **chiều dài polyline thật** thay cho ước lượng diện tích/độ rộng của component; yêu cầu dài ≥60 px chuẩn hóa và dài/rộng ≥12, cùng các giá trị đã có. Độ rộng không bị siết thêm.

Đo hỗ trợ ridge hai phía dọc đường với ngưỡng max(3, 4 sigma) đã có. Chỉ coi hỗ trợ quá rời rạc nếu tỷ lệ dưới 40% **và** không có run đủ 17 px sau khi nối khoảng trống tối đa 9 px. Không tự nối hoặc vẽ thêm đường trong output; việc nối chỉ phục vụ đo tính liên tục.

### Cung lỗ vít

Vị trí gần lỗ **không đủ để loại**. Đoạn phải đồng thời:

- Có bán kính 35–140 px chuẩn hóa quanh một tâm lỗ được tìm tin cậy.
- Sai số bán kính RMS ≤max(3 px, 5% bán kính).
- Ít nhất 85% tiếp tuyến vuông góc bán kính trong dung sai 15° và phủ góc ≥15°.
- Trên ảnh thực, có cạnh vòng quanh cùng bán kính: khảo sát 72 tia; ít nhất 60% tia có cạnh đủ tương phản trong dải quanh bán kính ứng viên, ít nhất 80% tia còn trong ảnh.

Các kích thước là giả thuyết ban đầu theo hình học lỗ của PCB hiện có, không phải tham số sản xuất. Không tìm được tâm lỗ thì bỏ qua bộ lọc vòng, không tự suy ra tâm từ nền jig. Vết thẳng gần lỗ không bị loại bằng điều kiện vị trí.

### Biên mạch/cạnh cấu trúc cố định

Lấy profile rộng gồm chín điểm theo pháp tuyến, so với median nền sạch của đúng mốc. Thử năm dịch chuyển −8/−4/0/+4/+8 px chuẩn hóa. Fit gain/offset bằng hai vai ngoài, để tâm đường không chi phối phép fit.

Chỉ xem là biên nền giải thích được khi hai phía có bước tương phản đủ mạnh, cùng cực tính, tương quan hình dạng vai ≥0,90 và gain trong 0,25–4. Sau fit, phần tâm không còn residual mới lớn hơn max(3, 4 sigma residual), với sigma residual lấy theo truyền nhiễu `sqrt(sigma_query² + gain²*sigma_clean²)`.

Yêu cầu **≥80% chiều dài** được giải thích và một run liên tục ít nhất 60 px (cho đứt ngắn tối đa 9 px). Do đó một số giao điểm với mạch không tự làm vết xước bị loại. Một vệt mới gần/song song biên vẫn được giữ nếu tín hiệu tâm không được nền sạch giải thích. Bộ lọc không biết “đó là mạch” theo ngữ nghĩa; nó kiểm tra bằng chứng biên cố định, nên vẫn có thể nhận nhầm/vẫn cần đo mất GT.

Các giá trị mới về đồng tâm, độ khớp và tỷ lệ giải thích được cố định trước đánh giá. Không dò theo 71 nét GT để đạt số lượng mong muốn. Một ứng viên có thể phạm nhiều điều kiện; số lý do không nhất thiết bằng số đối tượng bị loại.

## Đầu ra và giới hạn

`comparisons/` gồm GT xanh / có mask đỏ / không mask đỏ / sau lọc đỏ. `candidate_decisions.csv` và `decisions/` lưu hình học, bằng chứng vòng, profile và lý do từng ứng viên. `polyline_coverage.csv` lưu độ phủ ba phía; `per_image.csv`, `summary.json`, `config.json`, `code_snapshot/`, `integrity_check.json` phục vụ đối chiếu.

Các đối chứng trong `src/test_pcb_scratch_candidate_filter.py` kiểm tra vòng thật so với đường thẳng gần lỗ, biên sạch cố định, vệt mới cắt mạch, vệt mới gần song song biên và khoảng đứt ngắn/dài. Đó là kiểm thử chức năng tổng hợp, không thay thế đánh giá trên 66 ảnh thật.

## Phiên bản V2: quyết định dựa trên bằng chứng cấu trúc

Lượt V1 `scratch_object_filter_20261110_231711_492587_c149c6f4` được giữ nguyên. Nó giảm ứng viên sai 168→136 nhưng loại bốn mảnh gần GT do đo lại chiều dài/tỷ lệ của các đoạn con. Một đoạn ngắn có thể thuộc vết dài bị chia bởi mạch; do đó phép cắt hình học độc lập không phù hợp ở post-filter này.

V2 tạo riêng tại `src/pcb_scratch_candidate_filter_v2.py` và `src/evaluate_pcb_scratch_candidate_filter_v2.py`. Tất cả số đo/tiêu chí cấu trúc giữ nguyên, **chỉ cho phép loại bằng bằng chứng cung vòng hoặc biên nền giải thích được**. Hình học và độ liên tục vẫn được ghi như chẩn đoán, không tự loại đoạn đã qua bộ sinh ứng viên chỉ vì ngắn/rời rạc. Không có ngoại lệ theo ID hoặc nhãn. Đây là điều chỉnh chính sách sau đánh giá V1, phải công bố là quá trình phát triển trên cùng tập dữ liệu, không phải Test mù.

Chạy V2:

```powershell
python src/evaluate_pcb_scratch_candidate_filter_v2.py
```

Mỗi lượt tạo `results/scratch_object_filter_v2_<timestamp>_<uuid>` riêng. V1 và nguồn ứng viên không bị sửa hoặc ghi đè. Các đối chứng bổ sung trong `src/test_pcb_scratch_candidate_filter_v2.py` kiểm tra giữ mảnh mới ngắn, giữ xước cắt/song song biên và tiếp tục loại cung vòng có bằng chứng.

Vẫn có nguy cơ loại vết thật rất sát/đồng tâm lỗ hoặc vết có profile gần cấu trúc nền. Hình học không xác minh được vật liệu của sợi/bụi dài. Tập này đã được dùng phát triển, chưa là Test mù độc lập theo PCB vật lý. Đọc báo cáo từng lượt trước khi cân nhắc sử dụng; chưa tích hợp GUI.
