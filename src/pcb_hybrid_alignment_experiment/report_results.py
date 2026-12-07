"""Tables and plots for saved hybrid experiment results; no estimator calls."""
from collections import Counter
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(out):
    out=Path(out)
    with (out/'per_image.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    methods=list(dict.fromkeys(r['method'] for r in rows));summaries=[]
    for method in methods:
        group=[r for r in rows if r['method']==method];counts=Counter(r['status'] for r in group)
        good=[r for r in group if r['status']=='PASS']
        summary=dict(method=method,images=len(group),PASS=counts['PASS'],FAIL=counts['FAIL'],UNCERTAIN=counts['UNCERTAIN'])
        for column in ('seconds','context_median_px','trace_median_px','trace_max_px','far_trace_support',
                       'roi_delta_max_vs_old_holes_camera_px'):
            subset=group if column=='seconds' else good
            v=[float(r[column]) for r in subset if r.get(column)]
            summary[column+'_median']=float(np.median(v)) if v else None
        summaries.append(summary)
    with (out/'summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    labels=methods+['SIFT GUI (saved)','Four holes (saved)','L298 ECC (saved)']
    passes=[s['PASS'] for s in summaries]+[9,13,8]
    uncertain=[s['UNCERTAIN'] for s in summaries]+[0,1,0]
    fail=[s['FAIL'] for s in summaries]+[20,15,21]
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(labels))
    ax.bar(x,passes,label='PASS',color='#33944b');ax.bar(x,uncertain,bottom=passes,label='UNCERTAIN',color='#e2b34f')
    ax.bar(x,fail,bottom=np.array(passes)+uncertain,label='Not accepted / FAIL',color='#bd6060')
    ax.set_xticks(x,labels,rotation=20,ha='right');ax.set_ylabel('Images');ax.set_ylim(0,30);ax.legend()
    ax.set_title('29 original camera images; historical pipelines have different checks')
    fig.tight_layout();fig.savefig(out/'pass_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].bar(methods,[s['seconds_median'] or 0 for s in summaries]);axes[0].set_ylabel('Median seconds / image')
    axes[1].bar(methods,[s['trace_median_px_median'] or 0 for s in summaries]);axes[1].set_ylabel('Median trace shift on PASS (reference px)')
    for ax in axes:ax.tick_params(axis='x',rotation=20)
    axes[1].set_title('No PASS: bar at zero is missing evidence, NOT zero error')
    fig.tight_layout();fig.savefig(out/'timing_and_trace_error.png',dpi=160);plt.close(fig)
    lines=['# PCB Hybrid Alignment — 29 ảnh ngày 07/12/2026','',
        'Bốn phương pháp dùng cùng ảnh camera gốc và đúng 25 ROI cầu hàn + 34 ROI thiếu thiếc cũ. '
        'Không chạy classifier, không gọi SIFT hoặc RANSAC. Không thay GUI, dataset, reference hoặc checkpoint.', '',
        '| Phương pháp | PASS | FAIL | UNCERTAIN | Thời gian median (s) | Median lệch đường mạch trên PASS (px chuẩn) |',
        '|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f'| {s["method"]} | {s["PASS"]} | {s["FAIL"]} | {s["UNCERTAIN"]} | '
                     f'{s["seconds_median"]:.3f} | {s["trace_median_px_median"]} |')
    lines+=['','Kết quả đã lưu: SIFT GUI 9/29, bốn lỗ cũ 13/29, L298 ECC 8/29. '
        'Các pipeline cũ có điều kiện kiểm chứng khác nhau; không diễn giải số PASS là độ chính xác có ground truth.', '',
        '## Cách xử lý','',
        '- A: detector bốn tâm có xác nhận vòng/ellipse hiện có; thử bốn thứ tự ghép theo chu kỳ. '
        'H fit đúng bốn tâm bằng getPerspectiveTransform.',
        '- B: phân đoạn silhouette chỉ tạo vùng tìm kiếm. Giữ nhiều biên đường thẳng có fit TLS ổn định, '
        'tránh mặc định contour tối lớn nhất là PCB (có thể là jig). H fit bốn giao điểm biên. '
        'B trên camera không sử dụng tâm lỗ.',
        '- Reference: dò biên trên BMP gốc đã tạo ảnh chuẩn; crop vuông chỉ là seed tìm kiếm. '
        'Dùng độ hở vòng lỗ đã biết trên reference để loại biên jig; không sửa tọa độ reference/ROI.',
        '- C: yêu cầu đủ cả hai loại đặc trưng; kiểm tra chéo tâm lỗ/biên ≤20 px chuẩn. '
        'Fit DLT có trọng số trên 8 cặp điểm, sigma lỗ 3 px, góc biên 6 px; không loại outlier theo RANSAC.',
        '- D: khởi tạo từ phép kết hợp có kiểm tra chéo 20 px và phủ ROI hợp lệ, chưa bắt buộc '
        'đạt sai số cuối 8/12 px. ECC gradient toàn PCB với hai khởi tạo gần nhau; '
        'chỉ fit 9 ô even/even trong lưới 6×6, loại chữ, chân hàn, vòng lỗ. '
        '27 ô còn lại dùng xác minh; sau tinh chỉnh vẫn kiểm tra sai số lỗ/biên 8/12 px và L298N.', '',
        '## Điều kiện xác nhận và giới hạn','',
        'Cả bốn phương pháp phải xác định hướng duy nhất, H/tứ giác hợp lệ, phủ đủ 59 ROI, '
        'có gradient hỗ trợ phân bố quanh toàn bộ ROI và đủ đường mạch xa chữ. '
        'Không tìm được hướng hoặc hình học đáng tin cậy: FAIL. '
        'UNCERTAIN chỉ dùng khi hướng đã có bằng chứng nhưng thiếu xác nhận ở ROI/đường mạch/chữ; không chạy phân loại.', '',
        'Tâm/góc tham gia fit không phải bằng chứng độc lập. '
        'Sai lệch ROI trong CSV là bất đồng phép chiếu với phương pháp bốn lỗ cũ, không phải sai số tâm pad thật. '
        'Các mũi tên trên overlay biểu thị độ dịch pháp tuyến của profile đường mạch. '
        'Không diễn giải đường thẳng là điểm 2D có vị trí dọc đường xác định duy nhất. '
        'Đường mạch màu xanh là các đoạn lớn chọn từ reference, không phải mask đường mạch do người dùng gán nhãn.', '',
        'Ngưỡng nằm trong config.json và boundary.py. Chúng được ghi trước đánh giá đủ tập, '
        'không nới để tăng PASS. Margin định hướng 0,09, ngưỡng gradient 0,55, median 12 px '
        'và khoảng hỗ trợ ROI 350 px kế thừa các bộ kiểm chứng trước; '
        'các ngưỡng biên/fit mới là heuristic thí nghiệm, chưa hiệu chuẩn bằng tâm pad thủ công.', '',
        'Thời gian mỗi phương pháp tính phần trích xuất đặc trưng cần dùng, estimator và validator; '
        'các phần trích xuất được chia sẻ khi chạy nhưng được tính lại vào cột mỗi phương pháp. '
        'Không tính ghi ảnh. Không dùng thời gian lịch sử để so sánh trực tiếp.', '',
        '## Nguyên nhân chưa được chấp nhận','']
    for method in methods:
        lines+=['',f'### {method}','']
        for reason,n in Counter(r['reason'] for r in rows if r['method']==method and r['status']!='PASS').items():
            lines.append(f'- {n}: {reason}')
    probe=out/'rotation_probe.csv'
    if probe.exists():
        with probe.open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        lines+=['','## Kiểm tra xoay bổ sung','',
            'Một ảnh được tạo biến thể trong RAM ở 0°, 90°, 180°, 270°, 23°; không đưa vào dataset hoặc số lượng 29. '
            'Không giả định thứ tự điểm theo hướng camera. Góc bất kỳ được xử lý bằng hình học liên tục, '
            'không snap về góc vuông. Sai số chu kỳ chỉ là tính nhất quán với bản 0°, không phải ground truth.', '',
            '| Góc tạo (°) | Phương pháp | Trạng thái | Lệch chu kỳ ROI tối đa (px chuẩn) |','|---:|---|---|---:|']
        for r in rr:lines.append(f'| {r["angle_clockwise"]} | {r["method"]} | {r["status"]} | {r["roi_cycle_max_reference_px"]} |')
    lines+=['','## Kết luận','',
        'Không chọn phương pháp chỉ theo số PASS. Cần ưu tiên ROI còn đủ pad/khoảng trống, '
        'độ dịch đường mạch tại góc và xa chữ, sự nhất quán khi xoay và số hồi quy. '
        'Chưa có ground truth pad cho 29 ảnh nên không thể khẳng định phương pháp có độ chính xác tuyệt đối tốt nhất. '
        'Những ca PASS vẫn cần duyệt overlay tại các ROI hẹp trước khi đề xuất tích hợp.', '',
        '[CSV từng ảnh](per_image.csv) · [Thống kê](summary.csv) · [ROI](per_roi.csv) · '
        '[Biểu đồ PASS](pass_comparison.png) · [Thời gian và sai lệch](timing_and_trace_error.png) · '
        '[Tọa độ chuẩn và đoạn mạch](reference.json) · [Cấu hình](config.json)', '',
        'Mỗi ảnh có four_methods.jpg và thư mục A/B/C/D chứa overlay.jpg, report.json, '
        'trace_measurements.csv (nếu có đủ ứng viên tương ứng).','']
    (out/'BAO_CAO.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summaries,flush=True)
