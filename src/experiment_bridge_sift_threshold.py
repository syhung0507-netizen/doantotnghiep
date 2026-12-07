"""Compare the existing bridge SIFT gate at 45% and 30% on recent saved captures."""
import csv
import hashlib
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pcb_mobilenet_inspection import AlignmentVerificationError, InspectionError, PcbMobileNetInspector
from mobilenet_bridge_inference import MobileNetBridgePredictor


ROOT = Path(__file__).resolve().parents[1]
CAMERA = ROOT/'results/mobilenet_camera_inspection'
RATIO_CONDITION = 'support_fraction_below_0.45'
REASONS = {
    'no_descriptors': 'không có descriptor SIFT',
    'supported_matches_below_12': 'dưới 12 điểm hỗ trợ',
    'support_fraction_below_0.30': 'tỷ lệ dưới 30%',
    RATIO_CONDITION: 'tỷ lệ dưới 45%',
    'median_supported_error_above_12px': 'sai lệch trung vị trên 12 px',
}


class RatioExperiment(PcbMobileNetInspector):
    min_fraction = .45

    def verify_alignment(self, aligned):
        if self.min_fraction == .45:
            return super().verify_alignment(aligned)
        try:
            metrics = super().verify_alignment(aligned)
        except AlignmentVerificationError as error:
            metrics = error.metrics
        thresholds = metrics['thresholds']
        if thresholds != dict(min_supported_matches=12, min_support_fraction=.45,
                              max_supported_distance_px=20, max_median_supported_error_px=12):
            raise ValueError('Các điều kiện xác nhận gốc đã thay đổi.')
        failed = [condition for condition in metrics['failed_conditions'] if condition != RATIO_CONDITION]
        if metrics['support_fraction'] < self.min_fraction:
            failed.append('support_fraction_below_0.30')
        metrics = {**metrics, 'thresholds': {**thresholds, 'min_support_fraction': self.min_fraction},
                   'passed': not failed, 'failed_conditions': failed}
        if failed:
            raise AlignmentVerificationError(
                'Xác nhận căn chỉnh thất bại: '+', '.join(REASONS.get(x, x) for x in failed), metrics)
        return metrics


class CountedPredictor:
    def __init__(self):
        self.predictor = MobileNetBridgePredictor()
        self.metadata = self.predictor.metadata
        self.submitted = 0

    def predict(self, crops):
        self.submitted += len(crops)
        return self.predictor.predict(crops)


def read(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def latest_sources():
    candidates = []
    for folder in CAMERA.iterdir():
        if not folder.is_dir() or not (folder/'report.json').is_file():
            continue
        old = read(folder/'report.json')
        if not old.get('source_path') or not old.get('snapshot'):
            continue
        source = Path(old['source_path']).resolve()
        if source.parent != folder.resolve() or source.suffix.lower() != '.bmp' or not source.is_file():
            raise ValueError(f'Báo cáo không khớp ảnh BMP nguồn: {folder.name}')
        stamp = datetime.fromisoformat(old['snapshot']['snapshot_at'])
        candidates.append((stamp, source, old))
    candidates.sort(key=lambda row: (row[0], row[1].name), reverse=True)
    selected = candidates[:5]
    if len(selected) != 5 or len({item[1] for item in selected}) != 5:
        raise ValueError('Thiếu 5 ảnh chụp gốc riêng biệt.')
    for _, source, old in selected:
        raw = source.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        snapshot = old['snapshot']
        if (image is None or image.shape != (snapshot['height'], snapshot['width'])
                or image.dtype != np.uint8 or sha(image.tobytes()) != snapshot['pixel_bytes_sha256']):
            raise ValueError(f'Ảnh không khớp frame đã chụp: {source.name}')
    return selected


def run_one(inspector, counter, source, old, output, threshold):
    output.mkdir(parents=True)
    inspector.min_fraction = threshold
    counter.submitted = 0
    cv2.setRNGSeed(42)
    try:
        inspector.inspect(source, output, snapshot_metadata=old['snapshot'])
    except InspectionError:
        pass
    report = read(output/'report.json')
    metrics = report.get('alignment_verification', {})
    counts = report['counts'] or {}
    failed = metrics.get('failed_conditions', [])
    reason = ', '.join(REASONS.get(x, x) for x in failed) or report.get('error', '')
    overlay = output/'roi_predictions.png'
    if report['success'] and (counter.submitted != 43 or report['executed_roi_count'] != 43 or not overlay.is_file()):
        raise ValueError(f'Kết quả không đủ 43 ROI: {output}')
    return dict(image=source.name, threshold=threshold, alignment_passed=metrics.get('passed', False),
                inspection_success=report['success'], stage=report.get('stage', 'complete'),
                matches=metrics.get('matches'), supported=metrics.get('supported_matches'),
                fraction=metrics.get('support_fraction'), median_px=metrics.get('median_supported_error_px'),
                roi_submitted=counter.submitted, roi_completed=report['executed_roi_count'],
                ok=counts.get('OK'), bridge=counts.get('BRIDGE'), reason=reason,
                report=output/'report.json', overlay=overlay if overlay.is_file() else '')


def report_markdown(out, rows):
    lines = ['# So sánh ngưỡng xác nhận SIFT 45% và 30%', '',
             'Đánh giá offline trên 5 frame camera gần nhất theo timestamp trong metadata. Cả hai lượt dùng '
             'cùng bộ tìm 4 lỗ, homography, ảnh chuẩn, 43 ROI và checkpoint MobileNet. Giữ ít nhất 12 điểm hỗ trợ, '
             'khoảng cách hỗ trợ tối đa 20 px và sai lệch trung vị tối đa 12 px. GUI mặc định kiểm tra 25 cặp.',
             '', '| Ngưỡng | Qua căn chỉnh | Từ chối căn chỉnh | ROI gửi MobileNet | Kiểm tra hoàn tất |',
             '|---|---:|---:|---:|---:|']
    for rate in (.45, .30):
        subset = [r for r in rows if r['threshold'] == rate]
        passed = sum(r['alignment_passed'] for r in subset)
        lines.append(f'| {rate:.0%} | {passed}/5 | {5-passed}/5 | {sum(r["roi_submitted"] for r in subset)} | '
                     f'{sum(r["inspection_success"] for r in subset)}/5 |')
        reasons = Counter(r['reason'] for r in subset if not r['alignment_passed'])
        if reasons and not any(reasons.values()):
            raise ValueError('Thiếu lý do từ chối.')
    lines += ['', '| Ảnh | Ngưỡng | Điểm hỗ trợ | Tỷ lệ | Trung vị (px) | ROI gửi | Kết quả |',
              '|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        fraction = '—' if r['fraction'] is None else f"{r['fraction']:.2%}"
        median = '—' if r['median_px'] is None else f"{r['median_px']:.2f}"
        decision = r['reason']
        if r['inspection_success']:
            overlay = r['overlay'].relative_to(out).as_posix()
            decision = f"{r['ok']} OK, {r['bridge']} BRIDGE. [Overlay 43 ROI]({overlay})"
        lines.append(f'| {r["image"]} | {r["threshold"]:.0%} | {r["supported"]}/{r["matches"]} | '
                     f'{fraction} | {median} | {r["roi_submitted"]} | {decision} |')
    lines += ['', 'Các nhãn OK/BRIDGE là dự đoán. Việc vượt ngưỡng thấp hơn chưa xác nhận tính chính xác '
              'của các khung ROI hoặc nhãn lỗi trên ảnh đó.']
    (out/'BAO_CAO_SO_SANH.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    cv2.setNumThreads(4)
    logging.getLogger('pcb_mobilenet_inspection').setLevel(logging.ERROR)
    sources = latest_sources()
    counter = CountedPredictor()
    inspector = RatioExperiment(predictor=counter, scope='all_pairs')
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    out = ROOT/'results'/f'bridge_sift_45_vs_30_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir()
    rows = []
    for _, source, old in sources:
        checksum = sha(source.read_bytes())
        for threshold in (.45, .30):
            row = run_one(inspector, counter, source, old, out/f'sift_{int(threshold*100)}'/source.stem, threshold)
            print(row['image'], row['threshold'], row['alignment_passed'], row['roi_submitted'], row['reason'], flush=True)
            rows.append(row)
        if sha(source.read_bytes()) != checksum:
            raise ValueError('Ảnh nguồn thay đổi giữa hai lượt.')
    with (out/'comparison.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report_markdown(out, rows)
    print(out, flush=True)


if __name__ == '__main__':
    main()
