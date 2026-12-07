"""Check saved four-hole alignments using local texture, without refitting them."""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from experiment_align_pcb_four_holes import ROOT, IMPORTANT_ROIS, load, read_bytes, roi_sheet, save_csv, save_image, save_json, sha


RUN = ROOT/'results/four_holes_only_20261201_192206_962854_28a1f9af'
CONTROL = 'PCB_20261116_162814_992638'
SCALE = .5
SEARCH = 24
PATCH = 19


def edges(gray):
    small = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 1)
    return np.clip(cv2.magnitude(cv2.Sobel(blur, cv2.CV_32F, 1, 0),
                                cv2.Sobel(blur, cv2.CV_32F, 0, 1)), 0, 180)


def prepare_patches(ref, pads, holes, rois):
    image = edges(ref)
    anchors = np.asarray(holes)*SCALE
    center = anchors.mean(0)
    keep = np.zeros(image.shape, np.uint8)
    keep[43:-43, 43:-43] = 1
    for pad in pads.values():
        cv2.circle(keep, tuple(np.rint(np.array(pad['center_xy'])*SCALE).astype(int)),
                   round((pad['radius_px']+12)*SCALE), 0, -1)
    for point in anchors:
        cv2.circle(keep, tuple(np.rint(point).astype(int)), 47, 0, -1)
    size = 2*PATCH+1
    features = []
    local = np.array([pads[p]['center_xy'] for r in rois for p in r['pad_ids']])*SCALE
    for y in range(56, image.shape[0]-56, 23):
        for x in range(56, image.shape[1]-56, 23):
            if min(np.linalg.norm(local-[x,y], axis=1)) > 155 and (x//23+y//23) % 2:
                continue
            template = image[y-PATCH:y+PATCH+1, x-PATCH:x+PATCH+1]
            mask = keep[y-PATCH:y+PATCH+1, x-PATCH:x+PATCH+1].copy()
            values = template[mask > 0]
            if len(values) < .75*size**2 or values.std() < 13:
                continue
            # Prefer distinctive corners and junctions over a single long straight edge.
            a = cv2.Sobel(template, cv2.CV_32F, 1, 0)[mask > 0]
            b = cv2.Sobel(template, cv2.CV_32F, 0, 1)[mask > 0]
            eigen = np.linalg.eigvalsh([[a@a, a@b], [a@b, b@b]])
            if eigen[0] < .10*eigen[1]:
                continue
            features.append(((x, y), template.copy(), mask))
    return features, center


def match_patches(gray, features, center):
    image = edges(gray)
    matches = []
    radius = PATCH+SEARCH
    for (x, y), template, mask in features:
        win = image[y-radius:y+radius+1, x-radius:x+radius+1]
        scores = cv2.matchTemplate(win, template, cv2.TM_CCOEFF_NORMED, mask=mask.copy())
        scores[~np.isfinite(scores)] = -1
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        if not (0 < u < 2*SEARCH and 0 < v < 2*SEARCH):
            continue
        scores[max(0, v-4):v+5, max(0, u-4):u+5] = -1
        if peak < .57 or peak-scores.max() < .065:
            continue
        quadrant = int(x >= center[0]) + 2*int(y >= center[1])
        matches.append(dict(x=x/SCALE, y=y/SCALE, dx=(u-SEARCH)/SCALE, dy=(v-SEARCH)/SCALE,
                            correlation=float(peak), quadrant=quadrant))
    return matches


def orientation_stats(matches):
    near = [r for r in matches if np.hypot(r['dx'], r['dy']) <= 27]
    return dict(support=len(near), quadrants=[sum(r['quadrant'] == i for r in near) for i in range(4)])


def assess_orientation(aligned, patches, center):
    normal = match_patches(aligned, patches, center)
    rotated = cv2.warpAffine(aligned, cv2.getRotationMatrix2D(tuple(map(float, center/SCALE)), 180, 1),
                             aligned.shape[::-1])
    upright = orientation_stats(normal)
    reverse = orientation_stats(match_patches(rotated, patches, center))

    def strong(a, b):
        return (a['support'] >= 12 and sum(v >= 2 for v in a['quadrants']) >= 3 and
                a['support'] >= 2*b['support'] + 6)

    status = ('UPRIGHT' if strong(upright, reverse) else
              'ROTATED_180' if strong(reverse, upright) else 'UNCERTAIN')
    return status, upright, reverse, normal


def pad_evidence(matches, point):
    nearby = [r for r in matches if np.hypot(r['x']-point[0], r['y']-point[1]) <= 290]
    if len(nearby) < 3:
        return None, len(nearby)
    offsets = np.asarray([(r['dx'], r['dy']) for r in nearby])
    middle = np.median(offsets, axis=0)
    keep = np.linalg.norm(offsets-middle, axis=1) <= 6
    if keep.sum() < 3 or keep.mean() < .65:
        return None, int(keep.sum())
    locations = np.asarray([(r['x'], r['y']) for r in nearby])[keep]
    if np.linalg.norm(np.ptp(locations, axis=0)) < 80:
        return None, int(keep.sum())
    return np.median(offsets[keep], axis=0), int(keep.sum())


def evaluate_rois(rois, pads, matches, orientation):
    results = []
    for roi in rois:
        poly = np.asarray(roi['polygon_xy'], np.float32)
        pair = []
        for pid in roi['pad_ids']:
            pad = pads[pid]
            center = np.asarray(pad['center_xy'], dtype=float)
            shift, n = pad_evidence(matches, center)
            estimated = center+shift if shift is not None else None
            margin = cv2.pointPolygonTest(poly, tuple(estimated), True) if estimated is not None else None
            reference_margin = cv2.pointPolygonTest(poly, tuple(center), True)
            pair.append(dict(pad=pid, matches=n, reference_center=center.tolist(),
                             estimated_center=estimated.tolist() if estimated is not None else None,
                             shift_px=float(np.linalg.norm(shift)) if shift is not None else None,
                             margin_px=margin, reference_margin_px=reference_margin))
        if orientation == 'ROTATED_180':
            status, reason = 'FAIL', 'rotated_180'
        elif orientation != 'UPRIGHT':
            status, reason = 'UNCERTAIN', 'orientation_unconfirmed'
        elif any(p['margin_px'] is not None and p['margin_px'] < -3 for p in pair):
            status, reason = 'FAIL', 'estimated_pad_center_outside_roi'
        elif any(p['margin_px'] is None for p in pair):
            status, reason = 'UNCERTAIN', 'insufficient_consistent_local_context'
        elif any(p['shift_px'] > 12 or p['margin_px'] < max(3, p['reference_margin_px'] - 12) for p in pair):
            status, reason = 'UNCERTAIN', 'local_shift_or_reduced_pad_margin'
        else:
            status, reason = 'PASS', 'both_estimated_centers_supported_inside_roi'
        results.append(dict(roi_id=roi['id'], status=status, reason=reason, pads=pair))
    return results


def render(aligned, rois, details):
    view = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    colors = {'PASS': (50, 220, 55), 'FAIL': (35, 35, 250), 'UNCERTAIN': (0, 190, 255)}
    for roi, entry in zip(rois, details, strict=True):
        xy = np.rint(roi['polygon_xy']).astype(np.int32)
        color = colors[entry['status']]
        cv2.polylines(view, [xy], True, color, 4, cv2.LINE_AA)
        cv2.putText(view, roi['id'][-3:], tuple(xy[0]-[0, 5]), 0, .8, color, 2, cv2.LINE_AA)
        for pad in entry['pads']:
            if pad['estimated_center'] is not None:
                point = tuple(np.rint(pad['estimated_center']).astype(int))
                cv2.drawMarker(view, point, color, cv2.MARKER_CROSS, 20, 2)
    return cv2.resize(view, (1320,1320), interpolation=cv2.INTER_AREA)


def inspect(folder, out, ref, rois, pads, patches, center, control=False):
    old = load(folder/'report.json')
    transform = old['registration']['source_to_reference_homography']
    # Aligned PNG is the existing warp. The saved transform and holes are copied to the report.
    image = read_bytes((folder/'aligned.png').read_bytes(), cv2.IMREAD_GRAYSCALE)
    if image.shape != ref.shape or not np.isfinite(transform).all() or len(old['holes']) != 4:
        raise ValueError(f'Invalid saved alignment: {folder}')
    orientation, upright, reversed_, matches = assess_orientation(image, patches, center)
    results = evaluate_rois(rois, pads, matches, orientation)
    counts = Counter(r['status'] for r in results)
    status = 'FAIL' if counts['FAIL'] else 'UNCERTAIN' if counts['UNCERTAIN'] else 'PASS'
    reasons = sorted({r['reason'] for r in results if r['status'] != 'PASS'})
    dest = out/('control_reversed' if control else 'captures')/folder.name
    dest.mkdir(parents=True)
    save_image(dest/'roi_overlay.jpg', render(image, rois, results))
    save_image(dest/'reference_vs_aligned.jpg', roi_sheet(ref, image, rois))
    row = dict(image=old['image'], status=status, orientation=orientation,
               normal_support=upright['support'], rotated_support=reversed_['support'],
               pass_rois=counts['PASS'], fail_rois=counts['FAIL'], uncertain_rois=counts['UNCERTAIN'],
               reason=';'.join(reasons) or 'all_priority_rois_supported')
    save_json(dest/'report.json', dict(**row, input_report=str(folder/'report.json'),
                                      homography=transform, holes=old['holes'], upright=upright,
                                      rotated=reversed_, matches=matches, rois=results))
    return row, results


def main():
    cv2.setNumThreads(4)
    cfg = load(RUN/'config.json')
    ref_config = Path(cfg['roi_file']).read_bytes()
    ref_bytes = Path(cfg['reference']).read_bytes()
    if sha(ref_config) != cfg['roi_sha256'] or sha(ref_bytes) != cfg['reference_sha256']:
        raise ValueError('Reference or ROI checksums differ from original run.')
    doc = json.loads(ref_config)
    ref = read_bytes(ref_bytes, cv2.IMREAD_GRAYSCALE)
    pads = {p['id']: p for p in doc['pads']}
    rois = [r for r in doc['rois'] if r['id'] in IMPORTANT_ROIS]
    patches, center = prepare_patches(ref, pads, cfg['reference_holes'], rois)
    with (RUN/'summary.csv').open(encoding='utf-8-sig', newline='') as f:
        accepted = [r for r in csv.DictReader(f) if r['success'] == 'True']
    if len(accepted) != 64 or len(rois) != 10 or not patches:
        raise ValueError('Expected 64 accepted images, 10 priority ROIs and usable reference patches.')
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    out = ROOT/'results'/f'four_hole_roi_verification_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir()
    print(out, flush=True)
    rows, region_rows = [], []
    for i, old in enumerate(accepted, 1):
        row, details = inspect(RUN/'captures'/Path(old['image']).stem, out, ref, rois, pads, patches, center)
        rows.append(row)
        for r in details:
            for pad in r['pads']:
                region_rows.append(dict(image=row['image'], roi_id=r['roi_id'], status=r['status'],
                                        reason=r['reason'], pad=pad['pad'], supporting_patches=pad['matches'],
                                        shift_px=pad['shift_px'], margin_px=pad['margin_px'],
                                        estimated_center=pad['estimated_center']))
        if i % 16 == 0:
            print(f'{i}/64', flush=True)
    control, _ = inspect(RUN/'captures'/CONTROL, out, ref, rois, pads, patches, center, control=True)
    save_csv(out/'summary.csv', rows)
    save_csv(out/'roi_checks.csv', region_rows)
    counts = Counter(r['status'] for r in rows)
    save_json(out/'summary.json', dict(counts=counts, source=str(RUN), reference_patches=len(patches),
                                      priority_rois=[r['id'] for r in rois], control=control))
    lines = ['# Kiểm tra vị trí ROI sau căn chỉnh bốn lỗ', '',
             f'Đọc nguyên ảnh đã warp, homography và bốn tâm lỗ của 64 ảnh. Dùng {len(patches)} mảng biên từ ảnh chuẩn. '
             'Điểm ảnh trong vùng quanh chân hàn và lỗ vít không tham gia tạo mảng đối chiếu. '
             'Không dùng SIFT hoặc fit lại homography.', '',
             'Kiểm tra hai giả thuyết chiều ảnh, hiện tại và xoay 180°. Chiều được hỗ trợ cần ít nhất 12 mảng khớp có độ dịch ≤27 px, '
             'ít nhất hai mảng ở mỗi phần trong tối thiểu ba phần PCB, và số mảng phải lớn hơn hoặc bằng 2 lần chiều kia cộng 6. '
             'Độ dịch từ các mảng khớp nhất quán quanh từng chân được dùng để ước tính tâm pad trên ảnh đã căn chỉnh.', '',
             '| PASS | FAIL | UNCERTAIN |', '|---:|---:|---:|',
             f'| {counts["PASS"]} | {counts["FAIL"]} | {counts["UNCERTAIN"]} |', '',
             'PASS yêu cầu đúng chiều và cả 10 ROI ưu tiên có tâm hai pad được hỗ trợ. '
             'FAIL khi có bằng chứng xoay ngược hoặc tâm ước tính ra ngoài ROI quá 3 px. '
             'UNCERTAIN khi thiếu đối chiếu địa phương, chiều chưa rõ, hoặc tâm ước tính dịch quá 12 px hay giảm biên an toàn.',
             '', 'Tâm pad là ước tính theo chi tiết lân cận. Vẫn cần xem ảnh để xác nhận pad thực, vùng phản sáng hoặc tem che. '
             'Bộ kiểm tra đánh giá 10 ROI ưu tiên, không xác nhận đủ cả 43 ROI.',
             '', f'Ảnh đặt ngược đã biết, nằm ngoài 64 ảnh, cho trạng thái {control["orientation"]} '
             f'với {control["normal_support"]} mảng ủng hộ chiều hiện tại và {control["rotated_support"]} cho chiều xoay 180°.',
             '', '| Ảnh | Kết quả | Chiều | Lý do |', '|---|---|---|---|']
    lines.extend(f'| {r["image"]} | {r["status"]} | {r["orientation"]} | {r["reason"]} |' for r in rows)
    (out/'BAO_CAO_KIEM_TRA_ROI.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(counts, control, flush=True)


if __name__ == '__main__':
    main()
