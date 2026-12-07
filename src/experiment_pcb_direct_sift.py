"""Offline comparison of direct SIFT registration against two PCB references."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from bridge_alignment_4holes_4pads import SIFT_BASELINE, camera_inventory, frame
from build_ok_v2_aligned_crops import ROI_FILE
from experiment_align_pcb_four_holes import ROOT, load, read_bytes, save_csv, save_image, save_json, sha
from pcb_mobilenet_inspection import SAME_COLUMN_ROI_IDS, SAME_ROW_ROI_IDS


NEW = ROOT/'datasets/pcb_pairs_v2/reference/experimental_20261201_205309_181425_7c131607/reference.json'
LIMITS = dict(lowe_ratio=.75, min_matches=24, min_inliers=24, min_inlier_ratio=.35,
              ransac_px=3., median_px=2., p90_px=3., min_hull_fraction=.16,
              min_axis_span=.45, min_quadrant=3, min_occupied_cells=6)
ROI_IDS = SAME_ROW_ROI_IDS | SAME_COLUMN_ROI_IDS


def bridge_rois(document):
    rois = [r for r in document['rois'] if r['id'] in ROI_IDS]
    if len(rois) != 25 or {r['id'] for r in rois} != ROI_IDS:
        raise ValueError('Cần đúng 25 ROI cầu hàn theo hàng ngang và cột dọc.')
    return rois


def points(matrix, coordinates):
    return cv2.perspectiveTransform(np.float64(coordinates).reshape(1, -1, 2), matrix)[0]


def corners(image):
    h, w = image.shape
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


class Features:
    def __init__(self, image, max_side, detector, clahe, is_reference=False):
        self.image = image
        h, w = image.shape
        scale = min(1., max_side / max(h, w))
        small = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        self.scale = np.diag([sw/w, sh/h, 1.])
        mask = None
        if is_reference:
            mask = np.zeros(small.shape, np.uint8)
            margin = round(.035*min(sh, sw))
            mask[margin:sh-margin, margin:sw-margin] = 255
        self.keys, self.descriptors = detector.detectAndCompute(clahe.apply(small), mask)


def ratio_matches(query, ref):
    if any(f.descriptors is None or len(f.descriptors) < 2 for f in (query, ref)):
        return [], 0
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def filtered(a, b):
        return [m for pair in matcher.knnMatch(a, b, k=2) if len(pair) == 2
                for m, n in [pair] if m.distance < LIMITS['lowe_ratio']*n.distance]
    forward = filtered(query.descriptors, ref.descriptors)
    reverse = {m.queryIdx: m.trainIdx for m in filtered(ref.descriptors, query.descriptors)}
    return [m for m in forward if reverse.get(m.trainIdx) == m.queryIdx], len(forward)


def distribution(inliers, width, height):
    uv = inliers/[width, height]
    spans = np.ptp(uv, axis=0)
    cells = np.clip(np.floor(uv*3).astype(int), 0, 2)
    grid = np.bincount(cells[:, 1]*3+cells[:, 0], minlength=9)
    bins = (uv[:, 0] >= .5).astype(int)+2*(uv[:, 1] >= .5)
    return dict(hull_fraction=float(cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))),
                span_xy=spans.tolist(), quadrants=np.bincount(bins, minlength=4).tolist(),
                grid_3x3=grid.reshape(3, 3).tolist(), occupied_cells=int(np.count_nonzero(grid)))


def projected_geometry(query, ref, H, reference_transfer):
    polygon = points(np.linalg.inv(H), corners(ref.image)).astype(np.float32)
    frame_area = query.image.size
    if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
        return 'UNKNOWN', None, 'Tứ giác PCB không hợp lệ.'
    area = cv2.contourArea(polygon, oriented=True)
    if not .02 <= area/frame_area <= (1.15 if reference_transfer else .9):
        return 'UNKNOWN', polygon.tolist(), 'Diện tích PCB không hợp lý hoặc phép chiếu bị lật gương.'
    inside, _ = cv2.intersectConvexConvex(polygon, corners(query.image).astype(np.float32))
    edges = np.linalg.norm(np.roll(polygon, -1, axis=0)-polygon, axis=1)
    if inside/area < (.88 if reference_transfer else .96) or edges.max()/edges.min() > 1.75:
        return 'UNKNOWN', polygon.tolist(), 'PCB ra ngoài ảnh hoặc tứ giác biến dạng lớn.'
    axis = (polygon[1]+polygon[2]-polygon[0]-polygon[3])/2
    angle = abs(float(np.degrees(np.arctan2(axis[1], axis[0]))))
    orientation = 'UPRIGHT' if angle <= 35 else 'ROTATED_180' if angle >= 145 else 'OTHER'
    return orientation, polygon.tolist(), ''


def register(query, ref, reference_transfer=False):
    matches, forward_count = ratio_matches(query, ref)
    report = dict(status='FAIL', reason='', orientation='UNKNOWN', query_keypoints=len(query.keys),
                  reference_keypoints=len(ref.keys), lowe_forward=forward_count, mutual_matches=len(matches),
                  inliers=0, inlier_ratio=0., median_px=None, p90_px=None,
                  hull_fraction=None, span_xy=[], quadrants=[], grid_3x3=[], occupied_cells=0)
    if len(matches) < LIMITS['min_matches']:
        report['reason'] = 'Thiếu cặp SIFT tương hỗ sau Lowe Ratio Test.'
        return report, None, matches, None
    a = np.float32([query.keys[m.queryIdx].pt for m in matches])
    b = np.float32([ref.keys[m.trainIdx].pt for m in matches])
    normalized, raw_mask = cv2.findHomography(a, b, cv2.RANSAC, LIMITS['ransac_px'],
                                             maxIters=5000, confidence=.999)
    if normalized is None or not np.isfinite(normalized).all() or abs(np.linalg.det(normalized)) < 1e-12:
        report['reason'] = 'RANSAC không tìm được homography hợp lệ.'
        return report, None, matches, None
    mask = raw_mask.ravel().astype(bool)
    H = np.linalg.inv(ref.scale) @ normalized @ query.scale
    n = int(mask.sum())
    report.update(inliers=n, inlier_ratio=n/len(matches))
    if n:
        errors = np.linalg.norm(points(normalized, a[mask])-b[mask], axis=1)
        rh, rw = ref.image.shape
        details = distribution(b[mask], rw*ref.scale[0, 0], rh*ref.scale[1, 1])
        report.update(details, median_px=float(np.median(errors)), p90_px=float(np.percentile(errors, 90)))
    if n < LIMITS['min_inliers'] or report['inlier_ratio'] < LIMITS['min_inlier_ratio']:
        report['reason'] = 'Thiếu inlier hoặc tỷ lệ inlier thấp.'
        return report, H, matches, mask
    orientation, polygon, error = projected_geometry(query, ref, H, reference_transfer)
    report.update(orientation=orientation, source_pcb_polygon=polygon)
    if error:
        report['reason'] = error
    elif (report['hull_fraction'] < LIMITS['min_hull_fraction'] or
          min(report['span_xy']) < LIMITS['min_axis_span'] or
          min(report['quadrants']) < LIMITS['min_quadrant'] or
          report['occupied_cells'] < LIMITS['min_occupied_cells']):
        report.update(status='UNCERTAIN', reason='Inlier phân bố chưa đủ trên PCB.')
    elif report['median_px'] > LIMITS['median_px'] or report['p90_px'] > LIMITS['p90_px']:
        report.update(status='UNCERTAIN', reason='Sai số chiếu inlier vượt giới hạn.')
    elif orientation == 'ROTATED_180':
        report['reason'] = 'Đã xác nhận PCB xoay 180 độ.'
    elif orientation != 'UPRIGHT':
        report.update(status='UNCERTAIN', reason='Hướng PCB ngoài phạm vi kiểm tra.')
    else:
        report.update(status='PASS', reason='Đạt kiểm tra SIFT, hướng và hình học.')
    return report, H, matches, mask


def match_image(query, ref, matches, mask):
    q = cv2.resize(query.image, (900, round(query.image.shape[0]*900/query.image.shape[1])))
    r = cv2.resize(ref.image, (590, 590))
    canvas = np.full((max(q.shape[0], r.shape[0]), 1490, 3), 25, np.uint8)
    canvas[:q.shape[0], :900] = cv2.cvtColor(q, cv2.COLOR_GRAY2BGR)
    canvas[:590, 900:] = cv2.cvtColor(r, cv2.COLOR_GRAY2BGR)
    # Green: RANSAC inliers. Orange: matched but not supported by the fit.
    for i in np.linspace(0, len(matches)-1, min(len(matches), 140), dtype=int):
        match = matches[i]
        a = np.asarray(query.keys[match.queryIdx].pt)*np.array(q.shape[::-1])/(
            np.array(query.image.shape[::-1])*query.scale.diagonal()[:2])
        b = np.asarray(ref.keys[match.trainIdx].pt)*590/(
            np.array(ref.image.shape[::-1])*ref.scale.diagonal()[:2])+[900, 0]
        a, b = tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int))
        color = (55, 225, 55) if mask is not None and mask[i] else (30, 145, 245)
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 2, color, -1)
        cv2.circle(canvas, b, 2, color, -1)
    return canvas


def overlay(image, rois, status, tentative=False):
    view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    color = (25, 160, 250) if tentative else (55, 235, 50)
    for roi in rois:
        p = np.round(roi['polygon_xy']).astype(np.int32)
        cv2.polylines(view, [p], True, color, 2, cv2.LINE_AA)
        cv2.putText(view, roi['id'].split('_')[-1], tuple(p[0]), 0, .65, color, 2, cv2.LINE_AA)
    cv2.rectangle(view, (0, 0), (min(image.shape[1]-1, 960), 48), (28, 28, 28), -1)
    cv2.putText(view, status, (12, 34), 0, 1., (240, 240, 240), 2, cv2.LINE_AA)
    return view


def mapped_rois(rois, H, shape):
    mapped = []
    for r in rois:
        polygon = points(H, r['polygon_xy'])
        valid = (np.isfinite(polygon).all() and np.all(polygon >= 0)
                 and np.all(polygon < np.asarray(shape[::-1]))
                 and cv2.isContourConvex(polygon.astype(np.float32))
                 and cv2.contourArea(polygon.astype(np.float32)) > 10)
        if not valid:
            raise ValueError(f'{r["id"]} không chiếu được đầy đủ vào ảnh.')
        mapped.append(dict(id=r['id'], polygon_xy=polygon.tolist()))
    return mapped


def load_reference(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f'Checksum reference không khớp: {path}')
    return read_bytes(data, cv2.IMREAD_GRAYSCALE)


def write_summary(out, rows, transfer):
    save_csv(out/'comparison.csv', rows)
    common = [r for r in rows if not r['is_new_reference']]
    counts = Counter((r['old_status'], r['new_status']) for r in common)
    lines = [
        '# Căn chỉnh PCB trực tiếp bằng SIFT', '',
        'SIFT trên ảnh nguồn toàn khung, Lowe 0,75 hai chiều và homography RANSAC. '
        'Đối chiếu hai reference với cùng tiêu chí. Không dùng tâm lỗ hoặc 4 ROI xác minh.',
        '', 'Lỗi chiếu được đo trên reference thu về cạnh dài 1100 px. '
        'Màu xanh trên ảnh matching là inlier RANSAC, màu cam là cặp chưa được RANSAC hỗ trợ.',
        '', '| Nhóm đánh giá | Reference | PASS | FAIL | UNCERTAIN | Xoay 180° có đủ bằng chứng |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for group in ('old_105', 'recent_5', 'total'):
        cohort = [r for r in common if group == 'total' or r['cohort'] == group]
        for key in ('old', 'new'):
            totals = Counter(r[key+'_status'] for r in cohort)
            rotated = sum(r[key+'_orientation'] == 'ROTATED_180' and
                          r[key+'_reason'] == 'Đã xác nhận PCB xoay 180 độ.' for r in cohort)
            lines.append(f'| {group} ({len(cohort)}) | {key} | {totals["PASS"]} | {totals["FAIL"]} | '
                         f'{totals["UNCERTAIN"]} | {rotated} |')
    lines += ['', 'Ảnh dùng tạo reference mới có dòng chẩn đoán riêng trong CSV và được loại khỏi bảng trên.',
              '', f'- PASS với cả hai reference: {counts["PASS", "PASS"]}.',
              f'- Chỉ PASS với reference mới: {sum(n for (a,b),n in counts.items() if b=="PASS" and a!="PASS")}.',
              f'- Chỉ PASS với reference cũ: {sum(n for (a,b),n in counts.items() if a=="PASS" and b!="PASS")}.',
              f'- PASS trong báo cáo SIFT 45% đã lưu: {sum(r["previous_sift_45"]=="True" for r in common)}. '
              'Phương pháp đó xác nhận sau căn chỉnh bằng lỗ nên là mốc đối chiếu bổ sung.',
              f'- Chuyển 25 ROI (21 cặp ngang và 4 cặp dọc) từ chuẩn cũ sang chuẩn mới bằng SIFT: '
              f'{transfer["status"]}. {transfer["reason"]}',
              '', 'Overlay thể hiện phép chiếu hình học để duyệt vị trí pad. '
              'Các ROI này chưa được xác nhận độc lập bằng nhãn vị trí pad.',
              '', '[CSV so sánh từng ảnh](comparison.csv) · [Cấu hình](config.json) · '
              '[Kiểm tra chuyển ROI giữa hai reference](reference_transfer/report.json)', '']
    if (out/'unverified_roi_previews/preview_index.csv').is_file():
        lines.extend(['[Danh sách overlay 25 ROI chẩn đoán](unverified_roi_previews/preview_index.csv)', ''])
    (out/'BAO_CAO_SIFT.md').write_text('\n'.join(lines), encoding='utf-8')


def run():
    document, config = load(ROI_FILE), load(NEW)
    source = Path(config['source_path']).resolve(strict=True)
    bmp, digest = frame(source)
    old_path = ROOT/document['source_image']
    old = load_reference(old_path, document['source_sha256'])
    new = load_reference(Path(config['file']), config['reference_sha256'])
    x, y, x1, y1 = config['crop_xyxy_exclusive']
    if digest != config['source_sha256'] or not np.array_equal(bmp[y:y1, x:x1], new):
        raise ValueError('Reference mới không khớp vùng crop nguyên pixel của BMP camera.')
    rois = bridge_rois(document)
    inventory = camera_inventory()
    with SIFT_BASELINE.open(encoding='utf-8-sig', newline='') as stream:
        baseline = {r['image']: r['current_sift_45'] for r in csv.DictReader(stream)}
    out = ROOT/'results'/f'pcb_direct_sift_25roi_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir()
    print(out, flush=True)
    save_json(out/'config.json', dict(limits=LIMITS, old=str(old_path), new=config['file'],
              new_source=str(source), roi_file=str(ROI_FILE), roi_sha256=sha(ROI_FILE.read_bytes()),
              roi_ids=sorted(ROI_IDS),
              old_reference_sha256=document['source_sha256'], new_reference_sha256=config['reference_sha256'],
              old_legacy_sift=str(SIFT_BASELINE), reference_feature_side=1100, query_feature_side=2000))
    detector = cv2.SIFT_create(nfeatures=8500)
    clahe = cv2.createCLAHE(2., (8, 8))
    refs = {key: Features(im, 1100, detector, clahe, True) for key, im in [('old', old), ('new', new)]}
    transfer_dir = out/'reference_transfer'
    transfer_dir.mkdir()
    transfer, H, matches, mask = register(refs['old'], refs['new'], reference_transfer=True)
    save_image(transfer_dir/'matching.jpg', match_image(refs['old'], refs['new'], matches, mask))
    candidates = {'old': rois, 'new': None}
    if transfer['status'] == 'PASS':
        try:
            candidates['new'] = mapped_rois(rois, H, new.shape)
        except ValueError as exc:
            transfer.update(status='UNCERTAIN', reason=str(exc))
        else:
            save_json(transfer_dir/'projected_25_rois.json', dict(status='PENDING_PAD_REVIEW', rois=candidates['new']))
            save_image(transfer_dir/'new_reference_overlay.jpg', overlay(new, candidates['new'], '25 ROI - REVIEW'))
    transfer['old_to_new'] = H.tolist() if H is not None else None
    save_json(transfer_dir/'report.json', transfer)
    rows = []
    for i, (path, cohort) in enumerate(inventory, 1):
        row = dict(image=path.name, cohort=cohort, is_new_reference=path.resolve()==source,
                   previous_sift_45=baseline.get(path.name, 'UNAVAILABLE'))
        try:
            image, source_hash = frame(path)
            query = Features(image, 2000, detector, clahe)
            error = ''
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            error = str(exc)
        for key, ref in refs.items():
            dest = out/cohort/path.stem/key
            dest.mkdir(parents=True)
            if error:
                result = dict(status='FAIL', reason=error, orientation='UNKNOWN', rois_projected=0)
            else:
                result, H, matches, mask = register(query, ref)
                result.update(source_sha256=source_hash, rois_projected=0,
                              source_to_reference=H.tolist() if H is not None else None)
                save_image(dest/'matching.jpg', match_image(query, ref, matches, mask))
                if result['status'] == 'PASS' or result['reason'] == 'Đã xác nhận PCB xoay 180 độ.':
                    aligned = cv2.warpPerspective(image, H, ref.image.shape[::-1])
                    save_image(dest/'aligned.png', aligned)
                    if candidates[key] is not None:
                        try:
                            projected = mapped_rois(candidates[key], np.linalg.inv(H), image.shape)
                        except ValueError as exc:
                            if result['status'] == 'PASS':
                                result.update(status='UNCERTAIN', reason=str(exc))
                        else:
                            result['rois_projected'] = len(projected)
                            save_json(dest/'projected_rois.json', projected)
                            save_image(dest/'overlay.jpg', overlay(aligned, candidates[key], result['orientation']))
                            if result['orientation'] == 'ROTATED_180':
                                save_image(dest/'source_overlay.jpg', overlay(image, projected, 'ROTATED 180 - REJECTED'))
            save_json(dest/'report.json', result)
            for field in ('status', 'reason', 'orientation', 'query_keypoints', 'reference_keypoints',
                          'lowe_forward', 'mutual_matches', 'inliers', 'inlier_ratio', 'median_px', 'p90_px',
                          'hull_fraction', 'span_xy', 'quadrants', 'grid_3x3', 'occupied_cells', 'rois_projected'):
                row[f'{key}_{field}'] = result.get(field)
            row[f'{key}_report'] = str((dest/'report.json').relative_to(out))
        rows.append(row)
        if i % 10 == 0:
            print(f'{i}/{len(inventory)}', flush=True)
    if transfer['status'] != 'PASS' and transfer['old_to_new'] is not None:
        preview_transfer(out)
    write_summary(out, rows, transfer)


def preview_transfer(run_dir):
    """Visualize the rejected transfer without publishing it as a usable ROI configuration."""
    run_dir = run_dir.resolve(strict=True)
    config = load(run_dir/'config.json')
    transfer = load(run_dir/'reference_transfer/report.json')
    if transfer['status'] == 'PASS' or transfer['old_to_new'] is None:
        raise ValueError('Chỉ minh họa phép chiếu thử có homography nhưng chưa đủ bằng chứng.')
    if sha(ROI_FILE.read_bytes()) != config['roi_sha256']:
        raise ValueError('JSON ROI gốc không khớp lần chạy.')
    new = load_reference(Path(config['new']), config['new_reference_sha256'])
    projected = mapped_rois(bridge_rois(load(ROI_FILE)), np.array(transfer['old_to_new']), new.shape)
    out = run_dir/'unverified_roi_previews'
    out.mkdir()
    save_image(out/'reference_25_roi_UNVERIFIED.jpg', overlay(new, projected, '25 ROI - TRANSFER UNVERIFIED', True))
    rows = []
    for report_path in sorted(run_dir.glob('*/*/new/report.json')):
        result = load(report_path)
        if result['status'] != 'PASS' and result['reason'] != 'Đã xác nhận PCB xoay 180 độ.':
            continue
        aligned = read_bytes((report_path.parent/'aligned.png').read_bytes(), cv2.IMREAD_GRAYSCALE)
        name = report_path.parent.parent.name
        image = out/f'{name}_roi_UNVERIFIED.jpg'
        label = 'ROTATED 180 - 25 ROI UNVERIFIED' if result['orientation'] == 'ROTATED_180' else '25 ROI - TRANSFER UNVERIFIED'
        save_image(image, overlay(aligned, projected, label, True))
        rows.append(dict(image=name, registration_status=result['status'], orientation=result['orientation'],
                         roi_status='UNVERIFIED', preview_count=len(projected), preview=image.name))
    save_csv(out/'preview_index.csv', rows)
    (out/'README.md').write_text(
        '# Overlay 25 ROI để kiểm tra trực quan\n\n'
        f'Các khung cam chiếu theo homography thử giữa hai reference. Phép chuyển có {transfer["inliers"]} inlier '
        'và chưa được xác nhận. Overlay không thay đổi trạng thái SIFT, không xác nhận vị trí pad và không tạo '
        'cấu hình ROI dùng để kiểm tra PCB.\n', encoding='utf-8')
    print(out, len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview-transfer', type=Path, help='Render diagnostic overlays for a saved run')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    if args.preview_transfer:
        preview_transfer(args.preview_transfer)
    else:
        run()
