"""Four-hole PCB alignment checked against four pad windows chosen by the operator."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from build_bridge_v2_candidates import align_by_mounting_holes, mounting_holes
from experiment_align_pcb_four_holes import CAMERA, ROOT, load, read_bytes, save_csv, save_image, save_json, sha, validated_points
from pcb_bridge_hole_alignment import align_by_mounting_holes as align_by_verified_holes
from select_4_alignment_rois import DEFAULT_JSON, reference_bytes, validate


OLD = ROOT/'results/four_holes_only_20261201_192206_962854_28a1f9af/summary.csv'
SIFT_BASELINE = ROOT/'results/bridge_43_roi_verification_20261201_200355_103759_1d47b349/image_summary.csv'
SEARCH = 28
PASS_SHIFT, FAIL_SHIFT = 8., 14.
PASS_DISTANCE, FAIL_DISTANCE = 8., 14.
ANGLES = np.linspace(0, 2*np.pi, 72, endpoint=False)
UNIT_CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
COLORS = {'PASS': (30, 220, 50), 'FAIL': (30, 30, 245), 'UNCERTAIN': (0, 185, 255)}


def camera_inventory():
    with OLD.open(encoding='utf-8-sig', newline='') as f:
        old = [(CAMERA/r['capture']/r['image'], 'old_105') for r in csv.DictReader(f)]
    recent = []
    for path in CAMERA.glob('*/report.json'):
        report = load(path)
        if report.get('snapshot') and report.get('source_path'):
            recent.append((datetime.fromisoformat(report['snapshot']['snapshot_at']), Path(report['source_path'])))
    recent.sort(reverse=True)
    chosen = old + [(p, 'recent_5') for _, p in recent[:5]]
    if len(old) != 105 or len(chosen) != 110 or len({p.resolve() for p, _ in chosen}) != 110:
        raise ValueError('Danh sách 105 ảnh cũ và 5 ảnh gần nhất phải đủ và không trùng.')
    for path, _ in chosen:
        if not path.is_file() or path.resolve().parent.parent != CAMERA.resolve() or path.suffix.lower() != '.bmp':
            raise ValueError(f'Ảnh camera không hợp lệ: {path}')
    return chosen


def frame(path):
    report = load(path.parent/'report.json')
    data = path.read_bytes()
    image = read_bytes(data, cv2.IMREAD_UNCHANGED)
    snapshot = report['snapshot']
    if (Path(report['source_path']).resolve() != path.resolve() or image.dtype != np.uint8
            or image.shape != (snapshot['height'], snapshot['width'])
            or sha(image.tobytes()) != snapshot['pixel_bytes_sha256']):
        raise ValueError('Ảnh gốc không khớp metadata camera.')
    return image, sha(data)


def gradient(image):
    image = cv2.GaussianBlur(image, (5, 5), 1)
    return np.clip(cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0),
                                cv2.Sobel(image, cv2.CV_32F, 0, 1)), 0, 200)


def box(roi, shape, margin=0):
    h, w = shape[:2]
    x, y, a, b = (roi[k] for k in ('x', 'y', 'width', 'height'))
    return max(x-margin, 0), max(y-margin, 0), min(x+a+margin, w), min(y+b+margin, h)


def pad_candidates(gray, roi, reference=None, min_window_fraction=0.):
    x0, y0, x1, y1 = box(roi, gray.shape, SEARCH+8 if reference else 0)
    patch = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 1)
    candidates = []
    for level, (lo, hi) in enumerate(((25, 65), (45, 100), (65, 145))):
        edge = cv2.Canny(patch, lo, hi)
        if not edge.any():
            continue
        distance = cv2.distanceTransform(255-edge, cv2.DIST_L2, 5)
        contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 35:
                continue
            (x, y), (a, b), angle = cv2.fitEllipse(contour)
            if not np.isfinite([x, y, a, b, angle]).all() or min(a, b) < 16 or min(a, b)/max(a, b) < .58:
                continue
            if max(a, b) > min(roi['width'], roi['height'])*.99:
                continue
            center = np.array([x+x0, y+y0])
            if not reference and (not roi['x'] <= center[0] < roi['x']+roi['width']
                                  or not roi['y'] <= center[1] < roi['y']+roi['height']):
                continue
            diameter = float(np.sqrt(a*b))
            if diameter < min_window_fraction * min(roi['width'], roi['height']):
                continue
            if reference and (np.linalg.norm(center-reference['center']) > SEARCH
                              or not .70 <= diameter/reference['diameter'] <= 1.35):
                continue
            phi = np.deg2rad(angle)
            rot = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
            rim = np.rint((UNIT_CIRCLE*[a/2, b/2])@rot+[x, y]).astype(int)
            if np.any(rim < 0) or np.any(rim >= [patch.shape[1], patch.shape[0]]):
                continue
            support = distance[rim[:, 1], rim[:, 0]] <= 2.5
            if support.mean() < .68 or min(np.mean(q) for q in np.split(support, 4)) < .44:
                continue
            candidates.append(dict(center=center, axes=[float(a), float(b)], angle=float(angle), diameter=diameter,
                                   support=float(support.mean()), level=level))
    stable = []
    for candidate in candidates:
        same = [r for r in candidates if np.linalg.norm(r['center']-candidate['center']) <= 4
                and abs(r['diameter']/candidate['diameter']-1) <= .15]
        levels = len({r['level'] for r in same})
        if levels >= 2:
            stable.append(dict(**candidate, matching_levels=levels))
    if not stable:
        return None, 'Không tìm được vành pad ổn định ở ít nhất hai mức Canny.'
    if reference:
        stable.sort(key=lambda r: (r['support'] - .40*abs(r['diameter']/reference['diameter']-1)), reverse=True)
    else:
        stable.sort(key=lambda r: r['support'], reverse=True)
    first = stable[0]
    rivals = [r for r in stable[1:] if np.linalg.norm(r['center']-first['center']) > 6
              and r['support'] >= first['support']-.13]
    if rivals:
        return None, 'Có nhiều tâm pad khả dĩ trong cùng cửa sổ.'
    return {**first, 'center': first['center'].tolist()}, ''


def local_match(reference_grad, target_grad, ref_pad):
    x, y = np.rint(ref_pad['center']).astype(int)
    radius = round(max(ref_pad['axes'])*.60)
    h, w = reference_grad.shape
    if min(x, y, w-1-x, h-1-y) < radius+SEARCH:
        return None
    # Compare the annulus around the trusted reference ellipse, excluding the shiny center.
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    mask = ((xx*xx+yy*yy >= (.42*radius)**2) & (xx*xx+yy*yy <= radius**2)).astype(np.uint8)
    template = reference_grad[y-radius:y+radius+1, x-radius:x+radius+1]
    r = radius+SEARCH
    window = target_grad[y-r:y+r+1, x-r:x+r+1]
    if template[mask > 0].std() < 8:
        return None
    matches = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    matches[~np.isfinite(matches)] = -1
    _, peak, _, (u, v) = cv2.minMaxLoc(matches)
    matches[max(0,v-4):v+5,max(0,u-4):u+5] = -1
    gap = float(peak-matches.max())
    return dict(correlation=float(peak), peak_gap=gap, dx=u-SEARCH, dy=v-SEARCH,
                reliable=bool(peak >= .38 and gap >= .04 and 0 < u < 2*SEARCH and 0 < v < 2*SEARCH))


def pad_status(roi, ref_pad, ref_error, aligned, valid, ref_grad, query_grad):
    row = dict(roi_id=roi['id'], status='UNCERTAIN', reason='', reference_pad=ref_pad,
               observed_pad=None, pixel_error=None, dx=None, dy=None, diameter_ratio=None, shape_difference=None)
    x, y, u, v = box(roi, aligned.shape)
    if np.mean(valid[y:v,x:u] == 255) < .999:
        row.update(status='FAIL', reason='ROI thiếu pixel nguồn.')
        return row
    if ref_pad is None:
        row['reason'] = 'ROI chuẩn: '+ref_error
        return row
    pad, reason = pad_candidates(aligned, roi, ref_pad)
    if pad is None:
        row['reason'] = reason
        return row
    match = local_match(ref_grad, query_grad, ref_pad)
    dx, dy = np.asarray(pad['center'])-ref_pad['center']
    shift = float(np.hypot(dx,dy))
    ratio = pad['diameter']/ref_pad['diameter']
    aspect = lambda p: min(p['axes'])/max(p['axes'])
    shape = abs(aspect(pad)-aspect(ref_pad))
    row.update(observed_pad=pad, pixel_error=shift, dx=float(dx), dy=float(dy),
               diameter_ratio=ratio, shape_difference=shape, edge_match=match)
    if not match or not match['reliable'] or np.hypot(dx-match['dx'],dy-match['dy']) > 6:
        row['reason'] = 'Đối chiếu biên và tâm ellipse chưa đủ hoặc không nhất quán.'
    elif shift > FAIL_SHIFT or not (x <= pad['center'][0] < u and y <= pad['center'][1] < v):
        row.update(status='FAIL', reason='Tâm pad thực tế lệch quá dung sai hoặc ra ngoài ROI.')
    elif shift > PASS_SHIFT or not .80 <= ratio <= 1.25 or shape > .18:
        row['reason'] = 'Độ dịch, kích thước hoặc hình dạng pad chưa đạt mức PASS.'
    else:
        row.update(status='PASS', reason='Tâm, biên và hình dạng pad khớp.')
    return row


def pair_checks(rows):
    checks = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            if any(r['status'] != 'PASS' for r in (a,b)):
                continue
            before = np.linalg.norm(np.subtract(a['reference_pad']['center'], b['reference_pad']['center']))
            after = np.linalg.norm(np.subtract(a['observed_pad']['center'], b['observed_pad']['center']))
            delta = abs(float(after-before))
            status = 'FAIL' if delta > FAIL_DISTANCE else 'UNCERTAIN' if delta > PASS_DISTANCE else 'PASS'
            checks.append(dict(roi_a=a['roi_id'], roi_b=b['roi_id'], distance_reference_px=float(before),
                               distance_aligned_px=float(after), distance_error_px=delta, status=status))
    for check in checks:
        if check['status'] != 'PASS':
            for row in rows:
                if row['roi_id'] in (check['roi_a'], check['roi_b']) and row['status'] != 'FAIL':
                    row.update(status=check['status'], reason='Khoảng cách tâm giữa các ROI không nhất quán.')
    return checks


def draw(gray, holes, rois, rows, reference=False):
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for name, xy in zip(('TL','TR','BR','BL'), holes, strict=True):
        x, y = np.rint(xy).astype(int)
        cv2.drawMarker(image, (x,y), (255,255,255), cv2.MARKER_CROSS, 40, 4)
        cv2.putText(image, name, (x+20,y-15), 0, 1., (255,255,255), 3, cv2.LINE_AA)
    for roi, row in zip(rois, rows, strict=True):
        x,y,u,v = box(roi, gray.shape)
        color = (255,210,40) if reference else COLORS[row['status']]
        cv2.rectangle(image, (x,y), (u-1,v-1), color, 4)
        suffix = '' if row['pixel_error'] is None else f" {row['pixel_error']:.1f}px"
        label = f"ROI {roi['id']}" if reference else f"{roi['id']} {row['status']}{suffix}"
        cv2.putText(image, label, (x,max(32,y-9)), 0, .78, (0,0,0), 7, cv2.LINE_AA)
        cv2.putText(image, label, (x,max(32,y-9)), 0, .78, color, 2, cv2.LINE_AA)
        pad = row['reference_pad' if reference else 'observed_pad']
        if pad:
            center = tuple(np.rint(pad['center']).astype(int))
            cv2.ellipse(image, (tuple(pad['center']), tuple(pad['axes']), pad['angle']), color, 3)
            cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 24, 2)
    return image


def side_by_side(left, right):
    return cv2.hconcat([cv2.resize(image,(1000,1000),interpolation=cv2.INTER_AREA) for image in (left,right)])


def preflight(reference_config=None):
    config = load(reference_config) if reference_config else None
    path, data, digest = reference_bytes(config['file'] if config else None)
    if config and config['reference_sha256'] != digest:
        raise ValueError('Checksum ảnh chuẩn thử nghiệm không khớp metadata.')
    ref = read_bytes(data, cv2.IMREAD_GRAYSCALE)
    paths = camera_inventory()
    return path, ref, digest, paths


def run(roi_file, reference_config=None, comparison=None):
    reference_path, ref, digest, paths = preflight(reference_config)
    document = load(roi_file)
    rois = validate(document, digest, ref.shape[1], ref.shape[0])
    min_window_fraction = .40 if reference_config else 0.
    if reference_config:
        config = load(reference_config)
        ref_holes = np.asarray(config['hole_centers_reference'], np.float32)
        if len(config['hole_evidence']) != 4 or not all(
                h.get('center_validated') and not h.get('raw_hough_used') for h in config['hole_evidence']):
            raise ValueError('Reference thử nghiệm thiếu bốn tâm vít đã xác nhận.')
        reference_source = Path(config['source_path']).resolve()
        align = align_by_verified_holes
    else:
        ref_holes, _ = mounting_holes(ref)
        reference_source = None
        align = align_by_mounting_holes
    validated_points(ref_holes, ref.shape[::-1])
    ref_pads = [pad_candidates(ref, roi, min_window_fraction=min_window_fraction) for roi in rois]
    ref_gradient = gradient(ref)
    baseline_path = comparison or SIFT_BASELINE
    with baseline_path.open(encoding='utf-8-sig', newline='') as stream:
        column = 'new_pass' if comparison else 'current_sift_45'
        baseline = {row['image']: row[column] or 'UNAVAILABLE' for row in csv.DictReader(stream)}
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    out = ROOT/'results/bridge_alignment_4holes_4pads'/f'run_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True)
    (out/'selected_rois.json').write_bytes(roi_file.read_bytes())
    save_json(out/'config.json', dict(reference=str(reference_path), reference_sha256=digest, roi_sha256=sha(roi_file.read_bytes()),
              sift_comparison_csv=str(baseline_path), reference_pads=ref_pads, pass_shift=PASS_SHIFT, fail_shift=FAIL_SHIFT,
              min_reference_pad_window_fraction=min_window_fraction,
              reference_config=str(reference_config) if reference_config else None,
              pass_distance=PASS_DISTANCE, fail_distance=FAIL_DISTANCE))
    summaries, details = [], []
    print(out, flush=True)
    for i, (path, cohort) in enumerate(paths, 1):
        dest = out/cohort/path.stem
        dest.mkdir(parents=True)
        report = dict(source=str(path), group=cohort, status='FAIL', reason='', pair_distances=[], holes=[])
        rows = [dict(roi_id=r['id'], status='UNCERTAIN', reason='Chưa có ảnh căn chỉnh hợp lệ.',
                     reference_pad=ref_pads[j][0], observed_pad=None, pixel_error=None)
                for j,r in enumerate(rois)]
        try:
            image, source_digest = frame(path)
            report['source_sha256'] = source_digest
            aligned, valid, registration = align(image, ref, ref_holes)
            source_holes = np.asarray(registration['source_hole_centers_xy'], np.float32)
            validated_points(source_holes, image.shape[::-1])
            H = np.asarray(registration['source_to_reference_homography'])
            if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
                raise ValueError('Homography suy biến.')
            mapped = cv2.perspectiveTransform(source_holes[None], H)[0]
            if not np.isfinite(mapped).all() or np.linalg.norm(mapped-ref_holes, axis=1).max() > .1:
                raise ValueError('Sai số chiếu bốn tâm lỗ vượt 0,1 px.')
            report.update(registration=registration, holes=mapped.tolist())
            query = gradient(aligned)
            rows = [pad_status(r, pad, error, aligned, valid, ref_gradient, query)
                    for r, (pad, error) in zip(rois, ref_pads, strict=True)]
            report['pair_distances'] = pair_checks(rows)
            unsupported = [n for n,d in zip(('TL','TR','BR','BL'), registration['hole_detection'], strict=True)
                           if not (d.get('center_validated') if reference_config else d['fitted_ring_contours'])]
            if unsupported:
                report['reason'] = 'Tâm Hough thiếu contour xác nhận: '+', '.join(unsupported)
                for r in rows:
                    if r['status'] == 'PASS':
                        r.update(status='UNCERTAIN', reason=report['reason'])
            report['status'] = ('FAIL' if any(r['status']=='FAIL' for r in rows) else
                                'PASS' if all(r['status']=='PASS' for r in rows) else 'UNCERTAIN')
            left = draw(ref, ref_holes, rois, rows, reference=True)
            right = draw(aligned, mapped, rois, rows)
            save_image(dest/'aligned.png', aligned)
            save_image(dest/'overlay.jpg', right)
            save_image(dest/'reference_vs_aligned.jpg', side_by_side(left,right))
        except (ValueError, KeyError, OSError, cv2.error, np.linalg.LinAlgError) as error:
            report.update(status='FAIL', reason=str(error))
        counts = Counter(r['status'] for r in rows)
        report['rois'] = rows
        save_json(dest/'report.json', report)
        summaries.append(dict(image=path.name, cohort=cohort, is_reference=path.resolve()==reference_source,
                              status=report['status'], pass_rois=counts['PASS'],
                              fail_rois=counts['FAIL'], uncertain_rois=counts['UNCERTAIN'],
                              sift_45_previous_comparison=baseline.get(path.name, 'UNAVAILABLE'),
                              reason=report['reason'] or ' | '.join(r['reason'] for r in rows if r['status'] != 'PASS'),
                              report=str(dest/'report.json')))
        details.extend(dict(image=path.name, roi_id=r['roi_id'], status=r['status'], reason=r['reason'],
                            reference_center=r['reference_pad']['center'] if r['reference_pad'] else None,
                            observed_center=r['observed_pad']['center'] if r['observed_pad'] else None,
                            dx_px=r.get('dx'), dy_px=r.get('dy'), error_px=r['pixel_error'],
                            diameter_ratio=r.get('diameter_ratio'), shape_difference=r.get('shape_difference'),
                            edge_match_score=(r.get('edge_match') or {}).get('correlation')) for r in rows)
        if i % 10 == 0 or i == len(paths):
            print(f'{i}/{len(paths)}', flush=True)
    write_summary(out, summaries, details)
    print(out, flush=True)


def write_summary(out, summaries, details):
    save_csv(out/'image_summary.csv', summaries)
    save_csv(out/'roi_details.csv', details)
    lines = ['# Căn chỉnh bốn lỗ và xác minh bốn pad', '',
             'Tâm được ước lượng bằng ellipse ổn định qua các mức Canny, kiểm tra độ phủ theo góc và xác nhận lại '
             'bằng tương quan biên vòng. Báo cáo ghi độ dịch tâm, thay đổi hình dạng và khoảng cách giữa các tâm. '
             'Chỉ PASS khi cả bốn ROI và các khoảng cách đạt yêu cầu.',
             '', 'SIFT/ORB không chạy trong thí nghiệm. Cột SIFT 45% lấy từ lượt đối chiếu đã lưu theo tên ảnh. '
             'Ảnh mới chưa có dữ liệu SIFT được ghi UNAVAILABLE.',
             '', '| Nhóm | Ảnh | PASS | FAIL | UNCERTAIN | SIFT 45% đã lưu PASS / có số liệu |',
             '|---|---:|---:|---:|---:|---:|']
    for name in ('old_105','recent_5','total'):
        group = [r for r in summaries if name == 'total' or r['cohort'] == name]
        counts = Counter(r['status'] for r in group)
        sift = [r['sift_45_previous_comparison'] for r in group if r['sift_45_previous_comparison'] != 'UNAVAILABLE']
        lines.append(f'| {name} | {len(group)} | {counts["PASS"]} | {counts["FAIL"]} | {counts["UNCERTAIN"]} | {sift.count("True")} / {len(sift)} |')
    lines += ['', '## Chi tiết theo ảnh', '',
              '| Ảnh | Kết quả | ROI PASS / FAIL / UNCERTAIN | Lý do |', '|---|---|---:|---|']
    for row in summaries:
        path = Path(row['report']).relative_to(out).as_posix()
        reason = row['reason'].replace('|',';') or 'Cả bốn ROI đạt.'
        lines.append(f'| [{row["image"]}]({path}) | {row["status"]} | {row["pass_rois"]} / '
                     f'{row["fail_rois"]} / {row["uncertain_rois"]} | {reason} |')
    (out/'BAO_CAO_CAN_CHINH.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rois', type=Path, default=DEFAULT_JSON)
    parser.add_argument('--reference-config', type=Path)
    parser.add_argument('--comparison', type=Path)
    parser.add_argument('--preflight', action='store_true', help='List reference and cohorts without selecting any ROI')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    try:
        if args.preflight:
            reference, _, _, images = preflight(args.reference_config)
            print(reference)
            print(Counter(group for _, group in images))
            print('ROI JSON:', args.rois, 'exists:', args.rois.is_file())
            for path, group in images:
                if group == 'recent_5':
                    print(path.name)
        elif not args.rois.is_file():
            raise ValueError('Chưa có JSON do bạn chọn. Hãy mở src/select_4_alignment_rois.py và lưu đủ 4 ROI.')
        else:
            run(args.rois.resolve(), args.reference_config, args.comparison)
    except (ValueError, KeyError, TypeError, OSError, cv2.error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
