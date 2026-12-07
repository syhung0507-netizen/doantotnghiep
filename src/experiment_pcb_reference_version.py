"""Prepare an isolated PCB reference and compare its geometry offline."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
from uuid import uuid4

import cv2
import numpy as np

from bridge_alignment_4holes_4pads import camera_inventory, frame
from experiment_align_pcb_four_holes import ROOT, load, project, save_csv, save_image, save_json, sha
from pcb_bridge_hole_alignment import mounting_holes
from pcb_insufficient_solder_camera_inspection import CONFIG
from pcb_mobilenet_inspection import (
    AlignmentVerificationError, PcbMobileNetInspector, SAME_COLUMN_ROI_IDS, SAME_ROW_ROI_IDS,
)

sys.path.insert(0, str(Path(__file__).resolve().parent/'pcb_scratch_experiment'))
from annotate_pcb_traces import load_session
from trace_batch_geometry import REGIONS, TEMPLATE, alignment


def transform(points, matrix):
    return project(matrix, np.asarray(points, dtype=np.float64))


def check_points(points, shape):
    bounds = np.asarray(shape[::-1])
    if not np.isfinite(points).all() or (points < 0).any() or (points >= bounds).any():
        raise ValueError('Tọa độ chuyển sang reference mới nằm ngoài ảnh.')


def draw(image, groups, holes=()):
    view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for rows, color in groups:
        for row in rows:
            p = np.rint(row['polygon_xy']).astype(np.int32)
            cv2.polylines(view, [p], True, color, 2, cv2.LINE_AA)
            cv2.putText(view, row['id'].split('_')[-1], tuple(p[0]), 0, .6, color, 2, cv2.LINE_AA)
    for x, y in np.rint(holes).astype(int):
        cv2.drawMarker(view, (x, y), (255, 210, 0), cv2.MARKER_CROSS, 40, 3)
    return view


def map_rows(rows, matrix, shape):
    mapped = []
    for row in rows:
        points = transform(row['polygon_xy'], matrix)
        check_points(points, shape)
        mapped.append(dict(id=row['id'], polygon_xy=points.tolist()))
    return mapped


def new_verifier(old, new, hole_xy, old_to_new, board_mask):
    # Reuse the current SIFT implementation and thresholds with this image only.
    verifier = PcbMobileNetInspector.__new__(PcbMobileNetInspector)
    verifier.reference = new
    verifier.holes = hole_xy
    verifier.scale = 1000 / new.shape[0]
    verifier.sift = cv2.SIFT_create(nfeatures=3500)
    old_mask = cv2.resize(old.feature_mask, old.reference.shape[::-1], interpolation=cv2.INTER_NEAREST)
    mask = cv2.warpPerspective(old_mask, old_to_new, new.shape[::-1], flags=cv2.INTER_NEAREST)
    verifier.feature_mask = cv2.resize(mask & board_mask, (1000, 1000), interpolation=cv2.INTER_NEAREST)
    verifier.ref_keys, verifier.ref_desc = verifier.sift.detectAndCompute(
        verifier._feature_image(new), verifier.feature_mask)
    if verifier.ref_desc is None:
        raise ValueError('Không đủ đặc trưng trên reference mới để chạy so sánh.')
    return verifier


def sift_result(verifier, image):
    try:
        return verifier.verify_alignment(image)
    except AlignmentVerificationError as exc:
        return exc.metrics


def run(source, bbox):
    raw, source_sha = frame(source)
    x, y, side = bbox
    if min(x, y) < 0 or side < 1 or x+side > raw.shape[1] or y+side > raw.shape[0]:
        raise ValueError('Khung crop vuông nằm ngoài BMP.')
    new = raw[y:y+side, x:x+side].copy()
    shift = np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]])
    source_holes, evidence = mounting_holes(raw)
    new_holes = transform(source_holes, shift).astype(np.float32)
    check_points(new_holes, new.shape)
    old = PcbMobileNetInspector(predictor=object())
    old_to_new = cv2.getPerspectiveTransform(old.holes, new_holes)
    board_mask = np.zeros_like(new)
    contour = transform([[35, 35], [2431, 35], [2431, 2431], [35, 2431]], old_to_new)
    cv2.fillConvexPoly(board_mask, np.rint(contour).astype(np.int32), 255)
    verifier = new_verifier(old, new, new_holes, old_to_new, board_mask)

    old_bridge = [row for row in old.rois if row['id'] in SAME_ROW_ROI_IDS | SAME_COLUMN_ROI_IDS]
    bridge = map_rows(old_bridge, old_to_new, new.shape)
    for mapped, previous in zip(bridge, old_bridge, strict=True):
        mapped['direction'] = 'vertical' if mapped['id'] in SAME_COLUMN_ROI_IDS else 'horizontal'
        mapped['pad_ids'] = previous['pad_ids']
        mapped['pad_centers_xy'] = transform(previous['pad_centers_xy'], old_to_new).tolist()
        mapped['crop_size'] = previous['crop_size']

    previous_solder = load(CONFIG)
    solder_path = Path(previous_solder['reference_path'])
    solder_bytes = solder_path.read_bytes()
    if sha(solder_bytes) != previous_solder['reference_sha256']:
        raise ValueError('Checksum ảnh chuẩn thiếu thiếc sai.')
    solder_ref = cv2.imdecode(np.frombuffer(solder_bytes, np.uint8), 0)
    solder_holes, _ = mounting_holes(solder_ref)
    solder_matrix, solder_evidence = alignment(solder_ref, new, solder_holes, new_holes)
    solder = map_rows(previous_solder['rois'], solder_matrix, new.shape)
    for mapped, previous in zip(solder, previous_solder['rois'], strict=True):
        mapped['crop_size'] = {k: previous[k] for k in ('width', 'height')}

    trace_name, trace_bytes, trace_ref, traces = load_session(TEMPLATE)
    if len(traces) != 8 or not all(row['confirmed'] for row in traces):
        raise ValueError('Cần đủ tám vùng mạch đã được xác nhận.')
    trace_holes, _ = mounting_holes(trace_ref)
    trace_matrix, trace_evidence = alignment(trace_ref, new, trace_holes, new_holes)
    scratch = map_rows([dict(id=n, polygon_xy=r['points']) for n, r in zip(REGIONS, traces, strict=True)],
                       trace_matrix, new.shape)

    tag = f'{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out = ROOT/'datasets/pcb_pairs_v2/reference'/f'experimental_{tag}'
    out.mkdir()
    png = out/'pcb_standard_square.png'
    save_image(png, new)
    reference_hash = sha(png.read_bytes())
    if not np.array_equal(cv2.imdecode(np.fromfile(str(png), np.uint8), 0), new):
        raise RuntimeError('PNG reference không bảo toàn pixel.')
    verified_old = set()
    for branch, rows, method, prior, confidence, color in (
        ('bridge', bridge, 'four_verified_new_holes_to_existing_bridge_anchors', old.reference_path, None, (60, 220, 70)),
        ('insufficient_solder', solder, 'hole_seed_gradient_patches', solder_path, solder_evidence, (255, 220, 0)),
        ('scratch', scratch, 'hole_seed_gradient_patches', trace_name, trace_evidence, (255, 0, 200)),
    ):
        save_json(out/f'{branch}_roi_preview.json', dict(status='PENDING_REVIEW', reference=str(png),
            reference_sha256=reference_hash, source_template=str(prior), method=method, evidence=confidence, rois=rows))
        save_image(out/f'{branch}_roi_overlay.png', draw(new, [(rows, color)], new_holes))
        if confidence and confidence.get('passed'):
            verified_old.add(branch)
    for row in scratch:
        mask = np.zeros_like(new)
        cv2.fillPoly(mask, [np.rint(row['polygon_xy']).astype(np.int32)], 255)
        save_image(out/f'scratch_mask_{row["id"]}.png', mask)
    save_json(out/'reference.json', dict(status='EXPERIMENTAL', source_path=str(source), source_sha256=source_sha,
        file=str(png), reference_sha256=reference_hash, size=list(new.shape[::-1]),
        crop_xyxy_exclusive=[x, y, x+side, y+side], bmp_to_reference=shift.tolist(),
        reference_corner_order=['TL', 'TR', 'BR', 'BL'], hole_centers_bmp=source_holes.tolist(),
        hole_centers_reference=new_holes.tolist(), hole_evidence=evidence,
        old_bridge_to_new=old_to_new.tolist(), scratch_original_sha256=sha(trace_bytes),
        verified_projection_checks=sorted(verified_old)))
    print('REFERENCE', out, flush=True)
    compare(source, out, old, verifier)


def compare(source, out, old, new):
    rows = []
    benchmark = ROOT/'results'/out.name.replace('experimental_', 'pcb_reference_ab_')
    benchmark.mkdir()
    for path, group in camera_inventory():
        row = dict(image=path.name, group=group, is_reference=path.samefile(source),
                   old_pass='', new_pass='', old_supported='', new_supported='',
                   old_ratio='', new_ratio='', old_median_px='', new_median_px='', error='')
        try:
            image, _ = frame(path)
            centers, _ = mounting_holes(image)
            for key, verifier in [('old', old), ('new', new)]:
                H = cv2.getPerspectiveTransform(centers, verifier.holes)
                aligned = cv2.warpPerspective(image, H, verifier.reference.shape[::-1])
                result = sift_result(verifier, aligned)
                row.update({f'{key}_pass': result['passed'],
                            f'{key}_supported': result['supported_matches'],
                            f'{key}_ratio': result['support_fraction'],
                            f'{key}_median_px': result['median_supported_error_px']})
        except (ValueError, OSError, KeyError, cv2.error) as exc:
            row['error'] = str(exc)
        rows.append(row)
    save_csv(benchmark/'alignment_ab.csv', rows)
    counts = Counter((r['old_pass'], r['new_pass']) for r in rows if not r['is_reference'])
    lines = [
        '# So sánh căn chỉnh reference thử nghiệm', '',
        f'Reference mới: `{out}`', '',
        'Dùng cùng bộ xác nhận tâm lỗ và cùng ngưỡng SIFT cho hai nhánh đối chiếu. '
        'Các giá trị median được báo theo pixel của từng reference. '
        'Đây là kết quả kiểm chứng độ khớp, cần đối chiếu overlay để xác nhận vị trí pad.',
        '', '| Kết quả (loại chính ảnh làm chuẩn) | Số ảnh |', '|---|---:|',
        f'| Cả hai PASS | {counts[True, True]} |',
        f'| Chỉ reference cũ PASS | {counts[True, False]} |',
        f'| Chỉ reference mới PASS | {counts[False, True]} |',
        f'| Cả hai không đạt SIFT | {counts[False, False]} |',
        f"| Thiếu bốn tâm hợp lệ hoặc lỗi đầu vào | {sum(bool(r['error']) for r in rows if not r['is_reference'])} |",
        '', 'Ba cấu hình chuyển ROI đang chờ duyệt. Số lỗi bỏ sót và báo nhầm của các mô hình '
        'chưa được tính ở bước kiểm tra hình học.', '',
    ]
    (benchmark/'BAO_CAO_SO_SANH.md').write_text('\n'.join(lines), encoding='utf-8')
    print('BENCHMARK', benchmark, counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--square', type=int, nargs=3, required=True, metavar=('X', 'Y', 'SIDE'))
    args = parser.parse_args()
    run(args.source.resolve(strict=True), args.square)


if __name__ == '__main__':
    main()
