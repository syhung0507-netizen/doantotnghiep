"""Offline contour/edge PCB tracking experiment; no GUI, camera, ORB or AI.

Run: python -B src/test_pcb_tracking.py
Only this script and a new results/pcb_tracking directory are written.
The existing pcb_outline module supplies geometric OpenCV helpers only;
its feature-based verify_alignment function is never called.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import detect_outline, read_image, rectify_board, write_image

ROOT = Path(__file__).resolve().parents[1]
SCOPE = (ROOT / 'results/bridge_inspection_scope/PCB_20261024_103452_281760'
         '/20261027_154222_939697/retained_pairs.json')
SAMPLES = ['PCB_20261024_103537_447799.bmp', 'PCB_20261027_171510_962400.bmp']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_geometry(scope_path):
    """Require documented coordinates and exact source pixels; never infer ROIs."""
    scope = json.loads(scope_path.read_text(encoding='utf-8-sig'))
    if (scope.get('operation') != 'geometric_pair_list_filtered_by_user_scope'
            or scope.get('coordinate_space') != 'full_resolution_aligned_image'
            or scope.get('pair_count') != 29 or len(scope.get('pairs', [])) != 29):
        raise ValueError('Missing documented 29-pair aligned-image scope.')
    roi_path = Path(scope['roi_json'])
    if not roi_path.is_absolute():
        roi_path = scope_path.parent / roi_path
    if digest(roi_path) != scope['roi_json_sha256']:
        raise ValueError('ROI JSON hash mismatch.')
    doc = json.loads(roi_path.read_text(encoding='utf-8-sig'))
    for key, value in dict(schema_version=1, coordinate_space='full_resolution_aligned_image',
                           units='pixels', origin='top_left', x_axis='right', y_axis='down').items():
        if doc.get(key) != value:
            raise ValueError(f'Missing/unsupported ROI coordinate metadata: {key}')
    reference_path = Path(doc['source_image'])
    if not reference_path.is_absolute():
        reference_path = roi_path.parent / reference_path
    if digest(reference_path) != doc['source_sha256']:
        raise ValueError('ROI source image hash mismatch.')
    reference = read_image(reference_path)
    h, w = reference.shape[:2]
    if (doc.get('image_width'), doc.get('image_height')) != (w, h):
        raise ValueError('ROI dimensions differ from source image.')
    rois = {}
    for roi in doc['rois']:
        if any(type(roi.get(k)) is not int for k in ('id', 'x', 'y', 'width', 'height')):
            raise ValueError('Noninteger ROI geometry.')
        i, x, y, rw, rh = (roi[k] for k in ('id', 'x', 'y', 'width', 'height'))
        if i in rois or min(x, y) < 0 or min(rw, rh) <= 0 or x+rw > w or y+rh > h:
            raise ValueError('Duplicate or out-of-bounds ROI.')
        rois[i] = roi
    if doc.get('roi_count') != len(rois):
        raise ValueError('ROI count mismatch.')
    pairs, seen = [], set()
    for pair in scope['pairs']:
        ids = pair['roi_ids']
        if (len(ids) != 2 or any(type(i) is not int or i not in rois for i in ids)
                or ids[0] >= ids[1] or set(ids) & {30, 31, 32} or tuple(ids) in seen):
            raise ValueError('Invalid or duplicate retained pair.')
        seen.add(tuple(ids))
        pairs.append(dict(pair_id=f'P_{ids[0]:02d}_{ids[1]:02d}', roi_ids=ids))
    covered = sorted({i for pair in pairs for i in pair['roi_ids']})
    if covered != scope['covered_roi_ids']:
        raise ValueError('Pair coverage mismatch.')
    provenance = dict(scope=str(scope_path), scope_sha256=digest(scope_path),
                      roi_json=str(roi_path), roi_sha256=digest(roi_path),
                      reference=str(reference_path), reference_sha256=digest(reference_path),
                      coordinate_space=doc['coordinate_space'], size=[w, h],
                      origin=doc['origin'], units=doc['units'], x_axis='right', y_axis='down',
                      rectangle_convention=doc.get('rectangle_convention'),
                      pair_count=29, covered_roi_ids=covered)
    return reference, {i: rois[i] for i in covered}, pairs, provenance


def gray_small(image, size):
    gray = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32) / 255


def track(image, reference):
    """Select validated contour/long-edge proposals using reference pixel correlation.

    Edge geometry alone can be ambiguous. Compare all eligible proposals to the
    actual saved ROI source, then refine translation/rotation with OpenCV ECC.
    Both scores measure registration only, never solder quality.
    """
    h, w = reference.shape[:2]
    _, detection = detect_outline(image, output_size=(w, h))
    size = (640, round(640*h/w))
    template = gray_small(reference, size)
    candidates = []
    proposals = [c for c in detection['candidates'] if c.get('metrics', {}).get('accepted')]
    for max_size in (900, 1600):
        _, extra = detect_outline(image, max_size=max_size, output_size=(w, h))
        for item in extra['candidates']:
            if item.get('metrics', {}).get('accepted'):
                item['candidate_id'] = f'{max_size}_{item["candidate_id"]}'
                proposals.append(item)
    # Threshold contours complement long edges when traces crowd Hough proposals.
    scale = min(1., 1200/max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    for level in range(20, 181, 10):
        mask = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY_INV)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if not .08*gray.size < cv2.contourArea(contour) < .8*gray.size:
                continue
            hull = cv2.convexHull(contour)
            poly = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull, True), True)
            if len(poly) != 4:
                continue
            proposals.append(dict(candidate_id=f'threshold_{level}_{len(proposals)}',
                                  source='threshold_contour', corners_original=(poly.reshape(4, 2)/scale).tolist(),
                                  metrics=dict(threshold=level, contour_area_px=float(cv2.contourArea(contour)))))
    for item in proposals:
        try:
            aligned, homography, _ = rectify_board(image, item['corners_original'], (w, h))
        except (ValueError, cv2.error):
            continue
        score = float(cv2.matchTemplate(gray_small(aligned, size), template, cv2.TM_CCOEFF_NORMED)[0, 0])
        candidates.append((score, item, homography))
    candidates.sort(key=lambda c: c[0], reverse=True)
    scores = [dict(candidate_id=c[1]['candidate_id'], source=c[1]['source'], correlation=c[0])
              for c in candidates]
    if not candidates or candidates[0][0] < .35:
        raise ValueError(f'No contour/edge proposal agrees with ROI reference: {scores[:3]}')
    score, selected, homography = candidates[0]
    corners = np.float32(selected['corners_original'])
    # Nearly identical outlines are duplicates, not independent competing boards.
    competing = [c for c in candidates[1:] if
                 np.sqrt(np.mean((np.float32(c[1]['corners_original'])-corners)**2)) > 40]
    if competing and score-competing[0][0] < .04:
        raise ValueError('Reference correlation cannot disambiguate competing outlines.')
    coarse = cv2.warpPerspective(image, homography, (w, h))
    moving = gray_small(coarse, size)
    warp = np.eye(2, 3, dtype=np.float32)
    ecc, warp = cv2.findTransformECC(template, moving, warp, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-6),
                                    None, 5)
    scaling = np.diag([size[0]/w, size[1]/h, 1.])
    correction = np.linalg.inv(scaling) @ np.vstack([warp, [0, 0, 1]]) @ scaling
    box = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    shifted = cv2.perspectiveTransform(box[None], correction)[0]
    shift = float(np.max(np.linalg.norm(shifted-box, axis=1)))
    if ecc < .6 or shift > .04*min(w, h):
        raise ValueError(f'ECC refinement failed bounds: correlation={ecc}, shift={shift}')
    final = np.linalg.inv(correction) @ homography
    aligned = cv2.warpPerspective(image, final, (w, h))
    return aligned, final, corners, dict(
        outline_source=selected['source'], candidate_id=selected['candidate_id'],
        outline_corners=corners.tolist(), center_original=corners.mean(axis=0).tolist(),
        top_edge_angle_degrees=float(np.degrees(np.arctan2(*(corners[1]-corners[0])[::-1]))),
        outline_metrics=selected['metrics'], candidate_scores=scores,
        coarse_correlation=score, ecc_correlation=float(ecc), refinement_max_shift_px=shift,
        final_correlation=float(cv2.matchTemplate(gray_small(aligned, size), template,
                                                cv2.TM_CCOEFF_NORMED)[0, 0]),
        original_to_roi_reference=final.tolist())


def roi_polygon(roi):
    x, y, w, h = (roi[k] for k in ('x', 'y', 'width', 'height'))
    return np.float32([[x, y], [x+w-1, y], [x+w-1, y+h-1], [x, y+h-1]])


def overlay(image, rois, pairs, transform, corners=None):
    output = image.copy()
    if corners is not None:
        cv2.polylines(output, [np.rint(corners).astype(np.int32)], True, (0, 255, 0), 7)
    mapped = {}
    for i, roi in rois.items():
        poly = cv2.perspectiveTransform(roi_polygon(roi)[None], transform)[0]
        if (poly[:, 0].min() < 0 or poly[:, 1].min() < 0
                or poly[:, 0].max() >= image.shape[1] or poly[:, 1].max() >= image.shape[0]):
            raise ValueError(f'Mapped ROI {i} extends outside input image.')
        mapped[i] = poly
        cv2.polylines(output, [np.rint(poly).astype(np.int32)], True, (0, 255, 255), 3)
        cv2.putText(output, str(i), tuple(np.rint(poly[0]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2, cv2.LINE_AA)
    for pair in pairs:
        a, b = [mapped[i].mean(axis=0) for i in pair['roi_ids']]
        cv2.line(output, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (255, 170, 0), 2)
    return output, {str(i): poly.tolist() for i, poly in mapped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, default=SCOPE)
    parser.add_argument('--images', type=Path, nargs='+', default=[ROOT/'images'/n for n in SAMPLES])
    parser.add_argument('--output-root', type=Path, default=ROOT/'results/pcb_tracking')
    args = parser.parse_args()
    reference, rois, pairs, provenance = load_geometry(args.scope.resolve())
    print(f'Validated ROI source: {provenance["size"]}; top-left, pixels, x right/y down; 29 pairs.')
    output = args.output_root.resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    reference_overlay, _ = overlay(reference, rois, pairs, np.eye(3))
    write_image(output/'reference_rois.png', reference_overlay)
    report = dict(provenance=provenance, method='OpenCV contour/long edges + pixel correlation + Euclidean ECC',
                  visual_review_required=True, solder_classification_performed=False,
                  legend='green: PCB outline; yellow: existing ROIs; blue: 29 pair links', pairs=pairs, images=[])
    for path in args.images:
        record = dict(image=str(path.resolve()), sha256=digest(path), success=False)
        report['images'].append(record)
        try:
            image = read_image(path)
            aligned, matrix, corners, metrics = track(image, reference)
            raw_overlay, mapped = overlay(image, rois, pairs, np.linalg.inv(matrix), corners)
            aligned_overlay, _ = overlay(aligned, rois, pairs, np.eye(3))
            write_image(output/f'{path.stem}_tracking.png', raw_overlay)
            write_image(output/f'{path.stem}_aligned_rois.png', aligned_overlay)
            # Native-pixel panels allow close inspection of every pair endpoint.
            panels = []
            for pair in pairs:
                polys = np.vstack([roi_polygon(rois[i]) for i in pair['roi_ids']])
                x, y, rw, rh = cv2.boundingRect(polys)
                crop = aligned_overlay[max(0, y-15):min(aligned.shape[0], y+rh+15),
                                       max(0, x-15):min(aligned.shape[1], x+rw+15)]
                panel = np.full((360, 640, 3), 25, np.uint8)
                scale = min(1., 620/crop.shape[1], 315/crop.shape[0])
                small = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)))
                panel[40:40+small.shape[0], 10:10+small.shape[1]] = small
                cv2.putText(panel, pair['pair_id'], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
                panels.append(panel)
            panels.append(np.full_like(panels[0], 25))
            montage = np.vstack([np.hstack(panels[i:i+3]) for i in range(0, 30, 3)])
            write_image(output/f'{path.stem}_29_pairs.png', montage)
            record.update(success=True, pair_count=29, mapped_rois=mapped, **metrics)
            print(f'{path.name}: 29/29 pairs; ECC={metrics["ecc_correlation"]:.4f}; '
                  f'angle={metrics["top_edge_angle_degrees"]:.3f} deg')
        except (ValueError, RuntimeError, cv2.error) as exc:
            record['error'] = str(exc)
            print(f'{path.name}: FAILED: {exc}')
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Output: {output}')
    return 0 if all(r['success'] for r in report['images']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
