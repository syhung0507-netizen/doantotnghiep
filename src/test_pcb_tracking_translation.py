"""Contour-only translation X/Y tracking compared with the saved ECC experiment.

Run: python -B src/test_pcb_tracking_translation.py
Real capture: python -B src/test_pcb_tracking_translation.py --image images/capture.bmp
Without --image, reuses the 12 saved translated inputs. No ECC/ORB or pixel matching runs.
Saved reference ROI polygons are fixed calibration; only X/Y is added to them.
Use saved captures with the same PCB scale, orientation and perspective as the reference.
Known offsets are read only after detection for evaluation. This synthetic test
does not establish accuracy against manually annotated pad locations.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import test_pcb_tracking as tracking


def contour_pose(image, reference_corners):
    """Fit a fixed PCB boundary using contour distances; estimate X/Y only.

    Long horizontal/vertical segments propose offsets. All four outer edges
    must pass support and contrast checks. No pixel matching or fitted warp.
    """
    scale = .25
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 10, 30)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boundary = np.zeros_like(edges)
    contours = [c for c in contours if cv2.arcLength(c, False) >= 70]
    cv2.drawContours(boundary, contours, -1, 255, 1)
    distance = cv2.distanceTransform(255-boundary, cv2.DIST_L2, 3)
    template = np.float32(reference_corners)*scale
    sides = np.roll(template, -1, axis=0)-template
    lengths = np.linalg.norm(sides, axis=1)
    segments = cv2.HoughLinesP(boundary, 1, np.pi/1800, 60,
                               minLineLength=int(.25*lengths.min()), maxLineGap=18)
    if segments is None:
        raise ValueError('No sufficiently long outer-edge segments.')
    xs, ys = [], []
    centers = (template+np.roll(template, -1, axis=0))/2
    for x1, y1, x2, y2 in segments[:, 0]:
        if abs(x2-x1) < .025*max(1, abs(y2-y1)):
            xs.extend([(x1+x2)/2-centers[i, 0] for i in (1, 3)])
        if abs(y2-y1) < .025*max(1, abs(x2-x1)):
            ys.extend([(y1+y2)/2-centers[i, 1] for i in (0, 2)])
    xs = sorted({round(float(x)*2)/2 for x in xs})
    ys = sorted({round(float(y)*2)/2 for y in ys})
    samples = np.stack([p+np.linspace(.06, .94, 160)[:, None]*v for p, v in zip(template, sides)])
    inward = np.stack([-sides[:, 1], sides[:, 0]], axis=1)/lengths[:, None]

    def measure(offset):
        pts = samples+offset
        if (pts[..., 0].min() < 5 or pts[..., 1].min() < 5
                or pts[..., 0].max() >= gray.shape[1]-5 or pts[..., 1].max() >= gray.shape[0]-5):
            return None
        ix, iy = np.rint(pts).astype(int).transpose(2, 0, 1)
        distances = distance[iy, ix]
        support = np.mean(distances <= 2, axis=1)
        inside = np.rint(pts+4*inward[:, None, :]).astype(int)
        outside = np.rint(pts-4*inward[:, None, :]).astype(int)
        contrast = np.abs(np.median(gray[outside[..., 1], outside[..., 0]].astype(float)
                                   -gray[inside[..., 1], inside[..., 0]].astype(float), axis=1))
        return dict(offset=np.asarray(offset).tolist(), edge_support=support.tolist(),
                    edge_contrast=contrast.tolist(), cost=float(np.mean(np.minimum(distances, 8))),
                    accepted=bool(support.min() >= .72 and support.mean() >= .88
                                  and contrast.min() >= 1.5 and contrast.mean() >= 5))

    candidates = [measure(np.float32([x, y])) for x in xs for y in ys]
    diagnostics = sorted([c for c in candidates if c], key=lambda c: c['cost'])
    candidates = sorted([c for c in candidates if c and c['accepted']], key=lambda c: c['cost'])
    if not candidates:
        # Hough proposals are quantized and can miss the contour by a few pixels.
        # Search nearby offsets, then apply the SAME four-edge validation gates.
        seeds = []
        for item in diagnostics:
            if all(np.linalg.norm(np.array(item['offset'])-s) > 1 for s in seeds):
                seeds.append(np.float32(item['offset']))
            if len(seeds) == 4:
                break
        nearby = [measure(seed+np.float32([dx, dy])) for seed in seeds
                  for dx in np.arange(-3, 3.01, .5) for dy in np.arange(-3, 3.01, .5)]
        candidates = sorted([c for c in nearby if c and c['accepted']], key=lambda c: c['cost'])
    if not candidates:
        raise ValueError('No complete PCB boundary passed four-side contour support/contrast checks.')
    best = candidates[0]
    rivals = [c for c in candidates[1:] if np.linalg.norm(np.array(c['offset'])-best['offset']) > 12]
    if rivals and rivals[0]['cost']-best['cost'] < .3:
        raise ValueError('Ambiguous competing PCB outlines.')
    offset = np.float32(best['offset'])
    refined = [measure(offset+np.float32([dx, dy])) for dx in np.arange(-2, 2.01, .25)
               for dy in np.arange(-2, 2.01, .25)]
    best = min([r for r in refined if r and r['accepted']], key=lambda r: r['cost'])
    pose = np.float32(best['offset'])/scale
    best.update(offset_original_px=pose.tolist(), contour_count=len(contours),
                accepted_candidates=len(candidates), processing_scale=scale)
    return pose, np.float32(reference_corners)+pose, best


def pair_montage(image, polygons, pairs):
    panels = []
    for pair in pairs:
        points = np.vstack([polygons[str(i)] for i in pair['roi_ids']]).astype(np.float32)
        x, y, w, h = cv2.boundingRect(points)
        crop = image[max(0, y-20):min(image.shape[0], y+h+20),
                     max(0, x-20):min(image.shape[1], x+w+20)]
        panel = np.full((330, 640, 3), 25, np.uint8)
        scale = min(1., 620/crop.shape[1], 285/crop.shape[0])
        preview = cv2.resize(crop, (max(1, round(crop.shape[1]*scale)),
                                    max(1, round(crop.shape[0]*scale))))
        panel[40:40+preview.shape[0], 10:10+preview.shape[1]] = preview
        cv2.putText(panel, pair['pair_id'], (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    .7, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    while len(panels) % 3:
        panels.append(np.full_like(panels[0], 25))
    return np.vstack([np.hstack(panels[i:i+3]) for i in range(0, len(panels), 3)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', type=Path, nargs='+',
                        help='Saved HIKROBOT capture(s), e.g. BMP/PNG/JPEG; omit to replay the 12 synthetic cases.')
    parser.add_argument('--output-root', type=Path,
                        default=tracking.ROOT/'results/pcb_tracking_translation_xy',
                        help='Parent directory for a new timestamped output folder.')
    args = parser.parse_args()
    if args.image:
        for path in args.image:
            if not path.is_file():
                parser.error(f'Image does not exist: {path}')
    cv2.setNumThreads(2)
    root = tracking.ROOT
    previous_dir = root/'results/pcb_tracking_translation/20261028_085457_912858'
    old = json.loads((previous_dir/'report.json').read_text(encoding='utf-8'))
    _, rois, pairs, provenance = tracking.load_geometry(tracking.SCOPE)
    if old['provenance']['roi_sha256'] != provenance['roi_sha256']:
        raise ValueError('ROI provenance differs from previous experiment.')
    source_path = Path(old['source'])
    if tracking.digest(source_path) != old['source_sha256']:
        raise ValueError('Reference image changed.')
    # Frozen original-image ROI calibration, loaded without executing ECC.
    # Runtime tracking only adds a single X/Y vector to these saved polygons.
    calibration = np.linalg.inv(np.array(old['baseline']['original_to_roi_reference']))
    baseline_polys = {str(i): cv2.perspectiveTransform(tracking.roi_polygon(r)[None], calibration)[0]
                      for i, r in rois.items()}
    shape = np.float32(old['baseline']['outline_corners'])
    reference_pose, _, reference_metrics = contour_pose(tracking.read_image(source_path), shape)
    output = args.output_root.resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    report = dict(method='Outer contour geometry; translation X/Y only', previous=str(previous_dir),
                  previous_report_sha256=tracking.digest(previous_dir/'report.json'), provenance=provenance,
                  calibration='Frozen source-image ROI polygons from saved baseline; no runtime ECC, ORB, angle, scale or perspective fitting.',
                  reference_detection=reference_metrics,
                  mode='real_capture' if args.image else 'synthetic_comparison',
                  evaluation=('Real capture: no known displacement or annotated pad truth; detection success requires visual review.'
                              if args.image else 'Synthetic offsets used only after detection; same frozen baseline as previous experiment, not manually annotated pad truth.'),
                  thresholds=dict(min_edge_support=.72, mean_edge_support=.88, min_contrast=1.5,
                                  mean_contrast=5, ambiguity_cost_gap=.3), cases=[])
    cases = ([dict(case=f'{i:02d}_{p.stem}', input_path=p.resolve()) for i, p in enumerate(args.image, 1)]
             if args.image else [c for c in old['cases'] if c['case'] != 'control'])
    if not args.image and len(cases) != 12:
        raise ValueError('Expected the exact previous 12 translated inputs.')
    rows, previews = [], []
    for previous in cases:
        name = previous['case']
        input_path = previous['input_path'] if args.image else previous_dir/name/'input.png'
        image = tracking.read_image(input_path)
        case_dir = output/name
        case_dir.mkdir()
        record = dict(case=name, input=str(input_path), input_sha256=tracking.digest(input_path),
                      detection_success=False, mapped_pairs=0, passed=None if args.image else False)
        preview = image.copy()
        try:
            pose, corners, metrics = contour_pose(image, shape)
            delta = pose-reference_pose
            polygons = {i: p+delta for i, p in baseline_polys.items()}
            # Reject before drawing anything if any ROI lies outside the image.
            for p in polygons.values():
                if p.min() < 0 or p[:, 0].max() >= image.shape[1] or p[:, 1].max() >= image.shape[0]:
                    raise ValueError('Translated ROI outside image; refusing placement.')
            annotated = image.copy()
            cv2.polylines(annotated, [np.rint(corners).astype(np.int32)], True, (0, 255, 0), 6)
            for i, p in polygons.items():
                cv2.polylines(annotated, [np.rint(p).astype(np.int32)], True, (0, 255, 255), 3)
                cv2.putText(annotated, i, tuple(np.rint(p[0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                            .8, (0, 255, 255), 2)
            for pair in pairs:
                a, b = [np.rint(polygons[str(i)].mean(axis=0)).astype(int) for i in pair['roi_ids']]
                cv2.line(annotated, tuple(a), tuple(b), (255, 170, 0), 2)
            record.update(detection_success=True, mapped_pairs=29, estimated_dx_px=float(delta[0]),
                          estimated_dy_px=float(delta[1]), detection=metrics,
                          mapped_rois={i: p.tolist() for i, p in polygons.items()})
            if not args.image:
                # Known displacement is read only for evaluation, after detection.
                expected_delta = np.float32([previous['dx_px'], previous['dy_px']])
                error = float(np.linalg.norm(delta-expected_delta))
                record.update(translation_error_px=error, max_corner_error_px=error, passed=error <= 10)
            tracking.write_image(case_dir/'tracking.png', annotated)
            tracking.write_image(case_dir/'29_pairs.png', pair_montage(annotated, polygons, pairs))
            preview = annotated
            detail = '; visual review required' if args.image else f'; error={error:.2f}px'
            print(f'{name}: 29/29; delta=({delta[0]:.1f}, {delta[1]:.1f})'+detail, flush=True)
        except (ValueError, RuntimeError, cv2.error) as exc:
            record['error'] = str(exc)
            cv2.putText(preview, 'PCB DETECTION FAILED - NO ROI PLACED', (60, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            tracking.write_image(case_dir/'tracking_failed.png', preview)
            print(f'{name}: FAILED: {exc}', flush=True)
        report['cases'].append(record)
        rows.append(dict(case=name, input=str(input_path), dx_px=previous.get('dx_px'), dy_px=previous.get('dy_px'),
                         new_detected=record['detection_success'], new_pairs=record['mapped_pairs'],
                         new_passed=record['passed'], estimated_dx_px=record.get('estimated_dx_px'),
                         estimated_dy_px=record.get('estimated_dy_px'),
                         new_max_corner_error_px=record.get('max_corner_error_px'),
                         old_detected=previous.get('detection_success'), old_pairs=previous.get('mapped_pairs'),
                         old_passed=previous.get('passed'), old_max_corner_error_px=previous.get('max_corner_error_px'),
                         new_failure=record.get('error', ''), old_failure=previous.get('error', '')))
        panel = np.full((450, 640, 3), 25, np.uint8)
        panel[40:440, 20:620] = cv2.resize(preview, (600, 400))
        success_label = '29/29 - review' if args.image else f'29/29 error {record.get("translation_error_px", 0):.2f}px'
        label = name+': '+(success_label if record['detection_success'] else 'FAILED')
        cv2.putText(panel, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        previews.append(panel)
    columns = min(3, len(previews))
    while len(previews) % columns:
        previews.append(np.full_like(previews[0], 25))
    tracking.write_image(output/'overview.png', np.vstack([np.hstack(previews[i:i+columns])
                                                          for i in range(0, len(previews), columns)]))
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    with (output/('summary.csv' if args.image else 'comparison.csv')).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert tracking.digest(Path(provenance['roi_json'])) == provenance['roi_sha256']
    print(f'Output: {output}', flush=True)
    return 2 if args.image and any(not c['detection_success'] for c in report['cases']) else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, cv2.error) as exc:
        raise SystemExit(f'ERROR: {exc}')
