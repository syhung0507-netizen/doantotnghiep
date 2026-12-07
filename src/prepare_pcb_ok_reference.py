"""Offline, lossless PCB crop from one explicitly supplied new reference image."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


def refine_side(gray, a, b, radius=28):
    """Fit a straight edge to full-resolution gradients near reviewed seed points."""
    horizontal = abs(b[0] - a[0]) > abs(b[1] - a[1])
    independent = 0 if horizontal else 1
    dependent = 1 - independent
    gradient = cv2.Sobel(cv2.GaussianBlur(gray, (5, 5), 0), cv2.CV_32F,
                         0 if horizontal else 1, 1 if horizontal else 0, ksize=3)
    ts = np.linspace(.04, .96, 1000)
    seeds = a[None] + ts[:, None] * (b - a)[None]
    points, strengths = [], []
    for seed in seeds:
        offsets = np.arange(-radius, radius + 1)
        xy = np.repeat(np.rint(seed).astype(int)[None], len(offsets), axis=0)
        xy[:, dependent] += offsets
        values = np.abs(gradient[xy[:, 1], xy[:, 0]])
        best = int(np.argmax(values))
        points.append(xy[best])
        strengths.append(values[best])
    points = np.asarray(points, np.float64)
    strengths = np.asarray(strengths)
    keep = strengths >= max(8, float(np.percentile(strengths, 20)))
    for _ in range(6):
        slope, intercept = np.polyfit(points[keep, independent], points[keep, dependent], 1)
        residual = points[:, dependent] - (slope * points[:, independent] + intercept)
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median))
        keep = (np.abs(residual - median) <= max(2.5, 3 * 1.4826 * mad)) & (strengths >= 8)
        if keep.sum() < 400:
            raise ValueError('Insufficient consistent edge samples; review seed corners.')
    slope, intercept = np.polyfit(points[keep, independent], points[keep, dependent], 1)
    line = np.array([slope, -1, intercept] if horizontal else [-1, slope, intercept])
    line /= np.linalg.norm(line[:2])
    distances = np.abs(points[keep] @ line[:2] + line[2])
    return line, points[keep], dict(samples=int(keep.sum()),
        median_residual_px=float(np.median(distances)),
        p95_residual_px=float(np.percentile(distances, 95)),
        equation_ax_by_c=line.tolist())


def prepare(source, seed_corners):
    source = source.resolve(strict=True)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    gray = cv2.imdecode(np.fromfile(str(source), np.uint8), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.ndim != 2:
        raise ValueError('Expected the original grayscale camera image.')
    height, width = gray.shape
    seeds = np.asarray(seed_corners, np.float64).reshape(4, 2)
    lines, edge_points, measurements = [], [], {}
    for i, name in enumerate(('top', 'right', 'bottom', 'left')):
        line, points, metrics = refine_side(gray, seeds[i], seeds[(i + 1) % 4])
        lines.append(line)
        edge_points.append(points)
        measurements[name] = metrics
    corners = []
    for i in range(4):
        p = np.cross(lines[(i - 1) % 4], lines[i])
        corners.append(p[:2] / p[2])
    corners = np.asarray(corners)
    if not cv2.isContourConvex(corners.astype(np.float32)):
        raise ValueError('Detected corners do not form a convex board.')
    if np.max(np.linalg.norm(corners - seeds, axis=1)) > 60:
        raise ValueError('Refined corners differ too much from reviewed seeds.')
    # Include all edge samples, corner intersections and a conservative margin.
    all_points = np.vstack([corners, *edge_points])
    margin = 16
    x0, y0 = np.floor(all_points.min(axis=0)).astype(int) - margin
    x1, y1 = np.ceil(all_points.max(axis=0)).astype(int) + margin + 1
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Full crop with safety margin would leave the source image.')
    crop = gray[y0:y1, x0:x1].copy()
    ch, cw = crop.shape
    side = max(ch, cw)
    left, top = (side - cw) // 2, (side - ch) // 2
    right, bottom = side - cw - left, side - ch - top
    square = cv2.copyMakeBorder(crop, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=255)
    transform = np.array([[1, 0, int(left-x0)], [0, 1, int(top-y0)], [0, 0, 1]])
    mapped = corners + np.array([left-x0, top-y0])
    assert np.array_equal(square[top:top+ch, left:left+cw], crop)
    assert np.all(mapped >= 0) and np.all(mapped < side)

    root = Path(__file__).resolve().parents[1] / 'datasets/pcb_pairs_v2/reference'
    output = root / f'prepared_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)

    def save(name, image):
        ok, data = cv2.imencode('.png', image)
        if not ok:
            raise RuntimeError('PNG encoding failed')
        with (output / name).open('xb') as handle:
            handle.write(data.tobytes())

    save('pcb_crop.png', crop)
    save('pcb_standard_square.png', square)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for points in edge_points:
        overlay[points[:, 1].astype(int), points[:, 0].astype(int)] = (255, 255, 0)
    cv2.polylines(overlay, [np.rint(corners).astype(np.int32)], True, (0, 255, 0), 6)
    cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1-1), int(y1-1)), (0, 165, 255), 3)
    for name, point in zip(('TL', 'TR', 'BR', 'BL'), corners):
        x, y = np.rint(point).astype(int)
        cv2.circle(overlay, (x, y), 14, (0, 0, 255), -1)
        cv2.putText(overlay, f'{name} ({x}, {y})', (x+20, y-25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.putText(overlay, 'GREEN: PCB edges | ORANGE: safe crop | CYAN: fitted samples',
                (70, height-100), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
    save('pcb_outline_original.png', overlay)
    save('pcb_outline_preview.png', cv2.resize(overlay, (1641, 1094), interpolation=cv2.INTER_AREA))
    after = hashlib.sha256(source.read_bytes()).hexdigest()
    if before != after:
        raise RuntimeError('Source changed during preparation.')
    report = dict(source_image=str(source), source_sha256=before,
        original_size=dict(width=width, height=height), coordinate_origin='top_left',
        coordinate_units='pixels', corner_order=['top_left', 'top_right', 'bottom_right', 'bottom_left'],
        reviewed_seed_corners_original=seeds.tolist(), corners_original=corners.tolist(),
        edge_detection=dict(method='full_resolution_gradient_samples_robust_straight_line_fit',
                            search_radius_px=28, edges=measurements,
                            note='Optical edge estimate; verify overlay. Not metrology-calibrated.'),
        crop_bbox_original=dict(x=int(x0), y=int(y0), width=cw, height=ch,
                                x_end_exclusive=int(x1), y_end_exclusive=int(y1)),
        safety_margin_px=margin, crop_size=dict(width=cw, height=ch),
        square_size=dict(width=side, height=side),
        padding=dict(left=left, right=right, top=top, bottom=bottom, value=255),
        normalization='axis_aligned_crop_then_centered_square_padding', scale_x=1, scale_y=1,
        perspective_warp=False, rotation=False, resampling=False,
        source_to_square_transform=transform.tolist(), corners_square=mapped.tolist(),
        checks=dict(source_unchanged=True, all_corners_inside=True, crop_pixels_preserved=True),
        files={name:str(output/name) for name in ('pcb_crop.png', 'pcb_standard_square.png',
               'pcb_outline_original.png', 'pcb_outline_preview.png', 'board_geometry.json')})
    with (output/'board_geometry.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--corners', required=True, nargs=8, type=float,
                        help='Reviewed approximate TL TR BR BL corners, x y pairs in original pixels')
    args = parser.parse_args()
    prepare(args.source, args.corners)
