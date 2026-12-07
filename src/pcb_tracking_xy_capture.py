"""Locate/crop an unrotated PCB and normalize to the saved ROI coordinate frame.

No camera/Qt imports, ORB, ECC or solder classification. Original ROI coordinates
are drawn only on the normalized PCB, never directly on the full camera frame.
"""
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from test_pcb_tracking import ROOT, SCOPE, digest, load_geometry, read_image, roi_polygon, write_image
from pcb_outline import detect_outline


def detection_gray(image):
    gray = cv2.cvtColor(cv2.resize(image, (640, 640), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)/255


def normalize_pcb(image, reference):
    """Use four supported outer edges, geometry and reference pixel consistency.

    Only axis-aligned cropping and resizing are applied. Pixel correlation checks
    candidate identity/orientation; it does not estimate any additional transform.
    Multiple processing sizes avoid losing faint outer edges among PCB traces.
    """
    height, width = reference.shape[:2]
    template = detection_gray(reference)
    candidates = []
    for size in (900, 1200, 1600):
        _, detection = detect_outline(image, max_size=size, output_size=(width, height))
        for candidate in detection['candidates']:
            metrics = candidate.get('metrics', {})
            support = metrics.get('edge_support', [])
            if (not metrics.get('accepted') or not support
                    or min(support) < .72 or np.mean(support) < .88):
                continue
            points = np.float32(candidate['corners_original'])
            sides = np.roll(points, -1, axis=0)-points
            # This mode assumes no rotation. Allow only small edge-fitting noise.
            if (np.max(np.abs(sides[[0, 2], 1])/np.maximum(1, np.abs(sides[[0, 2], 0]))) > np.tan(np.radians(1.5))
                    or np.max(np.abs(sides[[1, 3], 0])/np.maximum(1, np.abs(sides[[1, 3], 1]))) > np.tan(np.radians(1.5))):
                continue
            x0 = round(float(points[[0, 3], 0].mean()))
            x1 = round(float(points[[1, 2], 0].mean()))+1
            y0 = round(float(points[[0, 1], 1].mean()))
            y1 = round(float(points[[2, 3], 1].mean()))+1
            if min(x0, y0) < 0 or x1 > image.shape[1] or y1 > image.shape[0] or x1 <= x0 or y1 <= y0:
                continue
            if abs(np.log(((x1-x0)/(y1-y0))/(width/height))) > .08:
                continue
            crop = image[y0:y1, x0:x1]
            score = float(cv2.matchTemplate(detection_gray(crop), template, cv2.TM_CCOEFF_NORMED)[0, 0])
            candidates.append(dict(bbox=[x0, y0, x1, y1], correlation=score, metrics=metrics,
                                   contour_corners=points.tolist(), source=candidate['source'], processing_size=size))
    candidates.sort(key=lambda c: c['correlation'], reverse=True)
    if not candidates or candidates[0]['correlation'] < .55:
        raise ValueError('Không tìm được biên PCB đủ tin cậy hoặc ảnh crop không khớp ảnh chuẩn.')
    best = candidates[0]
    bbox = np.array(best['bbox'])
    tolerance = .03*min(bbox[2]-bbox[0], bbox[3]-bbox[1])
    rivals = [c for c in candidates[1:] if np.max(np.abs(np.array(c['bbox'])-bbox)) > tolerance]
    if rivals and best['correlation']-rivals[0]['correlation'] < .04:
        raise ValueError('Có nhiều biên PCB tương đương; không xác nhận được vùng crop.')
    x0, y0, x1, y1 = best['bbox']
    crop = image[y0:y1, x0:x1].copy()
    normalized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
    sx, sy = width/(x1-x0), height/(y1-y0)
    details = dict(crop_bbox_original=dict(x=x0, y=y0, width=x1-x0, height=y1-y0),
                   normalized_size=[width, height], original_size=[image.shape[1], image.shape[0]],
                   selected=best, candidate_count=len(candidates),
                   candidate_scores=[dict(bbox=c['bbox'], correlation=c['correlation']) for c in candidates],
                   original_to_normalized=[[sx, 0, sx*(.5-x0)-.5], [0, sy, sy*(.5-y0)-.5], [0, 0, 1]],
                   normalization='Axis-aligned crop then resize; no rotation or perspective warp')
    return crop, normalized, details


def inspect_tracking_capture(image_path, progress=None, raw_preview=None,
                             output_root=ROOT/'results/pcb_tracking_xy_capture'):
    """Crop the captured PCB into the original ROI coordinate system.

    Camera saving stays in the existing SDK worker. Failed geometry returns the
    original image with zero mapped pairs; no solder inspection is performed.
    """
    image_path = Path(image_path).resolve()
    image = read_image(image_path)
    if raw_preview:
        raw_preview(image)
    if progress:
        progress('Đang tìm biên, crop PCB và chuẩn hóa tọa độ ROI…')
    output = Path(output_root)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    report = dict(tracking_xy=True, input_image=str(image_path), input_sha256=digest(image_path),
                  detection_success=False, mapped_pair_count=0, expected_pair_count=29,
                  error=None, visual_review_required=True, solder_inspection_performed=False,
                  method='OpenCV outer edges; axis-aligned crop and resize to original ROI frame; no ORB/ECC')
    annotated = image.copy()
    try:
        reference, rois, pairs, provenance = load_geometry(SCOPE)
        crop, normalized, detection = normalize_pcb(image, reference)
        polygons = {str(i): roi_polygon(r) for i, r in rois.items()}
        # Validate ALL placements before drawing anything, including the outline.
        for p in polygons.values():
            if p.min() < 0 or p[:, 0].max() >= normalized.shape[1] or p[:, 1].max() >= normalized.shape[0]:
                raise ValueError('ROI outside normalized PCB; refusing placement.')
        annotated = normalized.copy()
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1]-1, annotated.shape[0]-1), (0, 255, 0), 6)
        for i, p in polygons.items():
            cv2.polylines(annotated, [np.rint(p).astype(np.int32)], True, (0, 255, 255), 3)
            cv2.putText(annotated, i, tuple(np.rint(p[0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                        .8, (0, 255, 255), 2)
        for pair in pairs:
            a, b = [np.rint(polygons[str(i)].mean(axis=0)).astype(int) for i in pair['roi_ids']]
            cv2.line(annotated, tuple(a), tuple(b), (255, 170, 0), 2)
        report.update(detection_success=True, mapped_pair_count=len(pairs),
                      detection=detection, crop_bbox_original=detection['crop_bbox_original'],
                      normalized_size=detection['normalized_size'], provenance=provenance, pairs=pairs,
                      roi_coordinate_space='full_resolution_aligned_image',
                      mapped_rois={i: p.tolist() for i, p in polygons.items()})
        write_image(output/'pcb_crop.png', crop)
        write_image(output/'pcb_normalized.png', normalized)
        camera_outline = image.copy()
        box = detection['crop_bbox_original']
        cv2.rectangle(camera_outline, (box['x'], box['y']),
                      (box['x']+box['width']-1, box['y']+box['height']-1), (0, 255, 0), 6)
        write_image(output/'camera_outline.png', camera_outline)
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
        report.update(detection_success=False, mapped_pair_count=0, error=str(exc))
        report.pop('mapped_rois', None)
        annotated = image.copy()
    image_output = output/('tracking.png' if report['detection_success'] else 'tracking_failed_raw.png')
    write_image(image_output, annotated)
    report['annotated_image'] = str(image_output)
    (output/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                                     encoding='utf-8')
    return dict(report=report, preview_image=annotated, output_dir=str(output))
