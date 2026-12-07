"""Traditional OpenCV solder-candidate experiment on all nine saved manual ROIs.

python -B src/experiment_solder_detection.py --rois path/to/rois.json

Detections are visual-review candidates, never solder-quality verdicts. Tune
CONFIG below; dimensions/areas use full-resolution pixels, not montage pixels.
No image, ROI file, camera code, or previous run is modified.
"""
import argparse
import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import write_image
from test_pcb_rois import load_and_validate


# All image-processing thresholds live here. Initial heuristics, not calibration.
CONFIG = {
    'gaussian_kernel': 5,                 # positive odd size
    'clahe_enabled': True,
    'clahe_clip_limit': 2.0,
    'clahe_grid': [8, 8],
    'threshold_method': 'otsu',            # 'otsu' or 'adaptive'
    'otsu_multiplier': 0.85,              # include more than specular highlights
    'adaptive_block_size': 41,            # odd, clipped to ROI dimensions
    'adaptive_c': -6.0,
    'morph_kernel': 3,                    # small ellipse; avoid joining neighbors
    'opening_iterations': 1,
    'closing_iterations': 1,
    'min_area_px': 40,
    'min_area_short_side_squared': 0.006,
    'max_area_short_side_squared': 1.6,
    'max_area_roi_fraction': 0.65,
    'min_side_px': 5,
    'max_aspect_ratio': 2.4,
    'min_circularity': 0.20,
    'min_solidity': 0.65,
    'min_bbox_fill_fraction': 0.35,        # reject thin diagonal traces in large boxes
    'max_hole_fraction': 0.45,
    'warning_hole_fraction': 0.10,
    'background_ring_radius': 7,
    'min_background_ring_pixels': 20,
    'min_local_contrast_gray': 6.0,
    'border_margin_px': 1,
    'warning_aspect_ratio': 1.8,
    'low_contrast_std': 15.0,
    'low_contrast_percentile_span': 35.0,
    'saturation_gray': 250,
    'warning_saturation_fraction': 0.08,
    'warning_mask_fraction': 0.55,
    'nearby_gap_short_side_fraction': 0.15,
    'threshold_probe_delta': 10,
    'warning_threshold_iou': 0.65,
    'annotation_header_px': 32,            # outside crop; coordinates remain ROI-relative
}

ROOT = Path(__file__).resolve().parents[1]


def validate_config(config):
    for key in ('gaussian_kernel', 'morph_kernel', 'adaptive_block_size'):
        value = config[key]
        if type(value) is not int or value < 1 or value % 2 != 1:
            raise ValueError(f'CONFIG[{key!r}] must be a positive odd integer.')
    if config['adaptive_block_size'] < 3:
        raise ValueError('adaptive_block_size must be at least 3.')
    if config['threshold_method'] not in ('otsu', 'adaptive'):
        raise ValueError('threshold_method must be otsu or adaptive.')
    for key in ('opening_iterations', 'closing_iterations', 'border_margin_px', 'annotation_header_px'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer.')
    if type(config['background_ring_radius']) is not int or config['background_ring_radius'] < 1:
        raise ValueError('background_ring_radius must be a positive integer.')
    grid = config['clahe_grid']
    if len(grid) != 2 or any(type(v) is not int or v < 1 for v in grid):
        raise ValueError('clahe_grid must contain two positive integers.')
    for key, value in config.items():
        if isinstance(value, (int, float)) and not np.isfinite(value):
            raise ValueError(f'{key} must be finite.')
    for key in ('otsu_multiplier', 'clahe_clip_limit', 'max_aspect_ratio',
                'max_area_short_side_squared', 'min_side_px'):
        if config[key] <= 0:
            raise ValueError(f'{key} must be positive.')
    for key in ('min_circularity', 'min_solidity', 'min_bbox_fill_fraction', 'max_hole_fraction',
                'warning_hole_fraction', 'max_area_roi_fraction',
                'warning_saturation_fraction', 'warning_mask_fraction',
                'warning_threshold_iou'):
        if not 0 <= config[key] <= 1:
            raise ValueError(f'{key} must be between 0 and 1.')


def threshold_image(preprocessed, config):
    if config['threshold_method'] == 'otsu':
        otsu, _ = cv2.threshold(preprocessed, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        level = float(np.clip(otsu*config['otsu_multiplier'], 0, 255))
        _, mask = cv2.threshold(preprocessed, level, 255, cv2.THRESH_BINARY)
        probes = [cv2.threshold(preprocessed, float(np.clip(level+delta, 0, 255)),
                                255, cv2.THRESH_BINARY)[1]
                  for delta in (-config['threshold_probe_delta'], config['threshold_probe_delta'])]
        parameters = dict(method='otsu', otsu_level=float(otsu), applied_level=level)
    else:
        short_side = min(preprocessed.shape)
        block = min(config['adaptive_block_size'], short_side if short_side % 2 else short_side-1)
        if block < 3:
            raise ValueError('ROI too small for adaptive thresholding.')
        def adaptive(c):
            return cv2.adaptiveThreshold(preprocessed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, block, c)
        mask = adaptive(config['adaptive_c'])
        probes = [adaptive(config['adaptive_c']+delta)
                  for delta in (-config['threshold_probe_delta'], config['threshold_probe_delta'])]
        parameters = dict(method='adaptive', block_size=block, c=config['adaptive_c'])
    ious = []
    for probe in probes:
        union = np.count_nonzero((probe > 0) | (mask > 0))
        ious.append(float(np.count_nonzero((probe > 0) & (mask > 0))/union) if union else 1.0)
    parameters['threshold_probe_mask_iou'] = ious
    return mask, parameters


def process_roi(crop, roi, config):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (config['gaussian_kernel'],)*2, 0)
    preprocessed = (cv2.createCLAHE(config['clahe_clip_limit'], tuple(config['clahe_grid'])).apply(blurred)
                    if config['clahe_enabled'] else blurred)
    threshold, threshold_parameters = threshold_image(preprocessed, config)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config['morph_kernel'],)*2)
    mask = threshold.copy()
    if config['opening_iterations']:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config['opening_iterations'])
    if config['closing_iterations']:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=config['closing_iterations'])
    height, width = gray.shape
    min_area = max(config['min_area_px'], config['min_area_short_side_squared']*min(width, height)**2)
    max_area = min(config['max_area_short_side_squared']*min(width, height)**2,
                   config['max_area_roi_fraction']*width*height)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    external = [] if hierarchy is None else [i for i, h in enumerate(hierarchy[0]) if h[3] < 0]
    external.sort(key=lambda i: (cv2.boundingRect(contours[i])[1], cv2.boundingRect(contours[i])[0]))
    candidate_mask = np.zeros_like(gray)
    overlay = crop.copy()
    accepted, rejected = [], []
    warnings = []
    std = float(gray.std())
    span = float(np.percentile(gray, 95)-np.percentile(gray, 5))
    saturation = float(np.mean(gray >= config['saturation_gray']))
    foreground_fraction = float(np.mean(mask > 0))
    if std < config['low_contrast_std'] or span < config['low_contrast_percentile_span']:
        warnings.append('LOW_CONTRAST: weak boundaries may cause missed or merged candidates.')
    if saturation > config['warning_saturation_fraction']:
        warnings.append('SATURATION: strong reflections may obscure joint structure.')
    if foreground_fraction > config['warning_mask_fraction']:
        warnings.append('LARGE_FOREGROUND: threshold may include board traces or background.')
    if min(threshold_parameters['threshold_probe_mask_iou']) < config['warning_threshold_iou']:
        warnings.append('THRESHOLD_SENSITIVE: segmentation changes substantially with threshold perturbation.')
    ring_radius = config['background_ring_radius']
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*ring_radius+1,)*2)
    for component_id, contour_index in enumerate(external, 1):
        contour = contours[contour_index]
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        circularity = float(4*np.pi*area/perimeter**2) if perimeter else 0.0
        solidity = area/hull_area if hull_area else 0.0
        aspect = max(w, h)/min(w, h)
        bbox_fill = area/(w*h)
        hole_area = 0.0
        child = int(hierarchy[0][contour_index][2])
        while child >= 0:
            hole_area += cv2.contourArea(contours[child])
            child = int(hierarchy[0][child][0])
        hole_fraction = min(1., hole_area/area) if area else 0.0
        edge = config['border_margin_px']
        touches_border = bool(x <= edge or y <= edge or x+w >= width-edge or y+h >= height-edge)
        reasons = []
        if not min_area <= area <= max_area:
            reasons.append('area_out_of_range')
        if min(w, h) < config['min_side_px']:
            reasons.append('too_thin_or_small')
        if aspect > config['max_aspect_ratio']:
            reasons.append('elongated_trace_like_shape')
        if circularity < config['min_circularity']:
            reasons.append('low_circularity')
        if solidity < config['min_solidity']:
            reasons.append('low_solidity')
        if bbox_fill < config['min_bbox_fill_fraction']:
            reasons.append('sparse_trace_like_shape')
        if hole_fraction > config['max_hole_fraction']:
            reasons.append('large_hole_or_ring_like_shape')
        record = dict(component_id=component_id,
                      bbox_roi=dict(x=x, y=y, width=w, height=h),
                      bbox_aligned_image=dict(x=roi['x']+x, y=roi['y']+y, width=w, height=h),
                      contour_area=area, circularity=circularity, solidity=solidity,
                      aspect_ratio=aspect, bbox_fill_fraction=bbox_fill,
                      hole_fraction=hole_fraction, touches_roi_border=touches_border)
        # Measure local contrast only for components that pass the geometric checks.
        if not reasons:
            component = np.zeros_like(gray)
            cv2.drawContours(component, contours, contour_index, 255, cv2.FILLED)
            foreground = (component > 0) & (mask > 0)
            ring = (cv2.dilate(component, ring_kernel) > 0) & (component == 0) & (mask == 0)
            ring_pixels = int(np.count_nonzero(ring))
            contrast = float(gray[foreground].mean()-gray[ring].mean()) if ring_pixels else None
            record.update(local_contrast_gray=contrast, background_ring_pixels=ring_pixels)
            if ring_pixels < config['min_background_ring_pixels']:
                reasons.append('insufficient_local_background')
            elif contrast < config['min_local_contrast_gray']:
                reasons.append('insufficient_local_contrast')
        if reasons:
            record['rejection_reasons'] = reasons
            rejected.append(record)
            continue
        number = len(accepted)+1
        flags = []
        if touches_border:
            flags.append('ROI_BORDER: candidate may be cropped.')
        if hole_fraction >= config['warning_hole_fraction']:
            flags.append('HOLE_STRUCTURE: via/pad or hollow highlight remains possible.')
        if aspect >= config['warning_aspect_ratio']:
            flags.append('ELONGATED: trace or multiple unresolved joints remains possible.')
        label = f'R{roi["id"]}-{number}'
        record.update(id=number, label=label, warnings=flags)
        accepted.append(record)
        candidate_mask[foreground] = 255
        color = (0, 190, 255) if flags else (0, 255, 0)
        cv2.drawContours(overlay, contours, contour_index, color, 2)
        cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), color, 1)
        tx, ty = min(x, max(0, width-100)), max(15, y-4)
        cv2.putText(overlay, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    nearby_pairs = []
    for i, a in enumerate(accepted):
        for b in accepted[i+1:]:
            aa, bb = a['bbox_roi'], b['bbox_roi']
            dx = max(0, aa['x']-(bb['x']+bb['width']), bb['x']-(aa['x']+aa['width']))
            dy = max(0, aa['y']-(bb['y']+bb['height']), bb['y']-(aa['y']+aa['height']))
            limit = config['nearby_gap_short_side_fraction']*min(aa['width'], aa['height'], bb['width'], bb['height'])
            if np.hypot(dx, dy) <= limit:
                nearby_pairs.append([a['label'], b['label']])
    if nearby_pairs:
        warnings.append('CLOSE_CANDIDATES: neighboring regions need visual review; this is not a bridge verdict.')
    if any(c['warnings'] for c in accepted):
        warnings.append('AMBIGUOUS_CANDIDATES: see per-candidate shape and border warnings.')
    if any(c['contour_area'] >= min_area and
           any(reason in c['rejection_reasons'] for reason in
               ('low_circularity', 'low_solidity', 'sparse_trace_like_shape', 'large_hole_or_ring_like_shape'))
           for c in rejected):
        warnings.append('SHAPE_FILTER_REJECTIONS: trace-like regions removed; irregular or connected solder may also be missed.')
    if not accepted:
        warnings.append('NO_CANDIDATES: does not imply no solder or a defective board.')
    header = config['annotation_header_px']
    if header:
        overlay = cv2.copyMakeBorder(overlay, header, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(overlay, f'ROI #{roi["id"]} | candidates: {len(accepted)}', (4, min(22, header-2)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
    report = dict(roi_id=roi['id'], roi=dict(roi), processing_status='processed',
                  detected_candidate_count=len(accepted), rejected_component_count=len(rejected),
                  visual_review_required=True, quality_verdict=None, warnings=warnings,
                  statistics=dict(gray_std=std, gray_p95_minus_p5=span,
                                  saturated_fraction=saturation, mask_foreground_fraction=foreground_fraction),
                  effective_parameters=dict(min_contour_area=min_area, max_contour_area=max_area,
                                            threshold=threshold_parameters),
                  candidates=accepted, rejected_components=rejected, nearby_candidate_pairs=nearby_pairs,
                  detection_image_top_padding_px=header)
    return {'01_original': crop, '02_gray': gray, '03_preprocessed': preprocessed,
            '04_threshold': threshold, '05_candidate_mask': candidate_mask,
            '06_detections': overlay, '04b_morphology_mask': mask}, report


def make_montage(results):
    cell_w, cell_h, columns = 520, 340, 3
    montage = np.full((((len(results)+columns-1)//columns)*cell_h, columns*cell_w, 3), 28, np.uint8)
    for i, (images, report) in enumerate(results):
        left, top = (i % columns)*cell_w, (i//columns)*cell_h
        image = images['06_detections']
        h, w = image.shape[:2]
        scale = min(1., (cell_w-24)/w, (cell_h-90)/h)
        preview = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        ph, pw = preview.shape[:2]
        px, py = left+(cell_w-pw)//2, top+75+(cell_h-90-ph)//2
        montage[py:py+ph, px:px+pw] = preview
        count = report['detected_candidate_count']
        lines = [f'ROI #{report["roi_id"]} | candidates: {count if count is not None else "ERROR"}',
                 f'{report["roi"]["width"]} x {report["roi"]["height"]} px | warnings: {len(report["warnings"])} | visual review required']
        for j, line in enumerate(lines):
            cv2.putText(montage, line, (left+10, top+24+j*24), cv2.FONT_HERSHEY_SIMPLEX,
                        .53, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(montage, (left, top), (left+cell_w-1, top+cell_h-1), (80, 80, 80), 1)
    return montage


def run_experiment(json_path, output_root, config=None):
    config = copy.deepcopy(CONFIG if config is None else config)
    validate_config(config)
    source, image, rois = load_and_validate(json_path)
    if len(rois) != 9 or {roi['id'] for roi in rois} != set(range(1, 10)):
        raise ValueError('This experiment requires exactly nine saved ROIs with unique IDs 1..9. No ROIs were added.')
    json_path = Path(json_path).resolve()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    json_hash = hashlib.sha256(json_path.read_bytes()).hexdigest()
    now = datetime.now().astimezone()
    board_name = source.parent.parent.name if source.stem == '07_board_aligned' else source.stem
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
    results = []
    for roi in rois:
        x, y, w, h = (roi[key] for key in ('x', 'y', 'width', 'height'))
        crop = image[y:y+h, x:x+w].copy()
        try:
            images, report = process_roi(crop, roi, config)
        except (ValueError, cv2.error) as exc:
            # Keep a visible entry for failures and still attempt every other ROI.
            images = {'01_original': crop, '06_detections': crop.copy()}
            report = dict(roi_id=roi['id'], roi=dict(roi), processing_status='processing_error',
                          detected_candidate_count=None, visual_review_required=True, quality_verdict=None,
                          warnings=[f'PROCESSING_ERROR: {exc}'], candidates=[])
        results.append((images, report))
    output.mkdir(parents=True, exist_ok=False)
    for images, report in results:
        roi_output = output/f'roi_{report["roi_id"]:03d}'
        roi_output.mkdir()
        for name, pixels in images.items():
            write_image(roi_output/f'{name}.png', pixels)
        print(f'ROI #{report["roi_id"]}: {report["processing_status"]}; '
              f'candidates={report["detected_candidate_count"]}; warnings={len(report["warnings"])}')
        for warning in report['warnings']:
            print(f'  {warning}')
    write_image(output/'all_rois_detections.png', make_montage(results))
    errors = sum(r['processing_status'] != 'processed' for _, r in results)
    report = dict(schema_version=1, experiment='traditional_opencv_solder_candidates',
                  created_at=now.isoformat(), source_image=str(source), source_sha256=source_hash,
                  roi_json=str(json_path), roi_json_sha256=json_hash,
                  image_width=image.shape[1], image_height=image.shape[0],
                  coordinate_convention='pixels; top-left origin; exclusive right/bottom edges',
                  config=config, opencv_version=cv2.__version__, numpy_version=np.__version__,
                  requested_roi_count=9, attempted_roi_count=len(results), processing_error_count=errors,
                  total_candidate_count=sum(r['detected_candidate_count'] or 0 for _, r in results),
                  visual_review_required=True, quality_verdict=None,
                  limitations=[
                      'Uncalibrated heuristic candidates; no measured precision/recall or probability.',
                      'Brightness, shape and local contrast do not establish material identity.',
                      'Traces, pads, vias and reflections may remain; dark or irregular solder may be missed.',
                      'One candidate can contain several joints; one joint can yield several candidates.',
                      'No forced splitting or expected joint count; no OK/NG or defect classification.',
                      'Green indicates a retained candidate, not OK; amber indicates candidate warnings.',
                      'Montage previews are scaled; individual ROI coordinates use full-resolution source pixels.',
                      'Detection images have a top title margin; add detection_image_top_padding_px to ROI y to locate display pixels.',
                  ], rois=[r for _, r in results])
    (output/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Results: {output}')
    print('All nine ROIs attempted. Candidate counts are not solder-quality verdicts.')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rois', type=Path, required=True, help='Saved manual rois.json containing IDs 1..9.')
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_detection')
    args = parser.parse_args()
    try:
        _, report = run_experiment(args.rois, args.output_root)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 2 if report['processing_error_count'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
