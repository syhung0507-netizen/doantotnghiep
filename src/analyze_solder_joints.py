"""Measure segmentation features on 34 real solder ROI crops; no quality labels.

python -B src/analyze_solder_joints.py --crop-report path/to/crop_report.json
Add --prepare-bridge-review to list geometrically nearby ROI pairs for human
review. Adjacency and solder bridges are NOT established by this list.

All measurements use original pixel resolution. Each run creates a new folder.
Bright masks are segmentation hypotheses, not verified solder-material masks.
"""
import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from inspect_individual_solder_rois import load_inputs
from pcb_outline import read_image, write_image


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('otsu', 'clahe_otsu', 'adaptive')
# Initial measurement settings, not thresholds for solder-quality classification.
CONFIG = {
    'gaussian_kernel': 3,
    'clahe_clip_limit': 2.0,
    'clahe_grid': [4, 4],
    'adaptive_block_size': 31,
    'adaptive_c': -4.0,
    'morph_kernel': 3,
    'opening_iterations': 1,
    'closing_iterations': 1,
    'min_component_pixels': 4,
    'background_ring_radius': 5,
    'min_background_pixels': 20,
    'saturation_gray': 250,
    'warning_saturation_fraction': 0.05,
    'warning_gray_std': 15.0,
    'warning_percentile_span': 35.0,
    'warning_min_mask_fraction': 0.01,
    'warning_max_mask_fraction': 0.90,
    'warning_component_count': 3,
    'threshold_probe_delta': 5.0,
    'warning_threshold_iou': 0.65,
    'warning_method_iou': 0.40,
    'bridge_nearest_neighbors': 2,
    'bridge_max_normalized_center_distance': 2.5,
    'bridge_context_padding_px': 8,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_reference(value, parent):
    if not isinstance(value, str) or not value:
        raise ValueError('Missing or invalid input path in crop report.')
    path = Path(value)
    return (path if path.is_absolute() else parent/path).resolve()


def validate_config(config):
    for key in ('gaussian_kernel', 'morph_kernel', 'adaptive_block_size'):
        if type(config[key]) is not int or config[key] < 1 or config[key] % 2 != 1:
            raise ValueError(f'{key} must be a positive odd integer.')
    if config['adaptive_block_size'] < 3:
        raise ValueError('adaptive_block_size must be at least 3.')
    for key in ('opening_iterations', 'closing_iterations', 'min_component_pixels',
                'background_ring_radius', 'min_background_pixels', 'bridge_nearest_neighbors',
                'bridge_context_padding_px'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer.')
    if config['background_ring_radius'] < 1 or config['min_component_pixels'] < 1:
        raise ValueError('Ring radius and minimum component pixels must be positive.')
    if len(config['clahe_grid']) != 2 or any(type(v) is not int or v < 1 for v in config['clahe_grid']):
        raise ValueError('clahe_grid must contain two positive integers.')
    for key, value in config.items():
        if isinstance(value, (int, float)) and not np.isfinite(value):
            raise ValueError(f'{key} must be finite.')
    if config['clahe_clip_limit'] <= 0 or config['threshold_probe_delta'] <= 0:
        raise ValueError('CLAHE clip limit and threshold probe delta must be positive.')
    for key in ('warning_saturation_fraction', 'warning_min_mask_fraction',
                'warning_max_mask_fraction', 'warning_threshold_iou', 'warning_method_iou'):
        if not 0 <= config[key] <= 1:
            raise ValueError(f'{key} must be in [0,1].')


def load_verified_crops(report_path):
    """Recheck report provenance and all 34 actual PNGs before creating output."""
    report_path = Path(report_path).resolve()
    document = json.loads(report_path.read_text(encoding='utf-8-sig'))
    if not isinstance(document, dict) or document.get('operation') != 'crop_individual_solder_rois':
        raise ValueError('Expected a crop_individual_solder_rois report.')
    roi_json = resolve_reference(document.get('roi_json'), report_path.parent)
    roi_json, source, overlay, board, rois = load_inputs(roi_json)
    if resolve_reference(document.get('source_image'), report_path.parent) != source:
        raise ValueError('Crop report source_image differs from the saved ROI source.')
    if document.get('roi_json_sha256') != sha256(roi_json) or document.get('source_sha256') != sha256(source):
        raise ValueError('Crop report source or ROI JSON SHA-256 mismatch.')
    if (document.get('image_width'), document.get('image_height')) != (board.shape[1], board.shape[0]):
        raise ValueError('Crop report image dimensions differ from the actual board.')
    records = document.get('rois')
    if (document.get('roi_count') != 34 or document.get('saved_crop_count') != 34 or
            not isinstance(records, list) or len(records) != 34):
        raise ValueError('Crop report must reference exactly 34 saved crops.')
    if any(not isinstance(r, dict) or type(r.get('id')) is not int for r in records):
        raise ValueError('Each crop record must have an integer ID.')
    if sorted(r['id'] for r in records) != list(range(1, 35)):
        raise ValueError('Crop report IDs must be unique and cover 1..34.')
    records = sorted(records, key=lambda r: r['id'])
    inputs = []
    seen_paths = set()
    for roi, record in zip(rois, records):
        keys = ('id', 'x', 'y', 'width', 'height')
        if any(type(record.get(k)) is not int or record[k] != roi[k] for k in keys):
            raise ValueError(f'ROI #{roi["id"]}: report coordinates differ from the ROI JSON.')
        path = resolve_reference(record.get('output_image'), report_path.parent)
        if path in seen_paths:
            raise ValueError(f'Duplicate crop image path: {path}')
        seen_paths.add(path)
        crop = read_image(path)
        x, y, w, h = (roi[k] for k in ('x', 'y', 'width', 'height'))
        if (record.get('crop_width'), record.get('crop_height')) != (w, h):
            raise ValueError(f'ROI #{roi["id"]}: recorded crop dimensions are invalid.')
        if not np.array_equal(crop, board[y:y+h, x:x+w]):
            raise ValueError(f'ROI #{roi["id"]}: crop pixels differ from the aligned source: {path}')
        inputs.append(dict(roi=roi, path=path, image=crop, sha256=sha256(path)))
    provenance = dict(crop_report=str(report_path), crop_report_sha256=sha256(report_path),
                      roi_json=str(roi_json), roi_json_sha256=sha256(roi_json),
                      source_image=str(source), source_sha256=sha256(source),
                      source_overlay=str(overlay), image_width=board.shape[1], image_height=board.shape[0],
                      all_34_crop_pixels_match_source=True)
    return provenance, board, inputs


def mask_iou(a, b):
    union = np.count_nonzero((a > 0) | (b > 0))
    return float(np.count_nonzero((a > 0) & (b > 0))/union) if union else 1.0


def clean_mask(mask, config):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config['morph_kernel'],)*2)
    cleaned = mask.copy()
    if config['opening_iterations']:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=config['opening_iterations'])
    if config['closing_iterations']:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=config['closing_iterations'])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= config['min_component_pixels']).astype(np.uint8)*255
    return keep[labels]


def segment(gray, method, config):
    blurred = cv2.GaussianBlur(gray, (config['gaussian_kernel'],)*2, 0)
    preprocessed = (cv2.createCLAHE(config['clahe_clip_limit'], tuple(config['clahe_grid'])).apply(blurred)
                    if method == 'clahe_otsu' else blurred)
    delta = config['threshold_probe_delta']
    if method in ('otsu', 'clahe_otsu'):
        level, raw = cv2.threshold(preprocessed, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        probes = [cv2.threshold(preprocessed, float(np.clip(level+d, 0, 255)), 255, cv2.THRESH_BINARY)[1]
                  for d in (-delta, delta)]
        params = dict(threshold_type='global_otsu', threshold_level=float(level))
    else:
        shortest = min(gray.shape)
        block = min(config['adaptive_block_size'], shortest if shortest % 2 else shortest-1)
        if block < 3:
            raise ValueError('ROI too small for adaptive thresholding.')
        def adaptive(c):
            return cv2.adaptiveThreshold(preprocessed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, block, c)
        raw = adaptive(config['adaptive_c'])
        probes = [adaptive(config['adaptive_c']+d) for d in (-delta, delta)]
        params = dict(threshold_type='adaptive_gaussian', block_size=block, c=config['adaptive_c'])
    mask = clean_mask(raw, config)
    params['probe_delta'] = delta
    params['probe_mask_iou'] = [mask_iou(mask, clean_mask(p, config)) for p in probes]
    return preprocessed, raw, mask, params


def measure(gray, mask, roi, method, params, config):
    height, width = gray.shape
    pixel_area = int(np.count_nonzero(mask))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    row = dict(roi_id=roi['id'], method=method, processing_status='processed',
               roi_width=width, roi_height=height, roi_area_px=width*height,
               segmented_area_px=pixel_area, segmented_area_ratio=pixel_area/(width*height),
               component_count=count-1, gray_mean=float(gray.mean()), gray_std=float(gray.std()),
               gray_p05=float(np.percentile(gray, 5)), gray_p95=float(np.percentile(gray, 95)),
               near_saturation_ratio=float(np.mean(gray >= config['saturation_gray'])),
               laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
               threshold_probe_min_iou=min(params['probe_mask_iou']),
               largest_component_area_px=0, largest_component_area_ratio=0.,
               largest_outer_contour_area_px2=None, largest_outer_perimeter_px=None,
               largest_circularity=None, largest_solidity=None, largest_one_minus_solidity=None,
               largest_hole_area_ratio=None, largest_aspect_ratio=None,
               largest_touches_roi_border=None, largest_centroid_roi_x=None, largest_centroid_roi_y=None,
               largest_centroid_board_x=None, largest_centroid_board_y=None,
               foreground_mean_gray=None, background_ring_mean_gray=None,
               foreground_minus_ring_gray=None, background_ring_pixels=0)
    warnings = []
    if row['gray_std'] < config['warning_gray_std'] or row['gray_p95']-row['gray_p05'] < config['warning_percentile_span']:
        warnings.append('LOW_CONTRAST')
    if row['near_saturation_ratio'] > config['warning_saturation_fraction']:
        warnings.append('NEAR_SATURATION')
    if pixel_area == 0:
        warnings.append('EMPTY_MASK')
    elif row['segmented_area_ratio'] < config['warning_min_mask_fraction']:
        warnings.append('VERY_SMALL_MASK')
    if row['segmented_area_ratio'] > config['warning_max_mask_fraction']:
        warnings.append('NEAR_FULL_ROI_MASK')
    if count-1 > config['warning_component_count']:
        warnings.append('FRAGMENTED_MASK')
    if row['threshold_probe_min_iou'] < config['warning_threshold_iou']:
        warnings.append('THRESHOLD_SENSITIVE')
    if pixel_area:
        radius = config['background_ring_radius']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        ring = (cv2.dilate(mask, kernel) > 0) & (mask == 0)
        ring_pixels = int(np.count_nonzero(ring))
        row.update(foreground_mean_gray=float(gray[mask > 0].mean()), background_ring_pixels=ring_pixels)
        if ring_pixels >= config['min_background_pixels']:
            row['background_ring_mean_gray'] = float(gray[ring].mean())
            row['foreground_minus_ring_gray'] = row['foreground_mean_gray']-row['background_ring_mean_gray']
        else:
            warnings.append('INSUFFICIENT_BACKGROUND_RING')
        largest = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = map(int, stats[largest])
        cx, cy = map(float, centroids[largest])
        touches = x == 0 or y == 0 or x+w == width or y+h == height
        row.update(largest_component_area_px=area, largest_component_area_ratio=area/(width*height),
                   largest_aspect_ratio=max(w, h)/min(w, h), largest_touches_roi_border=bool(touches),
                   largest_centroid_roi_x=cx, largest_centroid_roi_y=cy,
                   largest_centroid_board_x=roi['x']+cx, largest_centroid_board_y=roi['y']+cy)
        if touches:
            warnings.append('LARGEST_COMPONENT_TOUCHES_ROI_BORDER')
        component = ((labels == largest)*255).astype(np.uint8)
        contours, hierarchy = cv2.findContours(component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        external = [i for i, hinfo in enumerate(hierarchy[0]) if hinfo[3] < 0]
        idx = max(external, key=lambda i: cv2.contourArea(contours[i]))
        contour = contours[idx]
        outer_area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        hole_area = 0.
        child = int(hierarchy[0][idx][2])
        while child >= 0:
            hole_area += cv2.contourArea(contours[child])
            child = int(hierarchy[0][child][0])
        row.update(largest_outer_contour_area_px2=outer_area, largest_outer_perimeter_px=perimeter,
                   largest_circularity=4*np.pi*outer_area/perimeter**2 if perimeter else None,
                   largest_solidity=outer_area/hull_area if hull_area else None,
                   largest_one_minus_solidity=1-outer_area/hull_area if hull_area else None,
                   largest_hole_area_ratio=hole_area/outer_area if outer_area else None)
    row['warnings'] = warnings
    return row


def annotated(crop, mask):
    result = crop.copy()
    selected = mask > 0
    if np.any(selected):
        tint = np.full_like(crop, (255, 180, 0))
        blended = cv2.addWeighted(crop, .70, tint, .30, 0)
        result[selected] = blended[selected]
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (255, 230, 0), 1)
    return result


def make_montage(results, method):
    columns, cell_w, cell_h = 6, 250, 250
    canvas = np.full((((len(results)+columns-1)//columns)*cell_h, columns*cell_w, 3), 25, np.uint8)
    for i, result in enumerate(results):
        left, top = (i % columns)*cell_w, (i//columns)*cell_h
        entry = result['methods'][method]
        image = entry.get('overlay', result['crop'])
        h, w = image.shape[:2]
        scale = min(1., (cell_w-20)/w, (cell_h-85)/h)
        preview = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        ph, pw = preview.shape[:2]
        x, y = left+(cell_w-pw)//2, top+70+(cell_h-85-ph)//2
        canvas[y:y+ph, x:x+pw] = preview
        row = entry['features']
        label = (f'area={row["segmented_area_ratio"]:.3f} | warnings={len(row["warnings"])}'
                 if row['processing_status'] == 'processed' else 'PROCESSING ERROR')
        for j, line in enumerate((f'ROI {result["roi"]["id"]:02d} | {method}', label)):
            cv2.putText(canvas, line, (left+8, top+23+22*j), cv2.FONT_HERSHEY_SIMPLEX,
                        .44, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, top), (left+cell_w-1, top+cell_h-1), (75, 75, 75), 1)
    return canvas


def prepare_bridge_pairs(inputs, board_shape, config):
    """Geometry-only suggestions; never segment bridges or claim pin adjacency."""
    centers = np.array([[r['roi']['x']+r['roi']['width']/2,
                         r['roi']['y']+r['roi']['height']/2] for r in inputs])
    sizes = np.array([np.sqrt(r['roi']['width']*r['roi']['height']) for r in inputs])
    proposed = set()
    for i in range(len(inputs)):
        distances = np.linalg.norm(centers-centers[i], axis=1)
        for j in np.argsort(distances)[1:config['bridge_nearest_neighbors']+1]:
            normalized = distances[j]/((sizes[i]+sizes[j])/2)
            if normalized <= config['bridge_max_normalized_center_distance']:
                proposed.add(tuple(sorted((i, int(j)))))
    pairs = []
    height, width = board_shape[:2]
    pad = config['bridge_context_padding_px']
    for i, j in sorted(proposed):
        a, b = inputs[i]['roi'], inputs[j]['roi']
        x = max(0, min(a['x'], b['x'])-pad)
        y = max(0, min(a['y'], b['y'])-pad)
        right = min(width, max(a['x']+a['width'], b['x']+b['width'])+pad)
        bottom = min(height, max(a['y']+a['height'], b['y']+b['height'])+pad)
        overlap = (min(a['x']+a['width'], b['x']+b['width']) > max(a['x'], b['x']) and
                   min(a['y']+a['height'], b['y']+b['height']) > max(a['y'], b['y']))
        pairs.append(dict(roi_ids=[a['id'], b['id']],
                          center_distance_px=float(np.linalg.norm(centers[i]-centers[j])),
                          normalized_center_distance=float(np.linalg.norm(centers[i]-centers[j])/((sizes[i]+sizes[j])/2)),
                          context_bbox_aligned_image=dict(x=x, y=y, width=right-x, height=bottom-y),
                          roi_boxes_overlap=bool(overlap), adjacency_verified=False, bridge_verdict=None))
    return dict(method='nearest_roi_box_centers_with_distance_gate',
                coordinate_space='full_resolution_aligned_image', pair_count=len(pairs),
                limitations='ROI centers approximate locations only. Physical adjacency requires human review. '
                            'These are proposed context windows, not new solder ROIs. No bridge detection performed.',
                pairs=pairs)


def run_analysis(crop_report, output_root, bridge_review=False, config=None):
    config = copy.deepcopy(CONFIG if config is None else config)
    validate_config(config)
    provenance, board, inputs = load_verified_crops(crop_report)
    results = []
    for item in inputs:
        crop, roi = item['image'], item['roi']
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        result = dict(roi=roi, crop=crop, gray=gray, methods={})
        for method in METHODS:
            try:
                prepared, raw, mask, params = segment(gray, method, config)
                features = measure(gray, mask, roi, method, params, config)
                result['methods'][method] = dict(preprocessed=prepared, threshold=raw, mask=mask,
                                                 overlay=annotated(crop, mask), parameters=params, features=features)
            except (ValueError, cv2.error) as exc:
                result['methods'][method] = dict(features=dict(roi_id=roi['id'], method=method,
                    processing_status='processing_error', warnings=['PROCESSING_ERROR'], error=str(exc)))
        comparison = {}
        for a, b in combinations(METHODS, 2):
            ea, eb = result['methods'][a], result['methods'][b]
            if 'mask' in ea and 'mask' in eb:
                value = mask_iou(ea['mask'], eb['mask'])
                comparison[f'{a}_vs_{b}'] = value
                if value < config['warning_method_iou']:
                    for entry in (ea, eb):
                        if 'METHOD_DISAGREEMENT' not in entry['features']['warnings']:
                            entry['features']['warnings'].append('METHOD_DISAGREEMENT')
        result['method_mask_iou'] = comparison
        results.append(result)
    source = Path(provenance['source_image'])
    board_name = source.parent.parent.name if source.stem == '07_board_aligned' else source.stem
    now = datetime.now().astimezone()
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    rows, roi_reports = [], []
    for item, result in zip(inputs, results):
        folder = output/f'ROI_{result["roi"]["id"]:02d}'
        folder.mkdir()
        write_image(folder/'original.png', result['crop'])
        write_image(folder/'gray.png', result['gray'])
        method_reports = {}
        for method, entry in result['methods'].items():
            files = {}
            for stage in ('preprocessed', 'threshold', 'mask', 'overlay'):
                if stage in entry:
                    path = folder/f'{method}_{stage}.png'
                    write_image(path, entry[stage])
                    files[stage] = str(path)
            entry['features'].update(input_crop=str(item['path']), input_crop_sha256=item['sha256'])
            rows.append(entry['features'])
            method_reports[method] = dict(features=entry['features'],
                                         effective_parameters=entry.get('parameters'), output_files=files)
        success = all(e['features']['processing_status'] == 'processed' for e in result['methods'].values())
        roi_reports.append(dict(roi=result['roi'], all_methods_successful=success,
                                method_mask_iou=result['method_mask_iou'], methods=method_reports))
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    csv_path = output/'features.csv'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'warnings': ';'.join(row['warnings'])})
    montages = {}
    for method in METHODS:
        path = output/f'montage_{method}.png'
        write_image(path, make_montage(results, method))
        montages[method] = str(path)
    bridge_report_path = None
    if bridge_review:
        folder = output/'bridge_review'
        folder.mkdir()
        pairs = prepare_bridge_pairs(inputs, board.shape, config)
        pairs['source_image'] = provenance['source_image']
        bridge_report_path = folder/'pairs.json'
        bridge_report_path.write_text(json.dumps(pairs, indent=2, allow_nan=False), encoding='utf-8')
    successful = sum(r['all_methods_successful'] for r in roi_reports)
    method_counts = {method: dict(successful=sum(r['methods'][method]['features']['processing_status'] == 'processed'
                                                 for r in roi_reports),
                                errors=sum(r['methods'][method]['features']['processing_status'] != 'processed'
                                           for r in roi_reports)) for method in METHODS}
    report = dict(schema_version=1, operation='solder_segmentation_feature_experiment',
                  created_at=now.isoformat(), inputs=provenance, config=config,
                  python_note='Run with python -B to avoid writing bytecode into existing source directories.',
                  opencv_version=cv2.__version__, numpy_version=np.__version__,
                  roi_count=34, successful_roi_count=successful, error_roi_count=34-successful,
                  method_counts=method_counts, feature_row_count=len(rows),
                  features_csv=str(csv_path), montages=montages,
                  bridge_review_pairs=str(bridge_report_path) if bridge_report_path else None,
                  quality_classification_performed=False, best_method_selected=False,
                  bridge_detection_performed=False,
                  feature_definitions={
                      'segmented_area_px': 'Nonzero cleaned-mask pixels across all retained components.',
                      'segmented_area_ratio': 'Segmented pixels / complete ROI area, including user-selected background.',
                      'largest_outer_contour_area_px2': 'Largest component outer contour area; differs from pixel count and includes internal holes.',
                      'largest_circularity': '4*pi*outer_contour_area / outer_perimeter^2; no defect meaning assigned.',
                      'largest_solidity': 'Outer contour area / convex hull area; internal holes described separately.',
                      'largest_one_minus_solidity': 'Geometric descriptor 1-solidity, not a quality score.',
                      'largest_hole_area_ratio': 'Sum of internal hole contour areas / outer contour area.',
                      'near_saturation_ratio': 'Fraction of original grayscale pixels >= configured threshold; not proof of solder.',
                      'foreground_minus_ring_gray': 'Original grayscale foreground mean minus surrounding background-ring mean; null if unavailable.',
                      'laplacian_variance': 'Original grayscale Laplacian variance; texture/contrast dependent, not a calibrated focus or quality score.',
                      'threshold_probe_min_iou': 'Minimum cleaned-mask IoU after +/- configured threshold (or adaptive C) perturbation.',
                      'method_mask_iou': 'Overlap between method masks; agreement is not correctness.',
                  },
                  limitations=[
                      'No confirmed good/bad examples or validated classification thresholds available.',
                      'Bright masks may contain traces, pads, vias, background or reflections; dark solder may be omitted.',
                      'Gaussian filtering and morphology can remove details or merge nearby regions.',
                      'Measurements use full-resolution pixels; montage resizing is only for display.',
                      'No best method selected, no material identity inferred, no measured accuracy claimed.',
                      'Warning thresholds describe measurement limitations, never OK/NG or specific solder defects.',
                      'Bridge review lists geometric neighbor suggestions only; neither physical adjacency nor bridges are confirmed.',
                  ],
                  reference_collection_plan=[
                      'Capture multiple boards and repeated images with fixed camera, lens, exposure, lighting and alignment.',
                      'Have a qualified reviewer confirm individual joints and actual adjacent-pin pairs.',
                      'Include confirmed normal and abnormal examples plus uncertain cases, retaining original source images.',
                      'Split calibration and evaluation data by board/session to avoid evaluating on near-duplicate calibration images.',
                  ], rois=roi_reports)
    (output/'analysis_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Output: {output}\nROIs successful: {successful}; ROIs with errors: {34-successful}')
    for method, counts in method_counts.items():
        print(f'{method}: {counts["successful"]} successful; {counts["errors"]} errors')
    print(f'Feature rows: {len(rows)}; no quality labels, best-method selection or bridge verdicts.')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--crop-report', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_analysis')
    parser.add_argument('--prepare-bridge-review', action='store_true', help='List geometric neighbor pairs only; no bridge conclusion.')
    args = parser.parse_args()
    try:
        _, report = run_analysis(args.crop_report, args.output_root, args.prepare_bridge_review)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 2 if report['error_roi_count'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
