"""Summarize existing segmentation measurements, not solder quality.

python -B src/evaluate_solder_segmentation.py --analysis-dir path/to/analysis_run

Uses warning thresholds from the existing analysis_report.json. Does not rerun
segmentation, rank methods, infer material identity, or assign defect labels.
Every evaluation creates an exclusive timestamped output directory.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import read_image, write_image


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('otsu', 'clahe_otsu', 'adaptive')
CORE_REASONS = ('EMPTY_MASK', 'NEAR_FULL_ROI_MASK', 'FRAGMENTED_MASK',
                'LARGEST_COMPONENT_TOUCHES_ROI_BORDER', 'THRESHOLD_SENSITIVE')
STAT_METRICS = ('segmented_area_ratio', 'component_count', 'largest_circularity',
                'largest_solidity', 'gray_std', 'near_saturation_ratio',
                'foreground_minus_ring_gray', 'threshold_probe_min_iou')
SHORT_CODES = {
    'EMPTY_MASK': 'EMPTY', 'VERY_SMALL_MASK': 'SMALL', 'NEAR_FULL_ROI_MASK': 'FULL',
    'FRAGMENTED_MASK': 'FRAG', 'LARGEST_COMPONENT_TOUCHES_ROI_BORDER': 'BORDER',
    'THRESHOLD_SENSITIVE': 'SENSITIVE', 'METHOD_DISAGREEMENT': 'DISAGREE',
    'LOW_CONTRAST': 'LOW CONTRAST', 'NEAR_SATURATION': 'SATURATION',
    'INSUFFICIENT_BACKGROUND_RING': 'NO BACKGROUND', 'PROCESSING_ERROR': 'ERROR',
    'WARNING_RULE_MISMATCH': 'RULE MISMATCH',
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path, parent):
    if not isinstance(path, str) or not path:
        raise ValueError('Missing input file path.')
    p = Path(path)
    return (p if p.is_absolute() else parent/p).resolve()


def warning_reasons(features, config, method_ious):
    """Reproduce measurement warning rules using the recorded configuration."""
    if features['processing_status'] != 'processed':
        return ['PROCESSING_ERROR']
    f, c = features, config
    reasons = []
    if f['gray_std'] < c['warning_gray_std'] or f['gray_p95']-f['gray_p05'] < c['warning_percentile_span']:
        reasons.append('LOW_CONTRAST')
    if f['near_saturation_ratio'] > c['warning_saturation_fraction']:
        reasons.append('NEAR_SATURATION')
    if f['segmented_area_px'] == 0:
        reasons.append('EMPTY_MASK')
    elif f['segmented_area_ratio'] < c['warning_min_mask_fraction']:
        reasons.append('VERY_SMALL_MASK')
    if f['segmented_area_ratio'] > c['warning_max_mask_fraction']:
        reasons.append('NEAR_FULL_ROI_MASK')
    if f['component_count'] > c['warning_component_count']:
        reasons.append('FRAGMENTED_MASK')
    if f['threshold_probe_min_iou'] < c['warning_threshold_iou']:
        reasons.append('THRESHOLD_SENSITIVE')
    if f['segmented_area_px'] > 0 and f['background_ring_pixels'] < c['min_background_pixels']:
        reasons.append('INSUFFICIENT_BACKGROUND_RING')
    if f['largest_touches_roi_border'] is True:
        reasons.append('LARGEST_COMPONENT_TOUCHES_ROI_BORDER')
    if any(value < c['warning_method_iou'] for value in method_ious):
        reasons.append('METHOD_DISAGREEMENT')
    return sorted(reasons)


def load_analysis(directory):
    directory = Path(directory).resolve()
    report_path = directory/'analysis_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8-sig'))
    if report.get('operation') != 'solder_segmentation_feature_experiment' or report.get('roi_count') != 34:
        raise ValueError('Expected the existing 34-ROI solder segmentation analysis report.')
    csv_path = reference(report['features_csv'], directory)
    with csv_path.open(encoding='utf-8-sig', newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    if len(csv_rows) != 102:
        raise ValueError(f'Expected 102 CSV rows; found {len(csv_rows)}.')
    csv_by_key = {}
    for row in csv_rows:
        key = (int(row['roi_id']), row['method'])
        if key in csv_by_key:
            raise ValueError(f'Duplicate CSV ROI/method: {key}')
        csv_by_key[key] = row
    expected = {(i, m) for i in range(1, 35) for m in METHODS}
    if set(csv_by_key) != expected:
        raise ValueError('CSV must contain each ROI ID 1..34 exactly once for each method.')
    rois = report['rois']
    if len(rois) != 34 or sorted(r['roi']['id'] for r in rois) != list(range(1, 35)):
        raise ValueError('JSON ROI IDs must be unique and cover 1..34.')
    # Read the three supplied montages as part of input verification.
    montage_inputs = {}
    for method in METHODS:
        p = reference(report['montages'][method], directory)
        pixels = read_image(p)
        montage_inputs[method] = dict(path=str(p), sha256=file_hash(p),
                                     width=pixels.shape[1], height=pixels.shape[0])
    rows, images = [], {}
    for entry in sorted(rois, key=lambda r: r['roi']['id']):
        roi_id = entry['roi']['id']
        for method in METHODS:
            detail = entry['methods'][method]
            features = detail['features']
            if (features['roi_id'], features['method']) != (roi_id, method):
                raise ValueError(f'JSON feature key mismatch for ROI {roi_id}/{method}.')
            csv_row = csv_by_key[(roi_id, method)]
            # Compare every recorded CSV field to its JSON representation, including warnings.
            for key, value in csv_row.items():
                target = features.get(key)
                expected_value = ';'.join(target) if key == 'warnings' else '' if target is None else str(target)
                if value != expected_value:
                    raise ValueError(f'CSV/JSON mismatch: ROI {roi_id}/{method}, field {key}.')
            for key, value in features.items():
                if isinstance(value, (int, float)) and not np.isfinite(value):
                    raise ValueError(f'Nonfinite feature: ROI {roi_id}/{method}, {key}.')
            involved_ious = [value for name, value in entry['method_mask_iou'].items()
                             if method in name.split('_vs_')]
            if features['processing_status'] == 'processed' and len(involved_ious) != 2:
                # Missing comparisons need review, not an assumption of agreement.
                other_success = sum(e['features']['processing_status'] == 'processed'
                                    for e in entry['methods'].values())
                if len(involved_ious) != other_success-1:
                    raise ValueError(f'Missing method comparison for ROI {roi_id}/{method}.')
            derived = warning_reasons(features, report['config'], involved_ious)
            stored = sorted(set(features['warnings']))
            reasons = sorted(set(derived) | set(stored))
            mismatch = derived != stored
            if mismatch:
                reasons.append('WARNING_RULE_MISMATCH')
            row = dict(features)
            row.update(stored_warnings=stored, derived_warnings=derived,
                       warning_rule_mismatch=mismatch, review_reasons=sorted(reasons),
                       review_required=bool(reasons),
                       core_review_reasons=[reason for reason in reasons if reason in CORE_REASONS])
            rows.append(row)
            original_path = reference(features['input_crop'], directory)
            original = read_image(original_path)
            if file_hash(original_path) != features['input_crop_sha256']:
                raise ValueError(f'Input crop SHA-256 mismatch: ROI {roi_id}/{method}.')
            mask = overlay = None
            if features['processing_status'] == 'processed':
                mask = read_image(reference(detail['output_files']['mask'], directory))
                overlay = read_image(reference(detail['output_files']['overlay'], directory))
                if original.shape != mask.shape or overlay.shape != original.shape:
                    raise ValueError(f'Image dimensions mismatch: ROI {roi_id}/{method}.')
                if set(np.unique(mask)).difference({0, 255}) or not np.array_equal(mask[:,:,0], mask[:,:,1]) or not np.array_equal(mask[:,:,0], mask[:,:,2]):
                    raise ValueError(f'Mask is not binary grayscale: ROI {roi_id}/{method}.')
                if int(np.count_nonzero(mask[:,:,0])) != features['segmented_area_px']:
                    raise ValueError(f'Mask area differs from recorded metric: ROI {roi_id}/{method}.')
                if not np.isclose(features['segmented_area_ratio'], features['segmented_area_px']/(original.shape[0]*original.shape[1])):
                    raise ValueError(f'Mask ratio inconsistent: ROI {roi_id}/{method}.')
            images[(roi_id, method)] = (original, mask, overlay)
    provenance = dict(analysis_directory=str(directory), analysis_report=str(report_path),
                      analysis_report_sha256=file_hash(report_path), features_csv=str(csv_path),
                      features_csv_sha256=file_hash(csv_path), input_montages=montage_inputs,
                      csv_json_consistent=True, masks_match_recorded_areas=True)
    return report, rows, images, provenance


def statistics(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return dict(count=0, min=None, median=None, mean=None, max=None)
    return dict(count=len(values), min=min(values), median=float(np.median(values)),
                mean=float(np.mean(values)), max=max(values))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ';'.join(map(str, value)) if isinstance(value, list) else value
                             for k, value in row.items()})


def put_fitted(canvas, text, position, max_width, color=(235, 235, 235), scale=.46):
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width and scale > .25:
        scale -= .02
    cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def thumbnail(canvas, image, left, top, width, height):
    if image is None:
        put_fitted(canvas, 'unavailable', (left+3, top+25), width-6)
        return
    h, w = image.shape[:2]
    scale = min(1., width/w, height/h)
    preview = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    ph, pw = preview.shape[:2]
    x, y = left+(width-pw)//2, top+(height-ph)//2
    canvas[y:y+ph, x:x+pw] = preview


def method_montage(rows, images, method):
    selected = [r for r in rows if r['method'] == method and r['review_required']]
    columns, cell_w, cell_h = 3, 510, 250
    canvas = np.full((max(1, (len(selected)+columns-1)//columns)*cell_h, columns*cell_w, 3), 26, np.uint8)
    if not selected:
        put_fitted(canvas, f'{method}: no measurement warnings; quality is unassessed.', (10, 30), canvas.shape[1]-20)
    for i, row in enumerate(selected):
        left, top = i % columns*cell_w, i//columns*cell_h
        put_fitted(canvas, f'ROI {row["roi_id"]:02d} | {method} | review only', (left+8, top+22), cell_w-16)
        reasons = ', '.join(SHORT_CODES.get(r, r) for r in row['review_reasons'])
        put_fitted(canvas, reasons, (left+8, top+44), cell_w-16, (0, 200, 255))
        for j, (name, image) in enumerate(zip(('Original', 'Existing mask', 'Existing overlay'), images[(row['roi_id'], method)])):
            x = left+8+j*166
            put_fitted(canvas, name, (x, top+64), 160)
            thumbnail(canvas, image, x, top+72, 158, 166)
        cv2.rectangle(canvas, (left, top), (left+cell_w-1, top+cell_h-1), (75, 75, 75), 1)
    return canvas


def combined_montage(rows, images, roi_ids):
    by_key = {(r['roi_id'], r['method']): r for r in rows}
    columns, cell_w, cell_h = 2, 700, 245
    canvas = np.full((max(1, (len(roi_ids)+columns-1)//columns)*cell_h, columns*cell_w, 3), 26, np.uint8)
    if not roi_ids:
        put_fitted(canvas, 'No measurement warnings. Solder quality remains unassessed.', (10, 30), 1200)
    for i, roi_id in enumerate(roi_ids):
        left, top = i % columns*cell_w, i//columns*cell_h
        put_fitted(canvas, f'ROI {roi_id:02d} | measurement review, not a defect label', (left+8, top+23), cell_w-16)
        panels = [('Original', images[(roi_id, METHODS[0])][0])]
        panels += [(m, images[(roi_id, m)][2]) for m in METHODS]
        for j, (name, pixels) in enumerate(panels):
            x = left+8+j*173
            row = by_key.get((roi_id, name))
            count = len(row['review_reasons']) if row else None
            label = f'{name}: {count} flags' if row else name
            put_fitted(canvas, label, (x, top+46), 165,
                       (0, 200, 255) if count else (235, 235, 235))
            thumbnail(canvas, pixels, x, top+60, 163, 166)
        cv2.rectangle(canvas, (left, top), (left+cell_w-1, top+cell_h-1), (75, 75, 75), 1)
    return canvas


def evaluate(analysis_dir, output_root):
    source_report, rows, images, provenance = load_analysis(analysis_dir)
    summary = {}
    for method in METHODS:
        subset = [r for r in rows if r['method'] == method]
        reason_counts = Counter(reason for r in subset for reason in r['review_reasons'])
        all_reasons = sorted(set(reason_counts) | set(CORE_REASONS))
        summary[method] = dict(
            roi_count=len(subset), review_roi_count=sum(r['review_required'] for r in subset),
            review_roi_ids=[r['roi_id'] for r in subset if r['review_required']],
            core_review_roi_count=sum(bool(r['core_review_reasons']) for r in subset),
            processing_error_count=sum(r['processing_status'] != 'processed' for r in subset),
            reason_counts={reason: reason_counts[reason] for reason in all_reasons},
            reason_roi_ids={reason: [r['roi_id'] for r in subset if reason in r['review_reasons']] for reason in all_reasons},
            metric_statistics={metric: statistics([r.get(metric) for r in subset if r['processing_status'] == 'processed'])
                               for metric in STAT_METRICS})
    roi_summary = []
    for roi_id in range(1, 35):
        subset = [r for r in rows if r['roi_id'] == roi_id]
        roi_summary.append(dict(roi_id=roi_id, review_required=any(r['review_required'] for r in subset),
                                core_review_required=any(r['core_review_reasons'] for r in subset),
                                flagged_methods=[r['method'] for r in subset if r['review_required']],
                                reasons=sorted({reason for r in subset for reason in r['review_reasons']})))
    review_ids = [r['roi_id'] for r in roi_summary if r['review_required']]
    core_ids = [r['roi_id'] for r in roi_summary if r['core_review_required']]
    source = Path(source_report['inputs']['source_image'])
    board = source.parent.parent.name if source.stem == '07_board_aligned' else source.stem
    now = datetime.now().astimezone()
    output = Path(output_root).resolve()/board/now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'roi_method_review.csv', rows)
    write_csv(output/'roi_review_summary.csv', roi_summary)
    summary_rows = []
    for method, data in summary.items():
        flat = dict(method=method, roi_count=data['roi_count'], review_roi_count=data['review_roi_count'],
                    core_review_roi_count=data['core_review_roi_count'], review_roi_ids=data['review_roi_ids'],
                    processing_error_count=data['processing_error_count'])
        flat.update({f'count_{reason}': value for reason, value in data['reason_counts'].items()})
        for metric, stats in data['metric_statistics'].items():
            flat.update({f'{metric}_{stat}': value for stat, value in stats.items()})
        summary_rows.append(flat)
    write_csv(output/'method_summary.csv', summary_rows)
    montage_paths = {}
    for method in METHODS:
        path = output/f'review_{method}.png'
        write_image(path, method_montage(rows, images, method))
        montage_paths[method] = str(path)
    combined = output/'all_review_rois.png'
    write_image(combined, combined_montage(rows, images, review_ids))
    report = dict(
        schema_version=1, operation='segmentation_measurement_review', created_at=now.isoformat(),
        inputs=provenance, source_processing_config=source_report['config'],
        roi_count=34, roi_method_row_count=len(rows), review_roi_count=len(review_ids),
        review_roi_ids=review_ids, core_review_roi_count=len(core_ids), core_review_roi_ids=core_ids,
        warning_rule_mismatch_count=sum(r['warning_rule_mismatch'] for r in rows),
        processing_error_row_count=sum(r['processing_status'] != 'processed' for r in rows),
        methods=summary, roi_summary=roi_summary, roi_method_reviews=rows,
        core_reasons=list(CORE_REASONS), legend=SHORT_CODES,
        review_policy='Review if any recorded or recomputed measurement warning exists. '
                      'Core review isolates empty/full, fragmented, largest-border and threshold-sensitive masks.',
        rule_definitions={
            'EMPTY_MASK': 'segmented_area_px == 0',
            'NEAR_FULL_ROI_MASK': 'segmented_area_ratio > source config warning_max_mask_fraction',
            'FRAGMENTED_MASK': 'component_count > source config warning_component_count',
            'LARGEST_COMPONENT_TOUCHES_ROI_BORDER': 'largest_touches_roi_border is true; does not measure all components',
            'THRESHOLD_SENSITIVE': 'threshold_probe_min_iou < source config warning_threshold_iou',
            'METHOD_DISAGREEMENT': 'involving pair mask IoU < source config warning_method_iou; agreement is not accuracy',
        },
        quality_classification_performed=False, best_method_selected=False,
        visual_review_required=True,
        limitations=[
            'Warning counts and mask area do not establish which method is best.',
            'No warning does not mean a joint is OK; a warning does not mean a joint is defective.',
            'All masks and overlays come from the existing analysis; no segmentation is rerun.',
            'Null geometric/contrast values stay unavailable; they are not replaced with zero.',
            'Cannot infer missing/excess solder, bridges or accuracy without confirmed reference data.',
        ], output_files=dict(roi_method_csv=str(output/'roi_method_review.csv'),
                             roi_summary_csv=str(output/'roi_review_summary.csv'),
                             method_summary_csv=str(output/'method_summary.csv'),
                             method_montages=montage_paths, combined_review_montage=str(combined)))
    (output/'evaluation_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Results: {output}\nUnique ROIs requiring review: {len(review_ids)}/34; core mask issues: {len(core_ids)}/34')
    for method, data in summary.items():
        print(f'{method}: {data["review_roi_count"]} review; {data["core_review_roi_count"]} core; '
              f'{data["processing_error_count"]} processing errors')
        print('  Core counts:', {r: data['reason_counts'][r] for r in CORE_REASONS})
    print('No solder-quality labels or best-method selection.')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_segmentation_evaluation')
    args = parser.parse_args()
    try:
        evaluate(args.analysis_dir, args.output_root)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
