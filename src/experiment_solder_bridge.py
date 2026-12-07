"""Measure optical continuity only for human-included pin pairs.

python -B src/experiment_solder_bridge.py --review path/to/pair_review.json
Use --validate-only to verify the review without creating results.

Connected bright regions are observations, never automatic bridge labels.
No missing/excess-solder or overall-quality classification is performed.
"""
import argparse
import copy
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import write_image
from review_bridge_pairs import (ROOT, bbox_mask, contact_sheet, draw_context,
                                geometry, load_dataset, sha256)


METHODS = ('otsu', 'clahe_otsu', 'adaptive')
CONFIG = {
    'gaussian_kernel': 3,
    'clahe_clip_limit': 2.0,
    'clahe_grid': [4, 4],
    'adaptive_block_size': 31,
    'adaptive_c': -4.0,
    'threshold_probe_delta': 5.0,
    'opening_kernel': 3,
    'opening_iterations': 0,              # no dilation or closing to fill gaps
    'seed_inset_fraction': 0.10,          # interior of existing ROI boxes
    'min_endpoint_foreground_pixels': 8,
    'warning_gray_std': 15.0,
    'saturation_gray': 250,
    'warning_saturation_fraction': 0.05,
    'warning_narrow_path_px': 3.0,         # optical thickness estimate, not a defect threshold
}


def validate_config(config):
    for key in ('gaussian_kernel', 'opening_kernel', 'adaptive_block_size'):
        value = config[key]
        if type(value) is not int or value < 1 or value % 2 != 1:
            raise ValueError(f'{key} must be a positive odd integer.')
    if config['adaptive_block_size'] < 3:
        raise ValueError('adaptive_block_size must be at least 3.')
    for key in ('opening_iterations', 'min_endpoint_foreground_pixels'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer.')
    if config['min_endpoint_foreground_pixels'] < 1:
        raise ValueError('Endpoint minimum must be positive.')
    if not 0 <= config['seed_inset_fraction'] < .5:
        raise ValueError('seed_inset_fraction must be within [0, 0.5).')
    if config['threshold_probe_delta'] <= 0 or config['clahe_clip_limit'] <= 0:
        raise ValueError('Threshold delta and CLAHE clip limit must be positive.')
    if len(config['clahe_grid']) != 2 or any(type(v) is not int or v < 1 for v in config['clahe_grid']):
        raise ValueError('clahe_grid must contain two positive integers.')
    for key, value in config.items():
        if isinstance(value, (int, float)) and not np.isfinite(value):
            raise ValueError(f'{key} must be finite.')


def threshold_variants(gray, method, config):
    blurred = cv2.GaussianBlur(gray, (config['gaussian_kernel'],)*2, 0)
    prepared = (cv2.createCLAHE(config['clahe_clip_limit'], tuple(config['clahe_grid'])).apply(blurred)
                if method == 'clahe_otsu' else blurred)
    offsets = (-config['threshold_probe_delta'], 0., config['threshold_probe_delta'])
    if method in ('otsu', 'clahe_otsu'):
        value, _ = cv2.threshold(prepared, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        levels = [float(np.clip(value+offset, 0, 255)) for offset in offsets]
        masks = [cv2.threshold(prepared, level, 255, cv2.THRESH_BINARY)[1] for level in levels]
        parameters = dict(type='otsu', nominal_threshold=float(value), probe_thresholds=levels)
    else:
        shortest = min(gray.shape)
        block = min(config['adaptive_block_size'], shortest if shortest % 2 else shortest-1)
        if block < 3:
            raise ValueError('Context too small for adaptive thresholding.')
        values = [config['adaptive_c']+offset for offset in offsets]
        masks = [cv2.adaptiveThreshold(prepared, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block, value) for value in values]
        parameters = dict(type='adaptive_gaussian', block_size=block, probe_c_values=values)
    return prepared, masks, parameters


def spanning_components(mask, seed_a, seed_b, gap, min_pixels, connectivity=8):
    """Require one component to contain foreground in both independent seeds."""
    _, labels = cv2.connectedComponents(mask, connectivity=connectivity)
    area_a = int(np.count_nonzero((mask > 0) & (seed_a > 0)))
    area_b = int(np.count_nonzero((mask > 0) & (seed_b > 0)))
    endpoint_support = area_a >= min_pixels and area_b >= min_pixels
    a_counts = np.bincount(labels[seed_a > 0].ravel(), minlength=int(labels.max())+1)
    b_counts = np.bincount(labels[seed_b > 0].ravel(), minlength=int(labels.max())+1)
    gap_counts = np.bincount(labels[gap > 0].ravel(), minlength=int(labels.max())+1)
    ids = np.flatnonzero((a_counts >= min_pixels) & (b_counts >= min_pixels) & (gap_counts > 0))
    ids = ids[ids != 0]
    spanning = np.isin(labels, ids).astype(np.uint8)*255
    return dict(endpoint_a_foreground_pixels=area_a, endpoint_b_foreground_pixels=area_b,
                endpoint_support_sufficient=bool(endpoint_support), spanning_component_count=int(len(ids)),
                connected_bright_component=bool(len(ids)) if endpoint_support else None), spanning


def analyze_pair(data, pair, config):
    raw, context, info = draw_context(data, pair)
    geometry_info, corridor, gap, along, _ = geometry(pair, data['rois'], data['board'].shape)
    box = info['context_bbox_aligned_image']
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    seeds = []
    for roi_id in pair['roi_ids']:
        roi = data['rois'][roi_id]
        inset = round(min(roi['width'], roi['height'])*config['seed_inset_fraction'])
        seeds.append(cv2.bitwise_and(bbox_mask(roi, box, gray.shape, inset), corridor))
    images = dict(original=raw, context=context, corridor=corridor, gap=gap,
                  endpoint_a_seed=seeds[0], endpoint_b_seed=seeds[1], gray=gray)
    common_warnings = list(geometry_info['warnings'])
    if float(gray.std()) < config['warning_gray_std']:
        common_warnings.append('LOW_CONTRAST')
    if float(np.mean(gray >= config['saturation_gray'])) > config['warning_saturation_fraction']:
        common_warnings.append('SATURATION_OR_REFLECTION')
    invalid_geometry = (info['center_line_box_gap_px'] <= 0 or not np.any(gap) or
                        bool(info['third_roi_ids_in_corridor']) or info['corridor_clipped_to_context'])
    all_rows = []
    for method in METHODS:
        try:
            prepared, masks, params = threshold_variants(gray, method, config)
            evaluated = []
            spans = []
            for mask in masks:
                mask = cv2.bitwise_and(mask, corridor)
                if config['opening_iterations']:
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config['opening_kernel'],)*2)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config['opening_iterations'])
                result, span = spanning_components(mask, *seeds, gap, config['min_endpoint_foreground_pixels'])
                evaluated.append(result)
                spans.append((mask, span))
            nominal = evaluated[1]
            constrained, spanning = spans[1]
            warnings = list(common_warnings)
            if not nominal['endpoint_support_sufficient']:
                warnings.append('INSUFFICIENT_ENDPOINT_FOREGROUND')
            if len({entry['connected_bright_component'] for entry in evaluated}) > 1:
                warnings.append('THRESHOLD_DEPENDENT_CONTINUITY')
            if nominal['spanning_component_count'] > 1:
                warnings.append('MULTIPLE_OPTICAL_PATHS')
            four, _ = spanning_components(constrained, *seeds, gap,
                                          config['min_endpoint_foreground_pixels'], connectivity=4)
            if nominal['connected_bright_component'] is True and four['connected_bright_component'] is not True:
                warnings.append('DIAGONAL_PIXEL_CONNECTIVITY_ONLY')
            usable = not invalid_geometry and nominal['endpoint_support_sufficient']
            connection = nominal['connected_bright_component'] if usable else None
            observation = ('not_measurable' if not usable else 'connected_bright_region_observed' if connection
                           else 'no_connected_bright_region_observed')
            gap_pixels = int(np.count_nonzero(gap))
            gap_foreground = int(np.count_nonzero((gap > 0) & (constrained > 0)))
            gap_coverage = gap_foreground/gap_pixels if gap_pixels else None
            path_gap = (spanning > 0) & (gap > 0)
            thickness_estimate = None
            occupied_fraction = None
            if np.any(path_gap):
                bins = np.floor(along).astype(int)
                all_bins = np.unique(bins[gap > 0])
                occupied = np.unique(bins[path_gap])
                occupied_fraction = float(len(occupied)/len(all_bins))
                distance = cv2.distanceTransform(spanning, cv2.DIST_L2, 5)
                # Per projection bin, use the maximum distance to path boundary;
                # the minimum across bins is only an optical bottleneck estimate.
                thickness_estimate = float(min(2*distance[path_gap & (bins == value)].max() for value in occupied))
                if thickness_estimate < config['warning_narrow_path_px']:
                    warnings.append('NARROW_OR_NOISY_OPTICAL_PATH')
            if config['opening_iterations']:
                baseline, _ = spanning_components(cv2.bitwise_and(masks[1], corridor), *seeds, gap,
                                                  config['min_endpoint_foreground_pixels'])
                if baseline['connected_bright_component'] != nominal['connected_bright_component']:
                    warnings.append('OPENING_CHANGED_CONNECTIVITY')
            display = context.copy()
            if np.any(spanning):
                selected = spanning > 0
                tint = np.full_like(display, (255, 180, 0))
                blend = cv2.addWeighted(raw, .6, tint, .4, 0)
                display[selected] = blend[selected]
            contours, _ = cv2.findContours(constrained, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display, contours, -1, (255, 230, 0), 1)
            images.update({f'{method}_preprocessed': prepared, f'{method}_threshold': masks[1],
                           f'{method}_corridor_mask': constrained, f'{method}_spanning_components': spanning,
                           f'{method}_overlay': display})
            all_rows.append(dict(pair_id=pair['pair_id'], roi_a=pair['roi_ids'][0], roi_b=pair['roi_ids'][1],
                                 method=method, processing_status='processed', observation=observation,
                                 optically_measurable=usable, connected_bright_region=connection,
                                 raw_measurement_before_geometry_gate=nominal,
                                 four_connectivity_observation=four['connected_bright_component'],
                                 gap_foreground_fraction=gap_coverage, gap_projection_coverage_fraction=occupied_fraction,
                                 optical_bottleneck_estimate_px=thickness_estimate,
                                 threshold_probe_observations=evaluated,
                                 effective_parameters=params, warnings=warnings,
                                 manual_label=pair['manual_label'], automatic_bridge_label=None))
        except (ValueError, cv2.error) as exc:
            all_rows.append(dict(pair_id=pair['pair_id'], roi_a=pair['roi_ids'][0], roi_b=pair['roi_ids'][1],
                                 method=method, processing_status='processing_error', observation='not_measurable',
                                 optically_measurable=False, connected_bright_region=None,
                                 warnings=['PROCESSING_ERROR'], error=str(exc),
                                 manual_label=pair['manual_label'], automatic_bridge_label=None))
    votes = {r['connected_bright_region'] for r in all_rows if r.get('optically_measurable')}
    if len(votes) > 1:
        for row in all_rows:
            row['warnings'].append('METHOD_DEPENDENT_CONTINUITY')
    return images, dict(pair_id=pair['pair_id'], roi_ids=pair['roi_ids'], geometry=info,
                        review_decision=pair['review_decision'], manual_label=pair['manual_label'],
                        automatic_bridge_label=None, methods=all_rows)


def run_experiment(review_path, output_root, config=None):
    config = copy.deepcopy(CONFIG if config is None else config)
    validate_config(config)
    data = load_dataset(resume=review_path)
    included = [p for p in data['pairs'] if p['review_decision'] == 'include']
    if not included:
        raise ValueError('No pairs included by the user. Review the pairs with A, press S, then supply the new pair_review.json. Nothing written.')
    results = [analyze_pair(data, pair, config) for pair in included]
    now = datetime.now().astimezone()
    board_name = Path(data['inputs']['source_image']).parent.parent.name
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    summaries, rows = [], []
    for pair, (images, result) in zip(included, results):
        folder = output/pair['pair_id']
        folder.mkdir()
        paths = {}
        for name, pixels in images.items():
            path = folder/f'{name}.png'
            write_image(path, pixels)
            paths[name] = str(path)
        result['output_files'] = paths
        (folder/'pair_report.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        rows.extend(result['methods'])
        summaries.append(result)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output/'pair_metrics.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    sheets = output/'contact_sheets'
    sheets.mkdir()
    for method in METHODS:
        tiles = []
        for images, result in results:
            row = next(r for r in result['methods'] if r['method'] == method)
            tiles.append((f'{result["pair_id"]} | {method}', row['observation'],
                          images.get(f'{method}_overlay', images['context'])))
        for start in range(0, len(tiles), 12):
            write_image(sheets/f'{method}_{start//12+1:02d}.png', contact_sheet(tiles[start:start+12]))
    errors = sum(any(r['processing_status'] == 'processing_error' for r in result['methods']) for result in summaries)
    report = dict(schema_version=1, operation='optical_solder_bridge_continuity_experiment',
                  created_at=now.isoformat(), inputs=data['inputs'],
                  review_json=str(Path(review_path).resolve()), review_json_sha256=sha256(review_path), config=config,
                  requested_pair_count=len(included), processed_pair_count=len(included)-errors, error_pair_count=errors,
                  optically_measurable_pair_count=sum(any(r['optically_measurable'] for r in p['methods']) for p in summaries),
                  automatic_bridge_classification=False, accuracy_evaluated=False,
                  limitations=[
                      'Inclusion is a human request to inspect, not proof of physical/electrical adjacency.',
                      'Endpoint seeds use thresholded pixels inside inset ROI boxes; these pixels are not proven solder.',
                      'Continuity is measured inside a center-line corridor only; paths outside it may be missed.',
                      'A third ROI in the corridor or absent endpoint support makes the observation not measurable.',
                      'A corridor clipped by its context window is not measurable; reduce its width or revise context settings.',
                      'Bright connected traces, reflections, noise and diagonal pixels can mimic a solder bridge.',
                      'No observed path does not prove no bridge; dark solder or unsuitable lighting can hide it.',
                      'No dilation or closing is used to fill a gap. Blur/CLAHE/threshold still affect connectivity.',
                      'Optical bottleneck estimates depend on projection, pixel resolution and segmentation; not physical solder thickness.',
                      'Manual labels are user references stored separately; no OK/NG or missing/excess-solder inference.',
                      'Confirmed reference boards, actual pin relationships and repeatable lighting are required before evaluating accuracy.',
                  ], pairs=summaries)
    (output/'bridge_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Results: {output}\nHuman-included pairs: {len(included)}; processing errors: {errors}')
    print('Optical observations only. No bridge labels generated.')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_bridge_experiments')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.validate_only:
            data = load_dataset(resume=args.review)
            print(f'Valid review: {len(data["pairs"])} pairs; '
                  f'{sum(p["review_decision"] == "include" for p in data["pairs"])} human-included. No output written.')
            return 0
        _, report = run_experiment(args.review, args.output_root)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 2 if report['error_pair_count'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
