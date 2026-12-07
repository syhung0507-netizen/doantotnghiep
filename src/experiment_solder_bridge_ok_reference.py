"""False-alarm exploration on the PCB explicitly confirmed bridge-free by user.

python -B src/experiment_solder_bridge_ok_reference.py --inspection pair_inspection.json --confirmed-no-bridge

Measures ALL 33 original geometric pairs, without editing their review states.
The three output groups describe an optical experiment, never real bridge labels.
The original experiment_solder_bridge.py and its configuration are not modified.
"""
import argparse
import copy
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import experiment_solder_bridge as bridge
from pcb_outline import write_image
from review_bridge_pairs import ROOT, contact_sheet, geometry, load_dataset, sha256


CONFIG = {
    'analysis': copy.deepcopy(bridge.CONFIG),
    # Coverage is an optical consistency gate, not a calibrated defect threshold.
    'minimum_spanning_gap_projection_fraction': 0.90,
}
CATEGORIES = ('false_alarm_candidate', 'no_connection_observed', 'insufficient_data')
STATUSES = ('inspect', 'skip', 'unclear')


def load_reference(inspection_path):
    path = Path(inspection_path).resolve()
    inspection = json.loads(path.read_text(encoding='utf-8-sig'))
    if inspection.get('operation') != 'manual_bridge_pair_inspection_only' or inspection.get('pair_count') != 33:
        raise ValueError('Expected the inspection JSON containing all 33 original candidate pairs.')
    inputs = inspection['inputs']
    data = load_dataset(rois_path=inputs['roi_json'], pairs_path=inputs['candidate_pairs'])
    if len(data['pairs']) != 33 or any(inputs.get(key) != value for key, value in data['inputs'].items()):
        raise ValueError('Inspection provenance differs from the actual ROI/image/pair data.')
    if len(inspection['pairs']) != 33:
        raise ValueError('Inspection pair count differs from its list.')
    original = {p['pair_id']: p for p in data['pairs']}
    records = {}
    for record in inspection['pairs']:
        pair_id = record['pair_id']
        if pair_id not in original or pair_id in records:
            raise ValueError('Inspection contains a duplicate or unknown pair.')
        if [record['roi_a'], record['roi_b']] != original[pair_id]['roi_ids']:
            raise ValueError(f'{pair_id}: inspection ROI IDs do not match original pair.')
        if record['status'] not in STATUSES:
            raise ValueError(f'{pair_id}: invalid inspection status.')
        expected_box = geometry(original[pair_id], data['rois'], data['board'].shape)[0]['context_bbox_aligned_image']
        if record['context_bbox_aligned_image'] != expected_box:
            raise ValueError(f'{pair_id}: inspection context differs from the saved ROI-derived geometry.')
        records[pair_id] = record
    csv_path = Path(inspection['inspection_csv']).resolve()
    with csv_path.open(encoding='utf-8-sig', newline='') as handle:
        csv_records = list(csv.DictReader(handle))
    if len(csv_records) != 33:
        raise ValueError('Inspection CSV must contain 33 rows.')
    review = {}
    for row in csv_records:
        pair_id = row['pair_id']
        if pair_id not in records or pair_id in review:
            raise ValueError('Inspection CSV contains a duplicate or unknown pair.')
        if [int(row['roi_a']), int(row['roi_b'])] != original[pair_id]['roi_ids'] or row['status'] not in STATUSES:
            raise ValueError(f'{pair_id}: CSV ROI IDs or review status invalid.')
        review[pair_id] = dict(csv_status=row['status'], json_status=records[pair_id]['status'],
                               csv_notes=row.get('notes', ''), json_notes=records[pair_id].get('notes', ''),
                               status_disagreement=row['status'] != records[pair_id]['status'])
    hashes = {str(Path(inputs[key]).resolve()): inputs[hash_key] for key, hash_key in (
        ('roi_json', 'roi_json_sha256'), ('source_image', 'source_sha256'), ('candidate_pairs', 'candidate_pairs_sha256'))}
    hashes[str(path)] = sha256(path)
    hashes[str(csv_path)] = sha256(csv_path)
    if any(sha256(file) != expected for file, expected in hashes.items()):
        raise ValueError('Input SHA-256 mismatch; nothing written.')
    return data, review, dict(inspection_json=str(path), inspection_csv=str(csv_path), input_sha256=hashes)


def summarize_method(probes, geometry_valid, config):
    """A candidate is an instrument false-alarm hypothesis, NOT a bridge verdict."""
    measurable = [p for p in probes if p['measurable']]
    candidates = [p for p in measurable if p['four_connected_spanning_component_count'] > 0
                  and p['spanning_gap_projection_fraction'] is not None
                  and p['spanning_gap_projection_fraction'] >= config['minimum_spanning_gap_projection_fraction']]
    if candidates:
        category = 'false_alarm_candidate'
        reason = 'At least one valid threshold has endpoint-supported 4-connected foreground spanning the gap; '
        reason += 'on the user-confirmed bridge-free sample this is a potential false alarm, not a defect.'
    elif geometry_valid and len(measurable) == len(probes) and all(p['eight_connected_spanning_component_count'] == 0 for p in measurable):
        category = 'no_connection_observed'
        reason = 'No endpoint-supported spanning component observed at any tested threshold; not proof of absence on other boards.'
    else:
        category = 'insufficient_data'
        reason = 'Geometry/endpoint support is incomplete, or only diagonal/partial optical connectivity is available.'
    return dict(category=category, category_reason=reason,
                measurable_threshold_count=len(measurable), total_threshold_count=len(probes),
                candidate_threshold_count=len(candidates),
                eight_connected_threshold_count=sum(p['measurable'] and p['eight_connected_spanning_component_count'] > 0 for p in probes),
                four_connected_threshold_count=sum(p['measurable'] and p['four_connected_spanning_component_count'] > 0 for p in probes),
                continuity_stable_across_thresholds=(len(measurable) == len(probes) and
                    len({p['four_connected_spanning_component_count'] > 0 for p in measurable}) == 1),
                all_thresholds_measurable=len(measurable) == len(probes))


def summarize_pair(methods):
    categories = [m['category'] for m in methods]
    if 'false_alarm_candidate' in categories:
        return 'false_alarm_candidate'
    if categories and all(c == 'no_connection_observed' for c in categories):
        return 'no_connection_observed'
    return 'insufficient_data'


def threshold_metrics(gray, prepared_mask, corridor, gap, along, seeds, valid_geometry, config, index, parameter):
    mask = cv2.bitwise_and(prepared_mask, corridor)
    # CONFIG is copied from the original module; never mutate its globals.
    if config['opening_iterations']:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config['opening_kernel'],)*2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config['opening_iterations'])
    eight, _ = bridge.spanning_components(mask, *seeds, gap, config['min_endpoint_foreground_pixels'], connectivity=8)
    four, span = bridge.spanning_components(mask, *seeds, gap, config['min_endpoint_foreground_pixels'], connectivity=4)
    valid = valid_geometry and four['endpoint_support_sufficient']
    selected, background = mask > 0, (corridor > 0) & (mask == 0)
    gap_size = int(np.count_nonzero(gap))
    corridor_size = int(np.count_nonzero(corridor))
    bins = np.floor(along).astype(int)
    gap_bins = np.unique(bins[gap > 0])
    occupied_bins = np.unique(bins[(gap > 0) & (span > 0)])
    coverage = float(len(occupied_bins)/len(gap_bins)) if len(gap_bins) else None
    foreground_mean = float(gray[selected].mean()) if np.any(selected) else None
    background_mean = float(gray[background].mean()) if np.any(background) else None
    row = dict(threshold_index=index, parameter_value=parameter, measurable=bool(valid),
               endpoint_a_foreground_pixels=four['endpoint_a_foreground_pixels'],
               endpoint_b_foreground_pixels=four['endpoint_b_foreground_pixels'],
               endpoint_support_sufficient=four['endpoint_support_sufficient'],
               raw_threshold_area_px=int(np.count_nonzero(prepared_mask)),
               corridor_foreground_area_px=int(np.count_nonzero(mask)),
               corridor_foreground_fraction=float(np.count_nonzero(mask)/corridor_size) if corridor_size else None,
               gap_foreground_area_px=int(np.count_nonzero((gap > 0) & selected)),
               gap_foreground_fraction=float(np.count_nonzero((gap > 0) & selected)/gap_size) if gap_size else None,
               eight_connected_spanning_component_count=eight['spanning_component_count'],
               four_connected_spanning_component_count=four['spanning_component_count'],
               spanning_gap_projection_fraction=coverage,
               foreground_mean_gray=foreground_mean, unsegmented_corridor_mean_gray=background_mean,
               foreground_minus_unsegmented_gray=(foreground_mean-background_mean
                   if foreground_mean is not None and background_mean is not None else None))
    return row, mask


def analyze_reference_pair(data, pair, config):
    images, base_report = bridge.analyze_pair(data, pair, config['analysis'])
    info, corridor, gap, along, _ = geometry(pair, data['rois'], data['board'].shape)
    valid_geometry = bool(info['center_line_box_gap_px'] > 0 and np.any(gap)
                          and not info['third_roi_ids_in_corridor'] and not info['corridor_clipped_to_context'])
    seeds = (images['endpoint_a_seed'], images['endpoint_b_seed'])
    methods = []
    for base in base_report['methods']:
        method = base['method']
        if base['processing_status'] != 'processed':
            methods.append(dict(base, category='insufficient_data', category_reason='Processing failed.', threshold_metrics=[]))
            continue
        try:
            _, masks, params = bridge.threshold_variants(images['gray'], method, config['analysis'])
            parameters = params.get('probe_thresholds', params.get('probe_c_values'))
            probes, mask_images = [], []
            for index, (mask, parameter) in enumerate(zip(masks, parameters)):
                metrics, mask_image = threshold_metrics(images['gray'], mask, corridor, gap, along, seeds,
                                                        valid_geometry, config['analysis'], index, parameter)
                probes.append(metrics)
                mask_images.append(mask_image)
            assessment = summarize_method(probes, valid_geometry, config)
            warnings = list(base['warnings'])
            if not assessment['all_thresholds_measurable']:
                warnings.append('SOME_THRESHOLDS_NOT_MEASURABLE')
            if not assessment['continuity_stable_across_thresholds']:
                warnings.append('CONTINUITY_NOT_STABLE_OR_NOT_FULLY_MEASURABLE')
            enriched = dict(base, **assessment, threshold_metrics=probes, warnings=sorted(set(warnings)))
            methods.append(enriched)
            sweep = cv2.hconcat([cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) for mask in mask_images])
            sweep = cv2.copyMakeBorder(sweep, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            w = mask_images[0].shape[1]
            for index, parameter in enumerate(parameters):
                cv2.putText(sweep, f'{index}: {parameter:.1f}', (index*w+4, 19), cv2.FONT_HERSHEY_SIMPLEX,
                            .44, (235, 235, 235), 1, cv2.LINE_AA)
            images[f'{method}_threshold_sweep'] = sweep
        except (ValueError, cv2.error) as exc:
            methods.append(dict(base, category='insufficient_data', category_reason=f'Measurement failed: {exc}',
                                processing_status='processing_error', threshold_metrics=[]))
    return images, dict(base_report, methods=methods, category=summarize_pair(methods),
                        user_reference='confirmed_no_bridge', automatic_bridge_label=None)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (list, dict)) else value for key, value in row.items()})


def run_reference(inspection_path, output_root, confirmed_no_bridge=False, config=None):
    if not confirmed_no_bridge:
        raise ValueError('Explicit --confirmed-no-bridge acknowledgment is required for this reference experiment.')
    config = copy.deepcopy(CONFIG if config is None else config)
    bridge.validate_config(config['analysis'])
    if not 0 < config['minimum_spanning_gap_projection_fraction'] <= 1:
        raise ValueError('Projection coverage gate must be within (0,1].')
    data, reviews, provenance = load_reference(inspection_path)
    initial_pairs = copy.deepcopy(data['pairs'])
    results = [analyze_reference_pair(data, pair, config) for pair in data['pairs']]
    if data['pairs'] != initial_pairs:
        raise RuntimeError('Unexpected mutation of in-memory candidate-pair review states.')
    if any(sha256(file) != expected for file, expected in provenance['input_sha256'].items()):
        raise ValueError('An input changed during analysis; output was not created.')
    now = datetime.now().astimezone()
    board_name = Path(data['inputs']['source_image']).parent.parent.name
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
    # Entire output tree is new; refuse to reuse any existing timestamp folder.
    output.mkdir(parents=True, exist_ok=False)
    pair_rows, method_rows, pair_reports, summary_tiles = [], [], [], []
    for pair, (images, report) in zip(data['pairs'], results):
        folder = output/pair['pair_id']
        folder.mkdir()
        paths = {}
        for name, pixels in images.items():
            path = folder/f'{name}.png'
            write_image(path, pixels)
            paths[name] = str(path)
        report['original_review_states'] = reviews[pair['pair_id']]
        report['output_images'] = paths
        (folder/'pair_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        pair_reports.append(report)
        pair_rows.append(dict(pair_id=pair['pair_id'], roi_a=pair['roi_ids'][0], roi_b=pair['roi_ids'][1],
                              category=report['category'], original_csv_status=reviews[pair['pair_id']]['csv_status'],
                              original_json_status=reviews[pair['pair_id']]['json_status'],
                              reference='user_confirmed_no_bridge',
                              candidate_methods=[m['method'] for m in report['methods'] if m['category'] == 'false_alarm_candidate'],
                              insufficient_methods=[m['method'] for m in report['methods'] if m['category'] == 'insufficient_data'],
                              geometry_warnings=report['geometry']['warnings'],
                              pair_report=str(folder/'pair_report.json')))
        for row in report['methods']:
            nominal = row['threshold_metrics'][1] if len(row['threshold_metrics']) == 3 else {}
            method_rows.append(dict(row, original_csv_status=reviews[pair['pair_id']]['csv_status'],
                                    original_json_status=reviews[pair['pair_id']]['json_status'],
                                    nominal_corridor_area_px=nominal.get('corridor_foreground_area_px'),
                                    nominal_gap_foreground_fraction=nominal.get('gap_foreground_fraction')))
        summary_tiles.append((f'{pair["pair_id"]} | OK reference', report['category'], images['context']))
    write_csv(output/'pair_summary.csv', pair_rows)
    write_csv(output/'pair_method_metrics.csv', method_rows)
    sheets = output/'contact_sheets'
    sheets.mkdir()
    sheet_paths = []
    for method in ('summary',)+bridge.METHODS:
        tiles = summary_tiles if method == 'summary' else [
            (f'{r["pair_id"]} | {method}', next(m['category'] for m in r['methods'] if m['method'] == method),
             images.get(f'{method}_overlay', images['context'])) for images, r in results]
        for start in range(0, len(tiles), 12):
            path = sheets/f'{method}_{start//12+1:02d}.png'
            write_image(path, contact_sheet(tiles[start:start+12]))
            sheet_paths.append(str(path))
    counts = Counter(r['category'] for r in pair_reports)
    errors = sum(any(m['processing_status'] != 'processed' for m in r['methods']) for r in pair_reports)
    report = dict(
        schema_version=1, operation='bridge_free_reference_false_alarm_experiment', created_at=now.isoformat(),
        user_reference=dict(board_status='OK', no_solder_bridges=True, confirmation_source='explicit_user_confirmation',
                            evidence_scope='This single source image only; not independently established by the algorithm.'),
        inputs=dict(data['inputs'], **provenance), config=config,
        original_review_states_unchanged=True, all_original_pairs_processed=True,
        scope='All 33 original geometric pairs, irrespective of review status. Adjacency is not presumed.',
        pair_count=len(pair_reports), successful_pair_count=len(pair_reports)-errors, error_pair_count=errors,
        category_counts={category: counts[category] for category in CATEGORIES},
        category_pair_ids={category: [r['pair_id'] for r in pair_reports if r['category'] == category] for category in CATEGORIES},
        method_category_counts={method: {category: sum(m['category'] == category for r in pair_reports for m in r['methods']
                                      if m['method'] == method) for category in CATEGORIES} for method in bridge.METHODS},
        method_metric_row_count=len(method_rows), no_morphology_closing=True,
        no_dilation_to_fill_gaps=True, automatic_real_bridge_classification=False, generalized_accuracy_estimated=False,
        category_policy={
            'false_alarm_candidate': 'At least one valid method/threshold has sufficient endpoint support, a 4-connected spanning region and configured gap projection coverage. '
                                     'It is a potential false alarm on the user-confirmed bridge-free PCB, never evidence of a real bridge.',
            'no_connection_observed': 'All methods and thresholds measurable, with no 8-connected spanning component in any of them.',
            'insufficient_data': 'No qualified candidate, but at least one method/threshold is not measurable, failed, diagonal-only or partial.',
            'aggregation': 'Candidate takes precedence to retain potential false alarms. No-connection requires agreement of all methods/thresholds. '
                           'All other cases remain insufficient. Warning counts never become defect labels.',
        },
        limitations=[
            'One user-confirmed negative board cannot establish general accuracy, sensitivity, or behavior on actual bridges.',
            'The 33 geometric pairs are not 33 independent boards or 33 verified electrically relevant adjacent-pin pairs.',
            'Pixel masks are bright-region hypotheses, not verified solder-material segmentation.',
            'Connected copper traces, reflections, segmentation noise and blur may cause false-alarm candidates.',
            'No observed connection is limited to the tested corridor, thresholds, endpoint support and lighting.',
            'Third ROI in corridor, clipped corridor, missing endpoints or absent gap prevents a valid observation.',
            'Thresholds and the coverage gate are exploratory; no best method or generalized accuracy is selected.',
            'Reference labels appear only in new reports; no old review statuses or original image/ROI files are edited.',
        ], implementation_sha256={str(Path(__file__).resolve()): sha256(__file__),
                                    str(Path(bridge.__file__).resolve()): sha256(bridge.__file__)},
        outputs=dict(pair_summary_csv=str(output/'pair_summary.csv'), method_metrics_csv=str(output/'pair_method_metrics.csv'),
                     contact_sheets=sheet_paths), pairs=pair_reports)
    (output/'ok_reference_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Results: {output}\nPairs processed: {len(pair_reports)}; processing errors: {errors}')
    for category in CATEGORIES:
        print(f'{category}: {counts[category]}')
    print('User-confirmed bridge-free sample only. No real bridge verdict or generalized accuracy claim.')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inspection', type=Path, required=True, help='Existing pair_inspection.json referencing all 33 original pairs.')
    parser.add_argument('--confirmed-no-bridge', action='store_true', help='Explicit acknowledgment of the user-confirmed bridge-free reference.')
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_bridge_ok_reference')
    args = parser.parse_args()
    try:
        _, report = run_reference(args.inspection, args.output_root, args.confirmed_no_bridge)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 2 if report['error_pair_count'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
