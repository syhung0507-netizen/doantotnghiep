"""Run the bridge-free reference experiment on the 29 retained pairs only.

python -B src/experiment_solder_bridge_scoped_ok_reference.py --retained-pairs path/to/retained_pairs.json --confirmed-no-bridge

No original 33-pair list or old review is loaded to select executable pairs.
No old modules, data, labels or review states are edited. Each run is new.
"""
import argparse
import copy
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import experiment_solder_bridge_ok_reference as reference
from inspect_individual_solder_rois import load_inputs
from pcb_outline import write_image
from review_bridge_pairs import ROOT, contact_sheet, geometry, new_pair, sha256, validate_pair


EXCLUDED_ROIS = {30, 31, 32}


def load_scope(retained_path):
    path = Path(retained_path).resolve()
    scope = json.loads(path.read_text(encoding='utf-8-sig'))
    if scope.get('operation') != 'geometric_pair_list_filtered_by_user_scope':
        raise ValueError('Expected retained_pairs.json from the user-defined scope export.')
    if scope.get('coordinate_space') != 'full_resolution_aligned_image':
        raise ValueError('Scope must use full-resolution aligned-image coordinates.')
    if scope.get('pair_count') != 29 or not isinstance(scope.get('pairs'), list) or len(scope['pairs']) != 29:
        raise ValueError('This scoped experiment requires exactly 29 retained pairs.')
    if sorted(scope.get('excluded_roi_ids', [])) != sorted(EXCLUDED_ROIS):
        raise ValueError('Expected exactly ROI IDs 30,31,32 excluded from scope.')
    roi_path = Path(scope['roi_json']).resolve()
    if sha256(roi_path) != scope['roi_json_sha256']:
        raise ValueError('ROI JSON SHA-256 differs from scope provenance.')
    roi_path, source, _, board, original_rois = load_inputs(roi_path)
    if Path(scope['source_image']).resolve() != source:
        raise ValueError('Scope source image differs from ROI source image.')
    by_id = {r['id']: r for r in original_rois}
    in_scope = set(by_id)-EXCLUDED_ROIS
    if sorted(scope.get('roi_ids_in_scope', [])) != sorted(in_scope) or len(in_scope) != 31:
        raise ValueError('Scope ROI IDs must retain every original ROI except 30,31,32.')
    # Excluded boxes are used only for validation, not as analysis seeds or targets.
    analysis_rois = {key: value for key, value in by_id.items() if key in in_scope}
    pairs, seen = [], set()
    for raw in scope['pairs']:
        ids = raw.get('roi_ids')
        if not isinstance(ids, list) or len(ids) != 2 or any(type(i) is not int for i in ids):
            raise ValueError('Each retained pair must contain two integer ROI IDs.')
        if ids[0] >= ids[1] or EXCLUDED_ROIS.intersection(ids):
            raise ValueError(f'Excluded, repeated or reversed ROI IDs in retained pair: {ids}')
        pair = new_pair(*ids, 'retained_scope_file')
        validate_pair(pair, analysis_rois)
        if pair['pair_id'] in seen:
            raise ValueError('Duplicate retained pair.')
        seen.add(pair['pair_id'])
        info, _, _, _, _ = geometry(pair, analysis_rois, board.shape)
        if raw.get('context_bbox_aligned_image') != info['context_bbox_aligned_image']:
            raise ValueError(f'{pair["pair_id"]}: retained context differs from ROI-derived context.')
        if not np.isclose(raw['center_distance_px'], info['center_distance_px']):
            raise ValueError(f'{pair["pair_id"]}: recorded center distance is inconsistent.')
        box = info['context_bbox_aligned_image']
        for excluded_id in EXCLUDED_ROIS:
            r = by_id[excluded_id]
            if (min(box['x']+box['width'], r['x']+r['width']) > max(box['x'], r['x']) and
                    min(box['y']+box['height'], r['y']+r['height']) > max(box['y'], r['y'])):
                raise ValueError(f'{pair["pair_id"]}: context intersects excluded ROI {excluded_id}. No analysis started.')
        pairs.append(pair)
    covered = {i for pair in pairs for i in pair['roi_ids']}
    if sorted(scope.get('covered_roi_ids', [])) != sorted(covered):
        raise ValueError('Covered ROI IDs differ from actual retained pair endpoints.')
    if sorted(scope.get('uncovered_roi_ids_in_scope', [])) != sorted(in_scope-covered):
        raise ValueError('Uncovered ROI IDs differ from the retained pair list.')
    provenance = dict(retained_pairs=str(path), retained_pairs_sha256=sha256(path),
                      roi_json=str(roi_path), roi_json_sha256=sha256(roi_path),
                      source_image=str(source), source_sha256=sha256(source),
                      image_width=board.shape[1], image_height=board.shape[0],
                      original_pair_list_loaded=False, original_review_loaded=False,
                      original_pair_list_provenance_only=scope.get('source_pairs'))
    return dict(inputs=provenance, board=board, rois=analysis_rois, pairs=pairs), scope


def run_scope(retained_path, output_root, confirmed_no_bridge=False):
    if not confirmed_no_bridge:
        raise ValueError('Explicit --confirmed-no-bridge acknowledgment is required.')
    config = copy.deepcopy(reference.CONFIG)
    reference.bridge.validate_config(config['analysis'])
    data, scope = load_scope(retained_path)
    originals = copy.deepcopy(data['pairs'])
    # This list is created only from retained_pairs.json, never from 33-pair input.
    results = [reference.analyze_reference_pair(data, pair, config) for pair in data['pairs']]
    if data['pairs'] != originals:
        raise RuntimeError('Unexpected mutation of in-memory pair definitions.')
    for key, hashkey in (('retained_pairs', 'retained_pairs_sha256'), ('roi_json', 'roi_json_sha256'),
                         ('source_image', 'source_sha256')):
        if sha256(data['inputs'][key]) != data['inputs'][hashkey]:
            raise ValueError('Input changed during analysis. No results written.')
    now = datetime.now().astimezone()
    board_name = Path(data['inputs']['source_image']).parent.parent.name
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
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
        report['scope_source'] = data['inputs']['retained_pairs']
        report['output_images'] = paths
        (folder/'pair_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        pair_reports.append(report)
        pair_rows.append(dict(pair_id=pair['pair_id'], roi_a=pair['roi_ids'][0], roi_b=pair['roi_ids'][1],
                              category=report['category'], reference='user_confirmed_no_bridge',
                              candidate_methods=[m['method'] for m in report['methods'] if m['category'] == 'false_alarm_candidate'],
                              insufficient_methods=[m['method'] for m in report['methods'] if m['category'] == 'insufficient_data'],
                              geometry_warnings=report['geometry']['warnings'], pair_report=str(folder/'pair_report.json')))
        for row in report['methods']:
            nominal = row['threshold_metrics'][1] if len(row['threshold_metrics']) == 3 else {}
            method_rows.append(dict(row, nominal_corridor_area_px=nominal.get('corridor_foreground_area_px'),
                                    nominal_gap_foreground_fraction=nominal.get('gap_foreground_fraction')))
        summary_tiles.append((f'{pair["pair_id"]} | scoped OK reference', report['category'], images['context']))
    reference.write_csv(output/'pair_summary.csv', pair_rows)
    reference.write_csv(output/'pair_method_metrics.csv', method_rows)
    sheet_dir = output/'contact_sheets'
    sheet_dir.mkdir()
    sheet_paths = []
    for method in ('summary',)+reference.bridge.METHODS:
        tiles = summary_tiles if method == 'summary' else [
            (f'{report["pair_id"]} | {method}', next(m['category'] for m in report['methods'] if m['method'] == method),
             images.get(f'{method}_overlay', images['context'])) for images, report in results]
        for start in range(0, len(tiles), 12):
            path = sheet_dir/f'{method}_{start//12+1:02d}.png'
            write_image(path, contact_sheet(tiles[start:start+12]))
            sheet_paths.append(str(path))
    counts = Counter(p['category'] for p in pair_reports)
    errors = sum(any(m['processing_status'] != 'processed' for m in p['methods']) for p in pair_reports)
    covered = sorted({i for p in data['pairs'] for i in p['roi_ids']})
    in_scope = sorted(data['rois'])
    report = dict(
        schema_version=1, operation='scoped_bridge_free_reference_experiment', created_at=now.isoformat(),
        inputs=data['inputs'], config=config, user_reference='User confirmed this PCB OK and free of solder bridges.',
        original_roi_count=34, roi_in_scope_count=len(in_scope), roi_in_scope_ids=in_scope,
        excluded_roi_ids=sorted(EXCLUDED_ROIS), covered_roi_count=len(covered), covered_roi_ids=covered,
        uncovered_roi_ids_in_scope=sorted(set(in_scope)-set(covered)),
        pair_count=len(pair_reports), successful_pair_count=len(pair_reports)-errors, error_pair_count=errors,
        method_metric_row_count=len(method_rows), new_pairs_generated=0,
        executed_pair_ids=[p['pair_id'] for p in data['pairs']],
        category_counts={c: counts[c] for c in reference.CATEGORIES},
        category_pair_ids={c: [p['pair_id'] for p in pair_reports if p['category'] == c] for c in reference.CATEGORIES},
        method_category_counts={method: {c: sum(m['category'] == c for p in pair_reports for m in p['methods']
                                      if m['method'] == method) for c in reference.CATEGORIES} for method in reference.bridge.METHODS},
        no_morphology_closing=True, automatic_real_bridge_classification=False, generalized_accuracy_estimated=False,
        scope_selected_after_observing_prior_reference_results=True,
        category_policy='Reuse unchanged optical gates and aggregation from experiment_solder_bridge_ok_reference.py. '
                        'A candidate remains a potential false alarm on the known-negative board, not a bridge verdict. '
                        'No-connection requires every method/threshold measurable with no spanning region. Otherwise insufficient.',
        limitations=[
            'ROI 30,31,32 are excluded from targets, contexts and seed definitions. Original ROI files remain intact.',
            '31 ROIs are in scope, but only endpoints of the 29 retained pairs are tested; uncovered IDs are listed explicitly.',
            'Scope was selected after observing this same reference image. Fewer candidates do not demonstrate improved general accuracy.',
            'One user-confirmed negative board cannot measure bridge sensitivity, general accuracy or independent false-alarm rates.',
            'Geometric pair selection does not confirm electrical adjacency. Bright connected regions are not verified solder.',
            'Missing endpoint support, third ROI, clipped corridor or method disagreement can make measurements insufficient.',
            'No source data, old review status, old script or PyQt/camera integration was changed.',
        ], implementation_sha256={str(Path(__file__).resolve()): sha256(__file__),
                                    str(Path(reference.__file__).resolve()): sha256(reference.__file__),
                                    str(Path(reference.bridge.__file__).resolve()): sha256(reference.bridge.__file__)},
        outputs=dict(pair_summary_csv=str(output/'pair_summary.csv'), method_metrics_csv=str(output/'pair_method_metrics.csv'),
                     contact_sheets=sheet_paths), pairs=pair_reports)
    (output/'scope_experiment_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Results: {output}\nPairs processed: {len(pair_reports)}; processing errors: {errors}')
    print(f'ROI in scope: {len(in_scope)}; actually covered: {len(covered)}; IDs: {covered}')
    print(f'In-scope ROI IDs without pairs: {report["uncovered_roi_ids_in_scope"]}')
    for category in reference.CATEGORIES:
        print(f'{category}: {counts[category]}')
    print('No real bridge verdict or general accuracy claim. Original 33-pair list was not loaded.')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--retained-pairs', type=Path, required=True)
    parser.add_argument('--confirmed-no-bridge', action='store_true')
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_bridge_scoped_ok_reference')
    args = parser.parse_args()
    try:
        _, report = run_scope(args.retained_pairs, args.output_root, args.confirmed_no_bridge)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 2 if report['error_pair_count'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
