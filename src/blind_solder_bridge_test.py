"""Frozen, label-free OpenCV trials on the 29 retained PCB pin pairs.

init --scope retained_pairs.json --alignment-reference aligned_reference.png
run --session SESSION_DIR --image CAMERA_IMAGE
seal --session SESSION_DIR --expected-trials N

No answer-key argument exists here. Ground truth is handled only by the separate
evaluate_blind_solder_bridge_test.py after the whole session has been sealed.
Input file/folder names are never parsed or used as prediction features.
"""
import argparse
import copy
import csv
import hashlib
import json
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import experiment_solder_bridge as optical
import review_bridge_pairs as geometry_tools
from pcb_outline import detect_outline, read_image, write_image, verify_alignment


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('otsu', 'clahe_otsu', 'adaptive')
STATES = ('bridge_candidate', 'no_connection_observed', 'insufficient_data')
EXCLUDED = {30, 31, 32}
ALGORITHM_ID = 'frozen_original_corridor_v1'
DEPENDENCIES = ('blind_solder_bridge_test.py', 'pcb_outline.py', 'experiment_solder_bridge.py',
                'review_bridge_pairs.py', 'inspect_individual_solder_rois.py', 'test_pcb_rois.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def new_id(prefix):
    return prefix+'_'+datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8]


@contextmanager
def exclusive_session(session):
    path = Path(session)/'.writer.lock'
    try:
        handle = path.open('x', encoding='ascii')
    except FileExistsError as exc:
        raise ValueError('Another session operation is running; writer lock exists.') from exc
    try:
        handle.write('exclusive session operation\n')
        handle.close()
        yield
    finally:
        handle.close()
        path.unlink()  # only the lock created by this invocation


def technical_scope(scope_path):
    """Extract geometry only; never read historical trials or their labels."""
    scope_path = Path(scope_path).resolve()
    source = json.loads(scope_path.read_text(encoding='utf-8-sig'))
    if source.get('operation') != 'geometric_pair_list_filtered_by_user_scope' or source.get('pair_count') != 29 or len(source.get('pairs', [])) != 29:
        raise ValueError('Expected retained_pairs.json with exactly 29 pairs.')
    if source.get('coordinate_space') != 'full_resolution_aligned_image' or set(source.get('excluded_roi_ids', [])) != EXCLUDED:
        raise ValueError('Unexpected coordinate space or excluded ROI scope.')
    roi_path = Path(source['roi_json']).resolve()
    if digest(roi_path) != source['roi_json_sha256']:
        raise ValueError('ROI geometry hash differs from scope provenance.')
    rois = json.loads(roi_path.read_text(encoding='utf-8-sig'))
    if (rois.get('image_width'), rois.get('image_height')) != (2258, 2258):
        raise ValueError('Expected 2258 x 2258 canonical coordinates.')
    for key, expected in (('origin', 'top_left'), ('units', 'pixels'), ('x_axis', 'right'), ('y_axis', 'down')):
        if rois.get(key) != expected:
            raise ValueError('Unsupported ROI coordinate convention.')
    clean_rois = {}
    for raw in rois['rois']:
        if any(type(raw.get(k)) is not int for k in ('id', 'x', 'y', 'width', 'height')):
            raise ValueError('ROI geometry must contain integers.')
        i, x, y, w, h = (raw[k] for k in ('id', 'x', 'y', 'width', 'height'))
        if i in clean_rois or min(x, y) < 0 or min(w, h) <= 0 or x+w > 2258 or y+h > 2258:
            raise ValueError('Invalid or duplicate ROI geometry.')
        clean_rois[i] = {k: raw[k] for k in ('id', 'x', 'y', 'width', 'height')}
    if set(clean_rois) != set(range(1, 35)):
        raise ValueError('Expected all 34 original ROI coordinates.')
    pairs, seen = [], set()
    for raw in source['pairs']:
        ids = raw['roi_ids']
        if len(ids) != 2 or any(type(i) is not int or i not in clean_rois for i in ids) or ids[0] >= ids[1] or EXCLUDED.intersection(ids):
            raise ValueError('Invalid or excluded pair endpoint.')
        pair_id = f'P_{ids[0]:02d}_{ids[1]:02d}'
        if pair_id in seen:
            raise ValueError('Duplicate retained pair.')
        seen.add(pair_id)
        # These fields are geometric configuration, not fault locations or labels.
        pairs.append(dict(pair_id=pair_id, roi_ids=list(ids), corridor_width_factor=1.0))
    covered = sorted({i for p in pairs for i in p['roi_ids']})
    if covered != source['covered_roi_ids']:
        raise ValueError('Retained pair coverage does not match scope metadata.')
    return dict(width=2258, height=2258, excluded_roi_ids=sorted(EXCLUDED),
                rois=[r for i, r in sorted(clean_rois.items()) if i not in EXCLUDED], pairs=pairs,
                covered_roi_ids=covered, uncovered_roi_ids_in_scope=sorted(set(clean_rois)-EXCLUDED-set(covered)))


def init_session(scope_path, alignment_reference, output_root):
    scope = technical_scope(scope_path)
    if optical.CONFIG['opening_iterations'] != 0:
        raise ValueError('This frozen detector requires the original no-morphology configuration.')
    reference = read_image(alignment_reference)
    if reference.shape[:2] != (scope['height'], scope['width']):
        raise ValueError('Alignment-only reference dimensions differ from ROI coordinates.')
    by_id = {r['id']: r for r in scope['rois']}
    for pair in scope['pairs']:
        geometry_tools.geometry(pair, by_id, reference.shape)
    session_id = new_id('S')
    session = Path(output_root).resolve()/session_id
    session.mkdir(parents=True, exist_ok=False)
    write_image(session/'alignment_reference.png', reference)
    json_write(session/'technical_scope.json', scope)
    protocol = dict(schema_version=1, session_id=session_id, created_at=datetime.now().astimezone().isoformat(),
                    algorithm_id=ALGORITHM_ID, methods=list(METHODS), states=list(STATES),
                    optical_config=copy.deepcopy(optical.CONFIG), geometry_config=copy.deepcopy(geometry_tools.CONFIG),
                    minimum_spanning_gap_projection_fraction=.90, canonical_size=[scope['width'], scope['height']],
                    opencv_version=cv2.__version__, numpy_version=np.__version__,
                    source_scope_sha256=digest(scope_path), alignment_reference_role='registration_only_not_quality_comparison',
                    code_sha256={str((Path(__file__).parent/name).resolve()): digest(Path(__file__).parent/name) for name in DEPENDENCIES},
                    labels_available_to_detector=False, automatic_parameter_updates=False,
                    per_pair_special_cases=False, no_morphology_closing=True,
                    coverage_note='29 geometric pairs; electrical adjacency unverified; ROI 30,31,32 excluded.')
    json_write(session/'protocol.json', protocol)
    files = {name: digest(session/name) for name in ('protocol.json', 'technical_scope.json', 'alignment_reference.png')}
    json_write(session/'PROTOCOL_LOCK.json', dict(schema_version=1, files=files))
    print(f'Session: {session}\nProtocol fingerprint: {digest(session/"PROTOCOL_LOCK.json")}')
    return session


def verify_protocol(session):
    session = Path(session).resolve()
    lock = json.loads((session/'PROTOCOL_LOCK.json').read_text(encoding='utf-8'))
    if set(lock['files']) != {'protocol.json', 'technical_scope.json', 'alignment_reference.png'}:
        raise ValueError('Unexpected protocol lock files.')
    for name, expected in lock['files'].items():
        if digest(session/name) != expected:
            raise ValueError('Frozen protocol/reference modified.')
    protocol = json.loads((session/'protocol.json').read_text(encoding='utf-8'))
    for path, expected in protocol['code_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Detection code changed after session initialization. Start a new session.')
    if protocol['opencv_version'] != cv2.__version__ or protocol['numpy_version'] != np.__version__:
        raise ValueError('Frozen software versions changed.')
    if protocol['geometry_config'] != geometry_tools.CONFIG:
        raise ValueError('Geometry configuration differs from the frozen protocol.')
    return protocol, json.loads((session/'technical_scope.json').read_text(encoding='utf-8'))


def probe_metrics(mask, corridor, gap, along, seeds, valid_geometry, minimum):
    constrained = cv2.bitwise_and(mask, corridor)
    eight, _ = optical.spanning_components(constrained, *seeds, gap, minimum, connectivity=8)
    four, spanning = optical.spanning_components(constrained, *seeds, gap, minimum, connectivity=4)
    bins = np.floor(along).astype(int)
    gap_bins = np.unique(bins[gap > 0])
    span_bins = np.unique(bins[(gap > 0) & (spanning > 0)])
    gap_pixels = int(np.count_nonzero(gap))
    return dict(measurable=bool(valid_geometry and four['endpoint_support_sufficient']),
                endpoint_a_pixels=four['endpoint_a_foreground_pixels'], endpoint_b_pixels=four['endpoint_b_foreground_pixels'],
                eight_spanning_count=eight['spanning_component_count'], four_spanning_count=four['spanning_component_count'],
                gap_foreground_fraction=float(np.count_nonzero((gap > 0) & (constrained > 0))/gap_pixels) if gap_pixels else None,
                gap_projection_fraction=float(len(span_bins)/len(gap_bins)) if len(gap_bins) else None), constrained, spanning


def method_state(probes, geometry_valid, projection_gate):
    valid = [p for p in probes if p['measurable']]
    if any(p['four_spanning_count'] > 0 and p['gap_projection_fraction'] is not None and p['gap_projection_fraction'] >= projection_gate for p in valid):
        return 'bridge_candidate'
    if geometry_valid and len(valid) == len(probes) and all(p['eight_spanning_count'] == 0 for p in valid):
        return 'no_connection_observed'
    return 'insufficient_data'


def pair_state(methods):
    values = [m['status'] for m in methods]
    if 'bridge_candidate' in values:
        return 'bridge_candidate'
    if values and all(v == 'no_connection_observed' for v in values):
        return 'no_connection_observed'
    return 'insufficient_data'


def analyze_aligned_pair(board, pair, rois, protocol):
    cfg = protocol['optical_config']
    info, corridor, gap, along, _ = geometry_tools.geometry(pair, rois, board.shape)
    box = info['context_bbox_aligned_image']
    x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
    crop = board[y:y+h, x:x+w].copy()
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    seeds = []
    for roi_id in pair['roi_ids']:
        r = rois[roi_id]
        inset = round(min(r['width'], r['height'])*cfg['seed_inset_fraction'])
        seeds.append(cv2.bitwise_and(geometry_tools.bbox_mask(r, box, gray.shape, inset), corridor))
    geometry_valid = bool(info['center_line_box_gap_px'] > 0 and np.any(gap) and
                          not info['third_roi_ids_in_corridor'] and not info['corridor_clipped_to_context'])
    images = dict(input_crop=crop, gray=gray, corridor=corridor, gap=gap, seed_a=seeds[0], seed_b=seeds[1])
    methods = []
    for method in METHODS:
        prepared, masks, parameters = optical.threshold_variants(gray, method, cfg)
        probes = []
        for i, mask in enumerate(masks):
            probe, constrained, spanning = probe_metrics(mask, corridor, gap, along, seeds, geometry_valid, cfg['min_endpoint_foreground_pixels'])
            probe['threshold_index'] = i
            probes.append(probe)
            images[f'{method}_mask_{i}'] = constrained
            if i == 1:
                images[f'{method}_spanning'] = spanning
        images[f'{method}_preprocessed'] = prepared
        status = method_state(probes, geometry_valid, protocol['minimum_spanning_gap_projection_fraction'])
        warnings = list(info['warnings'])
        if any(not p['measurable'] for p in probes):
            warnings.append('SOME_THRESHOLDS_NOT_MEASURABLE')
        if len({p['four_spanning_count'] > 0 for p in probes if p['measurable']}) > 1:
            warnings.append('THRESHOLD_DEPENDENT_OPTICAL_CONTINUITY')
        methods.append(dict(method=method, status=status, threshold_metrics=probes, parameters=parameters, reasons=warnings))
    status = pair_state(methods)
    reasons = sorted({r for m in methods for r in m['reasons']})
    if status == 'bridge_candidate':
        reasons.append('ENDPOINT_SUPPORTED_OPTICAL_PATH_NOT_A_CONFIRMED_BRIDGE')
    elif status == 'no_connection_observed':
        reasons.append('NO_SPANNING_COMPONENT_IN_TESTED_THRESHOLDS_NOT_A_PCB_OK_VERDICT')
    return images, dict(pair_id=pair['pair_id'], roi_ids=pair['roi_ids'], status=status,
                        geometry=info, methods=methods, reasons=reasons, electrical_adjacency_verified=False)


def predict(image, reference, scope, protocol):
    """Pure detection boundary: pixels and frozen technical config only."""
    cv2.setRNGSeed(0)
    diagnostics, alignment = detect_outline(image, output_size=tuple(protocol['canonical_size']))
    aligned = diagnostics.get('07_board_aligned')
    registration = verify_alignment(aligned, reference) if alignment['success'] and aligned is not None else dict(passed=False, reason='Outline/alignment rejected.')
    valid = alignment['success'] and registration['passed']
    alignment['content_registration'] = registration
    alignment['accepted_for_pair_analysis'] = bool(valid)
    if not valid:
        rows = [dict(pair_id=p['pair_id'], roi_ids=p['roi_ids'], status='insufficient_data', methods=[],
                     reasons=['ALIGNMENT_NOT_CONFIRMED'], electrical_adjacency_verified=False) for p in scope['pairs']]
        return None, diagnostics, alignment, [(None, row) for row in rows]
    rois = {r['id']: r for r in scope['rois']}
    results = [analyze_aligned_pair(aligned, p, rois, protocol) for p in scope['pairs']]
    return aligned, diagnostics, alignment, results


def file_manifest(directory, excluded=()):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p.name not in excluded}


def check_trial(trial):
    seal = json.loads((trial/'TRIAL_SEAL.json').read_text(encoding='utf-8'))
    if file_manifest(trial, ('TRIAL_SEAL.json',)) != seal['files']:
        raise ValueError(f'Trial artifacts modified: {trial.name}')
    report = json.loads((trial/'result.json').read_text(encoding='utf-8'))
    if report['trial_id'] != trial.name:
        raise ValueError('Trial ID mismatch.')
    return report


def run_trial(session, image_path):
    session = Path(session).resolve()
    with exclusive_session(session):
        if (session/'SESSION_SEAL.json').exists():
            raise ValueError('Session is sealed; no more trials can be added.')
        protocol, scope = verify_protocol(session)
        # File name/path is used only for opening bytes; it is not passed to predict().
        input_bytes = Path(image_path).read_bytes()
        image = cv2.imdecode(np.frombuffer(input_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Camera image could not be decoded; no trial started.')
        trial_id = new_id('T')
        trial = session/trial_id
        trial.mkdir(exist_ok=False)
        (trial/'input_original.bin').write_bytes(input_bytes)
        write_image(trial/'input.png', image)
        try:
            aligned, diagnostics, alignment, results = predict(image, read_image(session/'alignment_reference.png'), scope, protocol)
        except (ValueError, cv2.error) as exc:
            aligned, diagnostics = None, {}
            alignment = dict(accepted_for_pair_analysis=False, reason=str(exc))
            results = [(None, dict(pair_id=p['pair_id'], roi_ids=p['roi_ids'], status='insufficient_data',
                                   methods=[], reasons=['PROCESSING_ERROR: '+str(exc)])) for p in scope['pairs']]
        if aligned is not None:
            write_image(trial/'aligned.png', aligned)
        adir = trial/'alignment'
        adir.mkdir()
        for name, pixels in diagnostics.items():
            write_image(adir/f'{name}.png', pixels)
        records = []
        for images, row in results:
            if images is not None:
                folder = trial/'pairs'/row['pair_id']
                folder.mkdir(parents=True)
                for name, pixels in images.items():
                    write_image(folder/f'{name}.png', pixels)
                row['artifact_directory'] = folder.relative_to(trial).as_posix()
            records.append(row)
        counts = Counter(r['status'] for r in records)
        marked = (aligned if aligned is not None else image).copy()
        if aligned is not None:
            for row in records:
                if row['status'] != 'bridge_candidate':
                    continue
                b = row['geometry']['context_bbox_aligned_image']
                cv2.rectangle(marked, (b['x'], b['y']), (b['x']+b['width']-1, b['y']+b['height']-1), (0, 0, 255), 3)
                cv2.putText(marked, row['pair_id'], (b['x'], max(20, b['y']-5)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
        cv2.putText(marked, f'Candidates: {counts["bridge_candidate"]}; insufficient: {counts["insufficient_data"]}; NO PCB OK/NG VERDICT',
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 180, 255), 2, cv2.LINE_AA)
        write_image(trial/'suspected_pairs.png', marked)
        csv_write(trial/'pairs.csv', [dict(pair_id=r['pair_id'], roi_ids=r['roi_ids'], status=r['status'], reasons=r['reasons']) for r in records])
        csv_write(trial/'method_metrics.csv', [dict(pair_id=r['pair_id'], **m) for r in records for m in r['methods']]
                  or [dict(note='No pair metrics: alignment/processing not confirmed.')])
        report = dict(schema_version=1, trial_id=trial_id, session_id=protocol['session_id'],
                      created_at=datetime.now().astimezone().isoformat(), input_sha256=hashlib.sha256(input_bytes).hexdigest(),
                      algorithm_id=protocol['algorithm_id'], protocol_lock_sha256=digest(session/'PROTOCOL_LOCK.json'),
                      alignment=alignment, pair_count=len(records), pair_counts={s: counts[s] for s in STATES},
                      covered_roi_ids=scope['covered_roi_ids'], excluded_roi_ids=scope['excluded_roi_ids'],
                      uncovered_roi_ids_in_scope=scope['uncovered_roi_ids_in_scope'],
                      labels_read=False, per_trial_parameter_updates=False, overall_quality_verdict=None, pairs=records)
        json_write(trial/'result.json', report)
        md = [f'# Blind trial {trial_id}', '', 'No ground-truth label was supplied to detection.',
              'Optical candidates are not confirmed bridges. No connection / insufficient are not PCB OK verdicts.', '',
              '| Pair | State | Valid thresholds / 3 per method | Nominal gap foreground fraction | Reasons |',
              '|---|---|---|---|---|']
        for row in records:
            valid = '; '.join(f'{m["method"]}: {sum(p["measurable"] for p in m["threshold_metrics"])}/3' for m in row['methods']) or 'unavailable'
            fractions = '; '.join(f'{m["method"]}: {m["threshold_metrics"][1]["gap_foreground_fraction"]}' for m in row['methods']) or 'unavailable'
            md.append(f'| {row["pair_id"]} | {row["status"]} | {valid} | {fractions} | {"; ".join(row["reasons"])} |')
        md += ['', 'Detailed threshold values, endpoint pixel counts, connectivity and gap coverage are in result.json / method_metrics.csv.',
               'No aligned image/crops are fabricated if alignment fails. All pairs then remain insufficient_data.']
        (trial/'report.md').write_text('\n'.join(md)+'\n', encoding='utf-8')
        json_write(trial/'TRIAL_SEAL.json', dict(trial_id=trial_id, files=file_manifest(trial)))
        print(f'Trial: {trial}\nCounts: {report["pair_counts"]}\nTrial fingerprint: {digest(trial/"TRIAL_SEAL.json")}')
        return trial, report


def seal_session(session, expected_trials):
    session = Path(session).resolve()
    with exclusive_session(session):
        if (session/'SESSION_SEAL.json').exists():
            raise ValueError('Session already sealed; never overwrite it.')
        protocol, scope = verify_protocol(session)
        trials = sorted(p for p in session.iterdir() if p.is_dir() and p.name.startswith('T_'))
        if expected_trials < 1 or len(trials) != expected_trials:
            raise ValueError(f'Expected {expected_trials} complete trials; found {len(trials)}.')
        trial_entries = []
        for trial in trials:
            result = check_trial(trial)
            if result['session_id'] != protocol['session_id'] or result['protocol_lock_sha256'] != digest(session/'PROTOCOL_LOCK.json'):
                raise ValueError('Trial protocol/session mismatch.')
            trial_entries.append(dict(trial_id=trial.name, trial_seal_sha256=digest(trial/'TRIAL_SEAL.json'),
                                      input_sha256=result['input_sha256']))
        known = {'protocol.json', 'technical_scope.json', 'alignment_reference.png', 'PROTOCOL_LOCK.json', '.writer.lock'} | {p.name for p in trials}
        if {p.name for p in session.iterdir()} != known:
            raise ValueError('Unexpected artifacts in the session; answer keys must stay elsewhere.')
        seal = dict(schema_version=1, session_id=protocol['session_id'], sealed_at=datetime.now().astimezone().isoformat(),
                    expected_trial_count=expected_trials, protocol_lock_sha256=digest(session/'PROTOCOL_LOCK.json'),
                    trials=trial_entries, detection_closed=True,
                    lock_note='Logical closure plus SHA-256 tamper detection, not administrator-proof write-once storage. '
                              'Keep the printed seal hash independently before opening the answer key.')
        json_write(session/'SESSION_SEAL.json', seal)
        print(f'Sealed session: {session}\nSESSION_SEAL_SHA256={digest(session/"SESSION_SEAL.json")}')
        return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest='command', required=True)
    init = subs.add_parser('init')
    init.add_argument('--scope', type=Path, required=True)
    init.add_argument('--alignment-reference', type=Path, required=True)
    init.add_argument('--output-root', type=Path, default=ROOT/'results'/'blind_solder_bridge_tests')
    run = subs.add_parser('run')
    run.add_argument('--session', type=Path, required=True)
    run.add_argument('--image', type=Path, required=True)
    seal = subs.add_parser('seal')
    seal.add_argument('--session', type=Path, required=True)
    seal.add_argument('--expected-trials', type=int, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'init':
            init_session(args.scope, args.alignment_reference, args.output_root)
        elif args.command == 'run':
            run_trial(args.session, args.image)
        else:
            seal_session(args.session, args.expected_trials)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
