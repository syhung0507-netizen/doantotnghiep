"""Independent geometry/anchor experiments; immutable 29-pair OK reference.

python -B src/experiment_solder_bridge_improvement.py --retained-pairs retained_pairs.json --baseline-dir baseline_run --diagnosis-dir diagnosis_run --confirmed-no-bridge

Branch A keeps the third-pin guard unless verified pad outlines are available;
this experiment has no such outlines and only exports geometry evidence.
Branch B tests fixed, image-derived anchor hypotheses on the six diagnosed
endpoint cases. Gap pixels, context thresholds and category rules stay fixed.
No closing, dilation, physical bridge labels or deployment into old scripts.
"""
import argparse
import copy
import csv
import inspect
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import experiment_solder_bridge_scoped_ok_reference as scoped
import experiment_solder_bridge_ok_reference as reference
import review_bridge_pairs as review
from pcb_outline import read_image, write_image


ROOT = Path(__file__).resolve().parents[1]
A_TARGETS = {'P_05_11', 'P_08_10', 'P_23_25', 'P_26_28'}
B_TARGETS = {'P_03_04', 'P_04_11', 'P_12_13', 'P_12_14', 'P_16_17', 'P_26_27'}
ANCHOR_CONFIG = {
    'gaussian_kernel': 3, 'clahe_clip': 2.0, 'clahe_grid': [4, 4],
    'otsu_probe_delta': 5.0, 'min_area_fraction': .01, 'max_area_fraction': .85,
    'max_normalized_center_distance': .8, 'min_solidity': .45, 'min_side_px': 5,
    'min_probe_iou': .50, 'min_stable_pixels': 8, 'min_original_gray_contrast': 6.0,
    'edge_canny_low': 40, 'edge_canny_high': 100,
}


def validate_inputs(retained, baseline_dir, diagnosis_dir):
    data, scope = scoped.load_scope(retained)
    baseline_dir, diagnosis_dir = Path(baseline_dir).resolve(), Path(diagnosis_dir).resolve()
    baseline_path = baseline_dir/'scope_experiment_report.json'
    diagnosis_path = diagnosis_dir/'analysis_report.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8-sig'))
    diagnosis = json.loads(diagnosis_path.read_text(encoding='utf-8-sig'))
    expected_ids = {p['pair_id'] for p in data['pairs']}
    if baseline.get('operation') != 'scoped_bridge_free_reference_experiment' or set(baseline['executed_pair_ids']) != expected_ids:
        raise ValueError('Baseline is not the exact current 29-pair experiment.')
    for key, value in data['inputs'].items():
        if key in baseline['inputs'] and baseline['inputs'][key] != value:
            raise ValueError(f'Baseline provenance mismatch: {key}')
    if Path(diagnosis['source_directory']).resolve() != baseline_dir or set(diagnosis['insufficient_pair_ids']) != A_TARGETS | B_TARGETS:
        raise ValueError('Diagnosis does not refer to this baseline and its ten insufficient pairs.')
    if not (diagnosis_dir/'analysis_report.md').is_file() or not (diagnosis_dir/'insufficient_pairs_contact_sheet.png').is_file():
        raise FileNotFoundError('Diagnosis Markdown/contact sheet missing.')
    read_image(diagnosis_dir/'insufficient_pairs_contact_sheet.png')
    with (baseline_dir/'pair_summary.csv').open(encoding='utf-8-sig', newline='') as handle:
        summary = list(csv.DictReader(handle))
    if len(summary) != 29 or {r['pair_id']: r['category'] for r in summary} != {p['pair_id']: p['category'] for p in baseline['pairs']}:
        raise ValueError('Baseline summary CSV and JSON disagree.')
    with (baseline_dir/'pair_method_metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
        methods = list(csv.DictReader(handle))
    if len(methods) != 87 or {(r['pair_id'], r['method']) for r in methods} != {(p, m) for p in expected_ids for m in reference.bridge.METHODS}:
        raise ValueError('Baseline method CSV must contain all 87 pair/method rows.')
    for p in baseline['pairs']:
        for m in p['methods']:
            row = next(v for v in methods if (v['pair_id'], v['method']) == (p['pair_id'], m['method']))
            if json.loads(row['threshold_metrics']) != m['threshold_metrics'] or row['category'] != m['category']:
                raise ValueError('Baseline CSV threshold metrics disagree with JSON.')
    hashes = {str(path): review.sha256(path) for path in (
        Path(retained).resolve(), baseline_path, baseline_dir/'pair_summary.csv', baseline_dir/'pair_method_metrics.csv',
        diagnosis_path, diagnosis_dir/'analysis_report.md', diagnosis_dir/'pair_causes.csv',
        Path(data['inputs']['roi_json']), Path(data['inputs']['source_image']))}
    return data, baseline, diagnosis, hashes


def local_anchor(crop, config):
    """Fixed photometric component hypothesis; not a verified pad outline."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    prepared = cv2.createCLAHE(config['clahe_clip'], tuple(config['clahe_grid'])).apply(
        cv2.GaussianBlur(gray, (config['gaussian_kernel'],)*2, 0))
    level, _ = cv2.threshold(prepared, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    levels = [float(np.clip(level+d, 0, 255)) for d in (-config['otsu_probe_delta'], 0, config['otsu_probe_delta'])]
    masks = [cv2.threshold(prepared, value, 255, cv2.THRESH_BINARY)[1] for value in levels]
    n, labels, stats, centers = cv2.connectedComponentsWithStats(masks[1], connectivity=8)
    candidates, diagnostics = [], []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        fraction = area/(w*h)
        distance = float(np.linalg.norm(centers[idx]-np.array([w/2, h/2]))/(.5*np.hypot(w, h)))
        contours, _ = cv2.findContours(((labels == idx)*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(contour))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = contour_area/hull_area if hull_area else 0.
        reasons = []
        if not config['min_area_fraction'] <= fraction <= config['max_area_fraction']:
            reasons.append('AREA_FRACTION_OUTSIDE_GATES')
        if distance > config['max_normalized_center_distance']:
            reasons.append('TOO_FAR_FROM_ROI_CENTER')
        if solidity < config['min_solidity']:
            reasons.append('LOW_SOLIDITY')
        if min(stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT]) < config['min_side_px']:
            reasons.append('TOO_THIN_OR_SMALL')
        diagnostics.append(dict(component_id=idx, area_px=area, area_fraction=fraction,
                                normalized_center_distance=distance, solidity=solidity, rejection_reasons=reasons))
        if not reasons:
            candidates.append((distance, idx))
    images = dict(original=crop, gray=gray, clahe=prepared, nominal_mask=masks[1],
                  edges=cv2.Canny(gray, config['edge_canny_low'], config['edge_canny_high']))
    if not candidates:
        images['stable_anchor'] = np.zeros_like(gray)
        return images, dict(accepted=False, rejection_reasons=['NO_COMPONENT_PASSES_FIXED_GATES'],
                            threshold_levels=levels, components=diagnostics, physical_pad_outline_verified=False)
    # Rank by geometric centrality only, never maximum bright area.
    candidates.sort()
    selected_id = candidates[0][1]
    nominal = labels == selected_id
    matched = []
    ious = []
    for mask in masks:
        count, lab = cv2.connectedComponents(mask, connectivity=8)
        scores = []
        for idx in range(1, count):
            component = lab == idx
            scores.append((float(np.count_nonzero(component & nominal)/np.count_nonzero(component | nominal)), idx))
        score, idx = max(scores, default=(0., 0))
        ious.append(score)
        matched.append(lab == idx if idx else np.zeros_like(nominal))
    stable = np.logical_and.reduce(matched)
    pixels = int(np.count_nonzero(stable))
    contrast = float(gray[stable].mean()-gray[~stable].mean()) if pixels and np.any(~stable) else None
    reasons = []
    if min(ious) < config['min_probe_iou']:
        reasons.append('LOCAL_THRESHOLD_COMPONENT_UNSTABLE')
    if pixels < config['min_stable_pixels']:
        reasons.append('INSUFFICIENT_STABLE_PIXELS')
    if contrast is None or contrast < config['min_original_gray_contrast']:
        reasons.append('LOW_OR_UNAVAILABLE_ORIGINAL_GRAY_CONTRAST')
    images['stable_anchor'] = (stable*255).astype(np.uint8)
    display = crop.copy()
    contours, _ = cv2.findContours(images['stable_anchor'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(display, contours, -1, (255, 200, 0), 1)
    images['anchor_overlay'] = display
    return images, dict(accepted=not reasons, rejection_reasons=reasons, threshold_levels=levels,
                        selected_component_id=selected_id, ranking='minimum_normalized_distance_to_ROI_center',
                        selection_not_by_largest_area=True, nominal_component_area_px=int(nominal.sum()),
                        stable_anchor_area_px=pixels, probe_component_iou=ious, original_gray_contrast=contrast,
                        components=diagnostics, physical_pad_outline_verified=False)


def place(local_mask, roi, box, shape):
    full = np.zeros(shape[:2], np.uint8)
    x, y = roi['x']-box['x'], roi['y']-box['y']
    full[y:y+roi['height'], x:x+roi['width']] = local_mask
    return full


def geometry_diagnostic(data, pair, cache):
    info, corridor, gap, _, _ = review.geometry(pair, data['rois'], data['board'].shape)
    raw, overlay, _ = review.draw_context(data, pair)
    rows = []
    for third_id in info['third_roi_ids_in_corridor']:
        roi = data['rois'][third_id]
        box_mask = review.bbox_mask(roi, info['context_bbox_aligned_image'], corridor.shape)
        local_images, anchor = cache[third_id]
        hypothesis = place(local_images['stable_anchor'], roi, info['context_bbox_aligned_image'], corridor.shape)
        intersection = (box_mask > 0) & (corridor > 0)
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(hypothesis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 80, 255), 1)
        pixels = int(np.count_nonzero(intersection))
        rows.append(dict(pair_id=pair['pair_id'], third_roi_id=third_id, box_intersection_pixels=pixels,
                         third_box_intersection_fraction=pixels/(roi['width']*roi['height']),
                         intersection_gray_max=int(gray[intersection].max()),
                         photometric_hypothesis_intersection_pixels=int(np.count_nonzero((hypothesis > 0) & (corridor > 0))),
                         photometric_hypothesis_accepted=anchor['accepted'],
                         actual_pad_outline_verified=False, physical_pair_relation_confirmed=False,
                         action='KEEP_ORIGINAL_THIRD_ROI_GUARD',
                         rationale='A bright component/edge map is not a verified full pad boundary. '
                                   'The small box-corner cases are proposals for manual review only.'))
    return dict(info=info, overlaps=rows, geometry_rule_changed=False, unresolved=True), overlay


def changed_anchors(data, pair, baseline, cache, config):
    old_images, old_report = baseline
    local = [cache[i] for i in pair['roi_ids']]
    if not all(meta['accepted'] for _, meta in local):
        return copy.deepcopy(old_images), copy.deepcopy(old_report), dict(
            applied=False, reason='LOCAL_ANCHOR_FAILED_FIXED_VALIDITY_GATES',
            anchor_roi_ids=pair['roi_ids'], failed_roi_ids=[i for i, (_, meta) in zip(pair['roi_ids'], local) if not meta['accepted']])
    info, corridor, gap, along, _ = review.geometry(pair, data['rois'], data['board'].shape)
    box = info['context_bbox_aligned_image']
    images = copy.deepcopy(old_images)
    seeds = [place(img['stable_anchor'], data['rois'][rid], box, corridor.shape)
             for rid, (img, _) in zip(pair['roi_ids'], local)]
    domain = corridor.copy()
    for rid in pair['roi_ids']:
        domain = cv2.bitwise_or(domain, review.bbox_mask(data['rois'][rid], box, corridor.shape))
    images.update(endpoint_a_seed=seeds[0], endpoint_b_seed=seeds[1], analysis_domain=domain)
    valid_geometry = bool(info['center_line_box_gap_px'] > 0 and np.any(gap)
                          and not info['third_roi_ids_in_corridor'] and not info['corridor_clipped_to_context'])
    methods, gap_checks = [], 0
    for method in reference.bridge.METHODS:
        prepared, masks, params = reference.bridge.threshold_variants(images['gray'], method, config['analysis'])
        probes, masked = [], []
        parameters = params.get('probe_thresholds', params.get('probe_c_values'))
        for idx, (mask, parameter) in enumerate(zip(masks, parameters)):
            before, before_mask = reference.threshold_metrics(images['gray'], mask, corridor, gap, along,
                [old_images['endpoint_a_seed'], old_images['endpoint_b_seed']], valid_geometry,
                config['analysis'], idx, parameter)
            metrics, after_mask = reference.threshold_metrics(images['gray'], mask, domain, gap, along, seeds,
                valid_geometry, config['analysis'], idx, parameter)
            if not np.array_equal(before_mask[gap > 0], after_mask[gap > 0]):
                raise RuntimeError('Branch B changed gap pixels; refusing experiment.')
            gap_checks += 1
            # These measurements describe the expanded endpoint domain, not the gap.
            metrics['analysis_domain_foreground_area_px'] = metrics.pop('corridor_foreground_area_px')
            metrics['analysis_domain_foreground_fraction'] = metrics.pop('corridor_foreground_fraction')
            metrics['gap_mask_identical_to_baseline'] = True
            probes.append(metrics)
            masked.append(after_mask)
        result = reference.summarize_method(probes, valid_geometry, config)
        state = [(p['four_connected_spanning_component_count'] > 0) for p in probes if p['measurable']]
        warnings = list(info['warnings'])
        if not result['all_thresholds_measurable']:
            warnings.append('ENDPOINT_SUPPORT_UNAVAILABLE_AT_SOME_THRESHOLDS')
        if len(set(state)) > 1:
            warnings.append('MEASURABLE_CONTINUITY_TRUE_FALSE_CHANGE')
        nominal = masked[1]
        display = images['original'].copy()
        contours, _ = cv2.findContours(nominal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(display, contours, -1, (255, 220, 0), 1)
        methods.append(dict(pair_id=pair['pair_id'], roi_a=pair['roi_ids'][0], roi_b=pair['roi_ids'][1],
                            method=method, processing_status='processed', **result,
                            threshold_metrics=probes, effective_parameters=params, warnings=warnings,
                            automatic_bridge_label=None))
        images.update({f'{method}_preprocessed': prepared, f'{method}_corridor_mask': nominal,
                       f'{method}_overlay': display})
    result = copy.deepcopy(old_report)
    result.update(methods=methods, category=reference.summarize_pair(methods))
    return images, result, dict(applied=True, reason='FIXED_LOCAL_IMAGE_ANCHOR_HYPOTHESIS',
        anchor_roi_ids=pair['roi_ids'], independent_of_gap_corridor=True, physical_pad_outline_verified=False,
        raw_gap_mask_unchanged_checks=gap_checks, domain='Original corridor union the two original endpoint ROI boxes.',
        no_seed_pixels_injected_into_segmentation=True)


def overlay_seeds(raw, seeds):
    result = raw.copy()
    for seed, color in zip(seeds, ((255, 100, 0), (180, 40, 230))):
        selected = seed > 0
        tint = np.full_like(raw, color)
        result[selected] = cv2.addWeighted(raw, .55, tint, .45, 0)[selected]
    return result


def comparison_image(pair_id, before, after, branch_note):
    old_images, old_report = before
    new_images, new_report = after
    tiles = [
        (f'{pair_id}: original context', f'{old_report["category"]} -> {new_report["category"]}', old_images['context']),
        ('Baseline seeds', 'Blue endpoint A; purple endpoint B', overlay_seeds(old_images['original'],
            [old_images['endpoint_a_seed'], old_images['endpoint_b_seed']])),
        ('Branch B seeds', branch_note, overlay_seeds(new_images['original'],
            [new_images['endpoint_a_seed'], new_images['endpoint_b_seed']]))]
    for method in reference.bridge.METHODS:
        old = next(m for m in old_report['methods'] if m['method'] == method)
        new = next(m for m in new_report['methods'] if m['method'] == method)
        tiles.extend([(method+' baseline', f'{old["category"]} | valid {old.get("measurable_threshold_count", 0)}/3',
                       old_images[f'{method}_corridor_mask']),
                      (method+' branch B', f'{new["category"]} | valid {new.get("measurable_threshold_count", 0)}/3',
                       new_images[f'{method}_corridor_mask']),
                      (method+' branch B overlay', 'Gap intensities/thresholds unchanged', new_images[f'{method}_overlay'])])
    # Contact sheet expects color input; convert binary masks solely for display.
    tiles = [(a, b, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im) for a, b, im in tiles]
    return review.contact_sheet(tiles, columns=3, cell_w=430, cell_h=300)


def counts(results):
    values = Counter(report['category'] for _, report in results.values())
    return {category: values[category] for category in reference.CATEGORIES}


def function_map():
    functions = {
        'original_geometry_and_third_roi_guard': review.geometry,
        'original_endpoint_seeds_and_geometry_gate': reference.bridge.analyze_pair,
        'original_otsu_clahe_adaptive': reference.bridge.threshold_variants,
        'original_connectivity': reference.bridge.spanning_components,
        'original_optical_threshold_metrics': reference.threshold_metrics,
        'original_method_category': reference.summarize_method,
        'original_pair_category': reference.summarize_pair,
        'new_local_anchor_hypothesis': local_anchor,
        'new_independent_anchor_experiment': changed_anchors,
    }
    return {name: dict(file=str(Path(inspect.getsourcefile(fn)).resolve()),
                       function=fn.__name__, line=inspect.getsourcelines(fn)[1]) for name, fn in functions.items()}


def run_experiment(retained, baseline_dir, diagnosis_dir, output_root, confirmed_no_bridge=False):
    if not confirmed_no_bridge:
        raise ValueError('Explicit --confirmed-no-bridge acknowledgment required.')
    data, saved, diagnosis, hashes = validate_inputs(retained, baseline_dir, diagnosis_dir)
    config = copy.deepcopy(saved['config'])
    reference.bridge.validate_config(config['analysis'])
    if config['analysis']['opening_iterations'] != 0:
        raise ValueError('This controlled trial requires the original no-morphology setting.')
    saved_by_id = {p['pair_id']: p for p in saved['pairs']}
    baseline = {}
    for pair in data['pairs']:
        result = reference.analyze_reference_pair(data, pair, config)
        original = saved_by_id[pair['pair_id']]
        if result[1]['category'] != original['category'] or result[1]['geometry'] != original['geometry']:
            raise ValueError('Replayed baseline category/geometry does not match original.')
        for now, old in zip(result[1]['methods'], original['methods']):
            if now['threshold_metrics'] != old['threshold_metrics'] or now['category'] != old['category']:
                raise ValueError('Replayed baseline threshold metrics do not match original.')
        baseline[pair['pair_id']] = result
    # One prespecified local-anchor algorithm, never choose a method by mask size.
    needed = {i for pair in data['pairs'] if pair['pair_id'] in B_TARGETS for i in pair['roi_ids']}
    for pair in data['pairs']:
        if pair['pair_id'] in A_TARGETS:
            needed.update(baseline[pair['pair_id']][1]['geometry']['third_roi_ids_in_corridor'])
    cache = {}
    for roi_id in sorted(needed):
        roi = data['rois'][roi_id]
        x, y, w, h = (roi[k] for k in ('x', 'y', 'width', 'height'))
        cache[roi_id] = local_anchor(data['board'][y:y+h, x:x+w].copy(), ANCHOR_CONFIG)
    branch_a = copy.deepcopy(baseline)  # identity until actual pad outlines are verified
    a_diagnostics, branch_b, b_changes = {}, {}, {}
    for pair in data['pairs']:
        pid = pair['pair_id']
        if pid in A_TARGETS:
            a_diagnostics[pid] = geometry_diagnostic(data, pair, cache)
        if pid in B_TARGETS:
            images, report, change = changed_anchors(data, pair, baseline[pid], cache, config)
            branch_b[pid] = (images, report)
            b_changes[pid] = change
        else:
            branch_b[pid] = copy.deepcopy(baseline[pid])
            b_changes[pid] = dict(applied=False, reason='UNCHANGED_REGRESSION_CONTROL')
    summary = dict(baseline=counts(baseline), branch_a=counts(branch_a), branch_b=counts(branch_b))
    increases = summary['branch_b']['false_alarm_candidate'] > summary['baseline']['false_alarm_candidate']
    for path, expected in hashes.items():
        if review.sha256(path) != expected:
            raise ValueError('An input changed during the trial; nothing written.')
    now = datetime.now().astimezone()
    board_name = Path(data['inputs']['source_image']).parent.parent.name
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    comparisons, method_rows, anchors, geometry_rows = [], [], [], []
    anchor_dir, a_dir, pair_dir = output/'anchor_hypotheses', output/'branch_a_geometry', output/'pairs'
    for folder in (anchor_dir, a_dir, pair_dir):
        folder.mkdir()
    for roi_id, (images, meta) in cache.items():
        folder = anchor_dir/f'ROI_{roi_id:02d}'
        folder.mkdir()
        paths = {}
        for name, pixels in images.items():
            path = folder/f'{name}.png'
            write_image(path, pixels)
            paths[name] = str(path)
        anchors.append(dict(roi_id=roi_id, **meta, output_images=paths))
    for pid, (diagnostic, overlay) in a_diagnostics.items():
        path = a_dir/f'{pid}_unverified_pad_hypotheses.png'
        write_image(path, overlay)
        diagnostic['evidence_image'] = str(path)
        geometry_rows.extend(diagnostic['overlaps'])
    changed = []
    regression_tiles = []
    for pair in data['pairs']:
        pid = pair['pair_id']
        folder = pair_dir/pid
        folder.mkdir()
        before, after = baseline[pid], branch_b[pid]
        path = folder/'before_after.png'
        write_image(path, comparison_image(pid, before, after, b_changes[pid]['reason']))
        for label, (images, result) in (('baseline', before), ('branch_b', after)):
            for name in ('endpoint_a_seed', 'endpoint_b_seed'):
                write_image(folder/f'{label}_{name}.png', images[name])
            for method in reference.bridge.METHODS:
                write_image(folder/f'{label}_{method}_mask.png', images[f'{method}_corridor_mask'])
        write_image(folder/'original_gap_mask.png', before[0]['gap'])
        if 'analysis_domain' in after[0]:
            write_image(folder/'branch_b_analysis_domain.png', after[0]['analysis_domain'])
        row = dict(pair_id=pid, roi_ids=pair['roi_ids'], baseline=before[1]['category'],
                   branch_a=branch_a[pid][1]['category'], branch_b=after[1]['category'],
                   changed_branch_b=before[1]['category'] != after[1]['category'],
                   branch_b_applied=b_changes[pid]['applied'], reason=b_changes[pid]['reason'],
                   before_measurable_thresholds=sum(m['measurable_threshold_count'] for m in before[1]['methods']),
                   after_measurable_thresholds=sum(m['measurable_threshold_count'] for m in after[1]['methods']),
                   before_after_image=str(path))
        comparisons.append(row)
        if row['changed_branch_b']:
            changed.append(row)
        for arm, results in (('baseline', baseline), ('branch_a', branch_a), ('branch_b', branch_b)):
            for m in results[pid][1]['methods']:
                method_rows.append(dict(m, arm=arm))
        pair_report = dict(pair_id=pid, comparison=row, branch_b_change=b_changes[pid],
                           baseline=before[1], branch_a=branch_a[pid][1], branch_b=after[1],
                           automatic_bridge_label=None)
        (folder/'comparison.json').write_text(json.dumps(pair_report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        seed_image = overlay_seeds(after[0]['original'], [after[0]['endpoint_a_seed'], after[0]['endpoint_b_seed']])
        regression_tiles.append((pid, f'{row["baseline"]} -> {row["branch_b"]}', seed_image))
    reference.write_csv(output/'comparison.csv', comparisons)
    reference.write_csv(output/'method_metrics.csv', method_rows)
    reference.write_csv(output/'geometry_branch.csv', geometry_rows)
    reference.write_csv(output/'anchor_diagnostics.csv', [{k: v for k, v in a.items() if k != 'output_images'} for a in anchors])
    sheets = output/'contact_sheets'
    sheets.mkdir()
    for start in range(0, len(regression_tiles), 12):
        write_image(sheets/f'regression_{start//12+1:02d}.png', review.contact_sheet(regression_tiles[start:start+12]))
    verdict = ('do_not_promote_false_alarm_regression' if increases else
               'candidate_for_further_validation_on_this_image_only' if summary['branch_b']['insufficient_data'] < summary['baseline']['insufficient_data']
               else 'no_verified_reduction_keep_original')
    report = dict(
        schema_version=1, operation='independent_solder_bridge_improvement_trials', created_at=now.isoformat(),
        inputs=data['inputs'], source_file_hashes=hashes, config=config, anchor_config=ANCHOR_CONFIG,
        code_function_map=function_map(), baseline_replay_exact=True,
        pair_count=29, covered_roi_ids=list(range(1,30)), excluded_roi_ids=[30,31,32],
        roi_in_scope_count=31, uncovered_roi_ids_in_scope=[33,34],
        summary=summary, changed_pairs=changed, pair_comparisons=comparisons,
        branch_a=dict(targets=sorted(A_TARGETS), geometry_guard_removed=False,
                      actual_pad_outlines_available=False, rule_applied='unchanged_baseline_guard',
                      unresolved_pairs=sorted(A_TARGETS), diagnostics={k:v[0] for k,v in a_diagnostics.items()}),
        branch_b=dict(targets=sorted(B_TARGETS), local_anchor_hypotheses=anchors,
                      decisions=b_changes, gap_pixels_unchanged=True, segmentation_thresholds_unchanged=True,
                      category_aggregation_unchanged=True,
                      domain_change='Only endpoint ROI boxes added around the original corridor; original gap mask and every gap pixel remain identical.',
                      no_artificial_seed_foreground_added=True),
        method_metrics_row_count=len(method_rows), false_alarm_increased=increases,
        experimental_recommendation=verdict, original_method_remains_active=True,
        automatic_bridge_classification=False, ng_bridge_samples_available=False,
        general_accuracy_claim=False, no_closing_or_dilation_used=True,
        limitations=[
            'Photometric anchor hypotheses are stable bright components within manually selected joint ROIs, not human-verified full pad outlines.',
            'Fixed gates use position, shape, local contrast and cross-threshold stability, not the largest number of bright pixels.',
            'Six diagnosed endpoint cases receive the prespecified treatment; 23 unchanged controls reuse the exactly replayed baseline.',
            'Branch A is diagnostic only because pad outlines and pair adjacency are unverified; all four third-ROI guards remain.',
            'A rejected local anchor falls back to the unchanged original method rather than forcing a measurable result.',
            'Branches are independent; there is no silent combined geometry relaxation.',
            'Reducing insufficient_data on one selected known-negative image does not establish bridge sensitivity or general accuracy.',
            'insufficient_data is not OK. No_connection_observed is limited to these measured masks, thresholds and geometry.',
            'No deployment, old data edit, camera configuration change or PyQt integration performed.',
        ])
    (output/'experiment_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    md = ['# Independent solder-bridge improvement experiment', '',
          'Single user-confirmed bridge-free PCB. No NG bridge sample or general accuracy claim.', '',
          '| Arm | false_alarm_candidate | no_connection_observed | insufficient_data |', '|---|---:|---:|---:|']
    for arm, values in summary.items():
        md.append(f'| {arm} | {values["false_alarm_candidate"]} | {values["no_connection_observed"]} | {values["insufficient_data"]} |')
    md += ['', '## What was actually tested', '',
           '- Baseline replay: all 29 retained pairs and original per-threshold metrics reproduced exactly.',
           '- Branch A: inspected actual images, edge maps and unverified bright-component outlines for third ROIs. No guard was removed.',
           '- Branch B: fixed local CLAHE + Otsu +/-5 anchor hypotheses ranked by geometric centrality after area/shape gates. Stable intersection, local contrast and pixel-support gates checked.',
           '- Only six prespecified endpoint cases treated. Invalid anchors fall back to original behavior. Gap grayscale pixels, thresholds and aggregation rules are unchanged.',
           '- Connectivity domain expands inside the two existing endpoint ROI rectangles only; no anchor pixels are inserted and no gap is filled.', '',
           '## Changed pairs', '']
    for row in changed:
        md.append(f'- {row["pair_id"]}: {row["baseline"]} -> {row["branch_b"]}; measurable thresholds {row["before_measurable_thresholds"]}/9 -> {row["after_measurable_thresholds"]}/9. [Evidence](pairs/{row["pair_id"]}/before_after.png)')
    if not changed:
        md.append('- No category changes.')
    md += ['', '## Geometry remains unresolved', '',
           ', '.join(sorted(A_TARGETS))+'. A rectangular overlap or an absent bright mask is insufficient to confirm a true pad boundary or electrical adjacency.', '',
           '## Interpretation', '',
           f'Recommendation: {verdict}. This is an experimental observation only; the original method remains unchanged. '
           'Insufficient data is not an OK label. Confirmed bridge-positive samples and independent images are needed before any adoption.', '',
           'Detailed metrics: comparison.csv, method_metrics.csv, geometry_branch.csv, anchor_diagnostics.csv and experiment_report.json.']
    (output/'experiment_report.md').write_text('\n'.join(md)+'\n', encoding='utf-8')
    print(f'Results: {output}\nAll 29 pairs retained; no ROI 30/31/32 processed.')
    for arm, value in summary.items():
        print(arm, value)
    print('Changed pairs:', [r['pair_id'] for r in changed])
    print('Recommendation:', verdict)
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--retained-pairs', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--diagnosis-dir', type=Path, required=True)
    parser.add_argument('--confirmed-no-bridge', action='store_true')
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'solder_bridge_improvement_experiment')
    args = parser.parse_args()
    try:
        run_experiment(args.retained_pairs, args.baseline_dir, args.diagnosis_dir, args.output_root, args.confirmed_no_bridge)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
