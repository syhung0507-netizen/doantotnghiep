"""Paired 77-image comparison against the frozen existing OpenCV experiment.

Baseline accepted predictions are replayed only after checksum validation.
All 77 SIFT gates are executed unchanged; fallback runs only on rejected frames.
"""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import csv
import shutil
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig, ScratchDetector, RegistrationError
from pcb_scratch_fallback_opencv import detect_fallback, FallbackConfig
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_opencv import (ROOT, DATASET, sha, audit, read_csv,
                                        save_json, save_image, evaluate_localization)

BASELINE = ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'


def draw_fallback(image, entry, result, destination):
    x0, y0, x1, y1 = result['region']['crop_xyxy']
    crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    gt, prediction, rejected = crop.copy(), crop.copy(), crop.copy()
    offset = np.array([x0, y0])
    for line in entry['polylines']:
        cv2.polylines(gt, [np.rint(np.float32(line['points'])-offset).astype(np.int32)], False, (0, 220, 0), 5)
    for item in result['candidates']:
        points = np.rint(item['points']).astype(np.int32)
        cv2.polylines(prediction if item['accepted'] else rejected, [points], False,
                      (0, 0, 255) if item['accepted'] else (0, 150, 255), 5 if item['accepted'] else 2)
    panels = []
    for title, panel in [('MANUAL GT', gt), ('FALLBACK: REVIEW ONLY / NO VERDICT', prediction), ('REJECTED (not confirmed dust)', rejected)]:
        tile = np.full((820, 768, 3), 235, np.uint8)
        scale = min(768/panel.shape[1], 768/panel.shape[0])
        resized = cv2.resize(panel, (round(panel.shape[1]*scale), round(panel.shape[0]*scale)))
        tile[52:52+resized.shape[0], :resized.shape[1]] = resized
        cv2.putText(tile, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
        cv2.putText(tile, entry['image_id']+' '+entry['label'], (8, 45), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
        panels.append(tile)
    save_image(destination, np.hstack(panels))


def totals(records):
    pos = [r for r in records if r['label'] == 'SCRATCH']
    neg = [r for r in records if r['label'] == 'NO_SCRATCH']
    return dict(total_images=len(records), annotated_polylines=sum(int(r['gt_polylines']) for r in pos),
        covered_polylines=sum(int(r['detected_gt_polylines']) for r in pos),
        positive_images_with_candidates=sum(int(r['predictions']) > 0 for r in pos),
        matched_positive_fragments=sum(int(r['matched_predictions']) for r in pos),
        unsupported_positive_fragments=sum(int(r['unsupported_predictions']) for r in pos),
        no_scratch_images_with_candidates=sum(int(r['predictions']) > 0 for r in neg),
        no_scratch_false_candidates=sum(int(r['predictions']) for r in neg),
        status_counts=dict(Counter(r['status'] for r in records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    baseline = args.baseline.resolve()
    for name in ('pcb_scratch_opencv.py', 'evaluate_pcb_scratch_opencv.py'):
        if sha(ROOT/'src'/name) != sha(baseline/'code_snapshot'/name):
            raise ValueError('Existing algorithm differs from frozen baseline; stop')
    protected = {Path(p): h for p, h in json.loads((baseline/'protected_inputs.json').read_text()).items()}
    protected.update({p: sha(p) for p in baseline.rglob('*') if p.is_file()})
    for p, value in protected.items():
        if sha(p) != value:
            raise ValueError('Baseline input checksum changed: '+str(p))
    rows, entries, audited = audit(args.dataset.resolve())
    protected.update(audited)
    old = {r['image_id']: r for r in read_csv(baseline/'per_image.csv')}
    if set(old) != {r['image_id'] for r in rows}:
        raise ValueError('Baseline dataset identity differs')
    config_doc = json.loads((baseline/'config.json').read_text())
    if config_doc['detector'] != ScratchConfig().dictionary():
        raise ValueError('Baseline SIFT or detector configuration differs')
    output = ROOT/'results'/f'scratch_fallback_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(exist_ok=False)
    for folder in ('comparisons', 'predictions', 'rejections', 'code_snapshot'):
        (output/folder).mkdir()
    for name in ('pcb_scratch_fallback_opencv.py', 'evaluate_pcb_scratch_fallback.py', 'pcb_scratch_opencv.py', 'evaluate_pcb_scratch_opencv.py'):
        shutil.copy2(ROOT/'src'/name, output/'code_snapshot'/name)
    banks = []
    for bank in config_doc['reference_banks']:
        if not bank['accepted']:
            continue
        reference = cv2.imread(old[bank['reference_id']]['source_path'], 0)
        holes, _ = mounting_holes(reference)
        banks.append((bank['reference_id'], ScratchDetector(reference, holes)))
    save_json(output/'config.json', dict(baseline=str(baseline),
        baseline_predictions_reused_when_sift_succeeds=True, all_77_sift_gates_reexecuted=True,
        sift=ScratchConfig().dictionary(), fallback=FallbackConfig().__dict__,
        localization_tolerance_original_px=12., gt_line_coverage_required=.5,
        fallback_never_produces_clean_verdict=True, annotations_used_for_evaluation_only=True))
    print('OUTPUT', output, flush=True)
    records = []
    for number, row in enumerate(rows, 1):
        ident = row['image_id']
        image = cv2.imread(row['source_path'], 0)
        prior = old[ident]
        options, failures = [], []
        for reference_id, detector in banks:
            try:
                _, _, quality = detector.align(image)
                options.append(dict(reference_id=reference_id, **quality))
            except RegistrationError as exc:
                failures.append(dict(reference_id=reference_id, error=str(exc)))
        if bool(options) != (prior['status'] == 'INSPECTED'):
            save_json(output/'gate_discrepancy.json', dict(image_id=ident, prior=prior, current_options=options, failures=failures))
            raise RuntimeError('Current SIFT gate differs from baseline; comparison stopped')
        record = {key: prior[key] for key in ('image_id', 'filename', 'label', 'source_path', 'gt_polylines',
            'detected_gt_polylines', 'predictions', 'matched_predictions', 'unsupported_predictions')}
        record.update(status='INSPECTED' if options else 'UNINSPECTABLE', baseline_status=prior['status'],
            baseline_predictions=int(prior['predictions']), baseline_covered_polylines=int(prior['detected_gt_polylines']),
            gt_line_coverages=json.loads(prior['gt_line_coverages']), error='',
            conclusion='baseline_candidates_only' if options else 'INCONCLUSIVE')
        save_json(output/'predictions'/f'{ident}_sift_gate.json', dict(accepted_options=options, failures=failures))
        if options:
            shutil.copy2(baseline/'comparisons'/f'{ident}.png', output/'comparisons'/f'{ident}.png')
            shutil.copy2(baseline/'predictions'/f'{ident}.json', output/'predictions'/f'{ident}.json')
        else:
            try:
                result = detect_fallback(image)
                localization = evaluate_localization(result, entries[ident], image.shape, 12.)
                record.update(**localization, status='FALLBACK_REVIEW_ONLY', predictions=len(result['detections']))
                draw_fallback(image, entries[ident], result, output/'comparisons'/f'{ident}.png')
                save_json(output/'predictions'/f'{ident}.json', dict(source_path=row['source_path'],
                    coordinate_system='original_camera_pixels', conclusion='INCONCLUSIVE',
                    candidates=result['detections'], region=result['region'],
                    noise_sigma_original=result['noise_sigma_original'], ignored_short_segments=result['ignored_short_segments']))
                save_json(output/'rejections'/f'{ident}.json', result['candidates'])
            except RegistrationError as exc:
                record['error'] = str(exc)
                shutil.copy2(baseline/'comparisons'/f'{ident}.png', output/'comparisons'/f'{ident}.png')
        records.append(record)
        save_json(output/'predictions'/f'{ident}_evaluation.json', record)
        print(f'{number}/77 {ident} {record["status"]} candidates={record["predictions"]} covered={record["detected_gt_polylines"]}/{record["gt_polylines"]}', flush=True)
    with (output/'per_image_comparison.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows([{**r, 'gt_line_coverages': json.dumps(r['gt_line_coverages'])} for r in records])
    changed = [str(p) for p, value in protected.items() if sha(p) != value]
    save_json(output/'integrity_check.json', dict(files_checked=len(protected), changed=changed,
        all_77_original_frames_audited=True, all_77_sift_gates_unchanged=True))
    if changed:
        raise RuntimeError('Protected input changed; do not use results')
    summary = dict(baseline=totals(list(old.values())), with_fallback=totals(records),
        fallback_images=[r for r in records if r['status']=='FALLBACK_REVIEW_ONLY'],
        still_uninspectable=[r['image_id'] for r in records if r['status']=='UNINSPECTABLE'],
        protected_inputs_unchanged=True, no_ai_or_training=True, no_gui_changes=True,
        evaluation_scope='Paired development-set comparison; not independent physical-PCB test',
        clean_verdict_on_fallback=False)
    save_json(output/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    main()
