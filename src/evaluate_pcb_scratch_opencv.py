"""Audit 77 frames, run a standalone OpenCV experiment and export honest metrics.

python src/evaluate_pcb_scratch_opencv.py
No GUI integration, dataset writes, AI model, training or annotation changes.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image

from pcb_scratch_opencv import ScratchConfig, ScratchDetector, RegistrationError
from build_bridge_v2_candidates import mounting_holes


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/'datasets/pcb_scratch_v1/camera_scratch_77_20261110_175948_994994_57e8675c'


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def save_image(path, image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('Image encoding failed')
    with path.open('xb') as stream:
        stream.write(data.tobytes())


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def audit(data):
    rows = read_csv(data/'labels.csv')
    document = json.loads((data/'annotations/annotations.json').read_text(encoding='utf-8'))
    entries = {r['image_id']: r for r in document['images']}
    if (len(rows) != 77 or Counter(r['label'] for r in rows) != {'SCRATCH': 11, 'NO_SCRATCH': 66}
            or len(entries) != len(document['images']) or set(entries) != {r['image_id'] for r in rows}
            or document['dataset_csv_sha256'] != sha(data/'labels.csv') or not document['completed']):
        raise ValueError('Dataset/annotation identity, counts or completion differs; stop without repair')
    if document['coordinate_system']['units'] != 'original_image_pixels':
        raise ValueError('Annotation coordinate system differs')
    protected = {p: sha(p) for p in data.rglob('*') if p.is_file()}
    for row in rows:
        source, prepared = Path(row['source_path']), data/row['dataset_path']
        expected = row['source_sha256']
        if sha(source) != expected or sha(prepared) != expected:
            raise ValueError(f'Image hash mismatch: {source}')
        protected[source] = expected
        with Image.open(source) as image:
            image.load()
            if image.format != 'BMP' or image.size != (5472, 3648):
                raise ValueError('Not an original full-resolution BMP')
            if hashlib.sha256(image.convert('L').tobytes()).hexdigest() != row['decoded_pixel_sha256']:
                raise ValueError('Original camera pixel hash differs')
        entry = entries[row['image_id']]
        if (entry['label'] != row['label'] or entry['source_sha256'] != expected or
                Path(entry['original_image_path']).resolve() != source.resolve() or
                (entry['width'], entry['height']) != (5472, 3648)):
            raise ValueError('Annotation metadata differs from source')
        if row['label'] == 'SCRATCH':
            if not entry['polylines'] or entry['annotation_status'] != 'complete':
                raise ValueError('Missing/incomplete SCRATCH annotation')
        elif entry['polylines']:
            raise ValueError('Unexpected NO_SCRATCH geometry')
        for line in entry['polylines']:
            if len(line['points']) < 2:
                raise ValueError('Incomplete polyline')
            for x, y in line['points']:
                if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= 5471 and 0 <= y <= 3647):
                    raise ValueError('Annotation point outside original pixels')
    if len({r['source_sha256'] for r in rows}) != 77:
        raise ValueError('Duplicate source images; stop for review')
    for name in ('test_2.py', 'mvs_capture.py', 'pcb_mobilenet_inspection.py',
                 'mobilenet_bridge_inference.py', 'build_bridge_v2_candidates.py'):
        path = ROOT/'src'/name
        protected[path] = sha(path)
    for directory in (ROOT/'results').glob('mobilenet_v3_small_*'):
        path = directory/'best_model.pt'
        if path.is_file():
            protected[path] = sha(path)
    return rows, entries, protected


def sample_line(points, step=2.):
    samples = []
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        count = max(2, math.ceil(np.linalg.norm(b-a)/step)+1)
        samples.extend(np.linspace(a, b, count))
    return np.asarray(samples, np.float32)


def evaluate_localization(result, entry, original_shape, tolerance):
    lines = entry['polylines']
    if not lines:
        return dict(gt_polylines=0, detected_gt_polylines=0, gt_line_coverages=[],
            matched_predictions=0, unsupported_predictions=len(result['detections']))
    predicted = cv2.warpPerspective(result['accepted_mask'], np.linalg.inv(result['homography']),
                                    (original_shape[1], original_shape[0]), flags=cv2.INTER_NEAREST)
    dt_prediction = cv2.distanceTransform((predicted == 0).astype(np.uint8), cv2.DIST_L2, 3)
    coverages = []
    gt_mask = np.zeros(original_shape, np.uint8)
    for line in lines:
        points = np.rint(sample_line(line['points'])).astype(int)
        coverages.append(float(np.mean(dt_prediction[points[:, 1], points[:, 0]] <= tolerance)))
        cv2.polylines(gt_mask, [np.rint(line['points']).astype(np.int32)], False, 1, 1)
    del dt_prediction
    dt_gt = cv2.distanceTransform((gt_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
    matched = 0
    for prediction in result['detections']:
        points = np.rint(sample_line(prediction['polyline_original'])).astype(int)
        points[:, 0] = np.clip(points[:, 0], 0, original_shape[1]-1)
        points[:, 1] = np.clip(points[:, 1], 0, original_shape[0]-1)
        fraction = float(np.mean(dt_gt[points[:, 1], points[:, 0]] <= tolerance))
        prediction['fraction_near_manual_annotation'] = fraction
        matched += fraction >= .5
    return dict(gt_polylines=len(lines), detected_gt_polylines=sum(v >= .5 for v in coverages),
        gt_line_coverages=coverages, matched_predictions=int(matched),
        unsupported_predictions=len(result['detections'])-int(matched))


def visualize(result, entry, path):
    gray = result['aligned']
    gt = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for line in entry['polylines']:
        points = cv2.perspectiveTransform(np.float32(line['points'])[None], result['homography'])[0]
        cv2.polylines(gt, [np.rint(points).astype(np.int32)], False, (0, 220, 0), 3, cv2.LINE_AA)
    prediction = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    prediction[result['accepted_mask'] > 0] = (0, 0, 255)
    rejected = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rejected[result['rejected_mask'] > 0] = (0, 150, 255)
    panels = []
    for title, image in [('MANUAL GT (green)', gt), ('DETECTED (red)', prediction), ('REJECTED / NO LINE SUPPORT (orange)', rejected)]:
        tile = np.full((820, 768, 3), 235, np.uint8)
        tile[52:] = cv2.resize(image, (768, 768), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .47, (0, 0, 0), 1)
        cv2.putText(tile, entry['image_id']+' '+entry['label'], (8, 45), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
        panels.append(tile)
    save_image(path, np.hstack(panels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--localization-tolerance', type=float, default=12., help='Original-camera pixels; evaluation only, never a detector threshold.')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    rows, entries, protected = audit(args.dataset.resolve())
    config = ScratchConfig()
    output = ROOT/'results'/f'scratch_opencv_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(exist_ok=False)
    for directory in ('comparisons', 'predictions', 'rejections', 'code_snapshot'):
        (output/directory).mkdir()
    for name in ('pcb_scratch_opencv.py', 'evaluate_pcb_scratch_opencv.py'):
        with (ROOT/'src'/name).open('rb') as inp, (output/'code_snapshot'/name).open('xb') as out:
            shutil.copyfileobj(inp, out)
    save_json(output/'data_audit.json', dict(passed=True, total_images=77,
        labels={'SCRATCH': 11, 'NO_SCRATCH': 66}, scratch_annotations=11,
        manual_polyline_count=sum(len(e['polylines']) for e in entries.values())))
    clean = [r for r in rows if r['label'] == 'NO_SCRATCH']
    # Fixed even sampling covers capture/lighting conditions, without looking at
    # SCRATCH annotations or choosing images by detector performance.
    calibration = [clean[i] for i in np.linspace(0, len(clean)-1, 16, dtype=int)]
    calibration_ids = {r['image_id'] for r in calibration}
    # Several clean appearances are needed: specular illumination/stickers and
    # solder changes make one clean photograph an unreliable universal anchor.
    # Bank construction and selection use only negative calibration photographs.
    banks, bank_reports = [], []
    for reference_index in np.linspace(0, len(calibration)-1, 4, dtype=int):
        reference_row = calibration[reference_index]
        try:
            reference = cv2.imread(reference_row['source_path'], cv2.IMREAD_GRAYSCALE)
            holes, _ = mounting_holes(reference)
            detector = ScratchDetector(reference, holes, config)
        except ValueError as exc:
            bank_reports.append(dict(reference_id=reference_row['image_id'], accepted=False, error=str(exc)))
            continue
        normal_images, accepted_ids, failures = [], [], []
        for row in calibration:
            try:
                aligned, _, _ = detector.align(cv2.imread(row['source_path'], cv2.IMREAD_GRAYSCALE))
                normal_images.append(aligned)
                accepted_ids.append(row['image_id'])
            except RegistrationError as exc:
                failures.append(dict(image_id=row['image_id'], error=str(exc)))
        accepted = len(normal_images) >= 4
        bank_reports.append(dict(reference_id=reference_row['image_id'], accepted=accepted,
            clean_images_used=accepted_ids, calibration_failures=failures))
        if accepted:
            detector.calibrate(normal_images)
            banks.append((reference_row['image_id'], detector))
            save_image(output/f'clean_median_template_{reference_row["image_id"]}.png', detector.normal_template)
            save_image(output/f'excluded_stable_structure_{reference_row["image_id"]}.png', detector.structure_mask.astype(np.uint8)*255)
    if not banks:
        raise ValueError('No clean reference bank has enough reliable calibration views; stop')
    save_json(output/'config.json', dict(detector=config.dictionary(), calibration_ids=sorted(calibration_ids),
        reference_banks=bank_reports, localization_tolerance_original_px=args.localization_tolerance,
        reference_selection='Highest validated registration inlier count then fraction; never use detector result or GT to choose bank', normal_fit_only=True,
        labels_used_for_detection=False, annotations_used_only_for_evaluation=True))
    print('OUTPUT', output, flush=True)
    print('CLEAN_REFERENCE_BANKS', len(banks), '; CALIBRATION_IMAGES 16; HELDOUT_NO_SCRATCH', 66-len(calibration_ids), flush=True)
    records = []
    for number, row in enumerate(rows, 1):
        entry = entries[row['image_id']]
        image = cv2.imread(row['source_path'], cv2.IMREAD_GRAYSCALE)
        record = dict(image_id=row['image_id'], filename=Path(row['source_path']).name,
            label=row['label'], source_path=row['source_path'], physical_board_group=row['physical_board_group'],
            calibration_image=row['image_id'] in calibration_ids, status='UNINSPECTABLE',
            predictions=0, rejected_components=0, raw_spot_components=0,
            gt_polylines=len(entry['polylines']), detected_gt_polylines=0,
            matched_predictions=0, unsupported_predictions=0, gt_line_coverages=[], reference_id='', error='')
        try:
            options, failures = [], []
            for reference_id, detector in banks:
                try:
                    alignment = detector.align(image)
                    quality = alignment[2]
                    options.append((quality['inliers'], quality['inlier_fraction'], reference_id, detector, alignment))
                except RegistrationError as exc:
                    failures.append(str(exc))
            if not options:
                raise RegistrationError('; '.join(failures))
            _, _, reference_id, detector, alignment = max(options, key=lambda v: (v[0], v[1]))
            result = detector.detect(image, alignment=alignment)
            localization = evaluate_localization(result, entry, image.shape, args.localization_tolerance)
            record.update(status='INSPECTED', predictions=len(result['detections']),
                rejected_components=sum(not r['accepted'] for r in result['candidates']),
                raw_spot_components=cv2.connectedComponents(result['raw_mask'], 8)[0]-1,
                registration=result['registration'], reference_id=reference_id, **localization)
            visualize(result, entry, output/'comparisons'/f'{row["image_id"]}.png')
            save_json(output/'predictions'/f'{row["image_id"]}.json', dict(
                source_path=row['source_path'], coordinate_system='original_camera_pixels',
                detections=result['detections'], classification='suspected_scratch' if result['detections'] else 'no_scratch_candidate',
                no_automatic_ground_truth_labels=True))
            save_json(output/'rejections'/f'{row["image_id"]}.json', result['candidates'])
        except RegistrationError as exc:
            record['error'] = str(exc)
            tile = cv2.resize(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (1200, 800))
            cv2.putText(tile, row['image_id']+' UNINSPECTABLE / NO VERDICT', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            save_image(output/'comparisons'/f'{row["image_id"]}.png', tile)
        records.append(record)
        print(f'{number:02}/77 {row["image_id"]} {row["label"]} {record["status"]} '
            f'candidates={record["predictions"]} gt={record["detected_gt_polylines"]}/{record["gt_polylines"]}', flush=True)
        save_json(output/'predictions'/f'{row["image_id"]}_evaluation.json', record)
    csv_records = [{**r, 'gt_line_coverages': json.dumps(r['gt_line_coverages']),
                    'registration': json.dumps(r.get('registration', {}))} for r in records]
    with (output/'per_image.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_records[0]))
        writer.writeheader()
        writer.writerows(csv_records)
    negative = [r for r in records if r['label'] == 'NO_SCRATCH']
    positive = [r for r in records if r['label'] == 'SCRATCH']
    def negative_summary(subset):
        return dict(images=len(subset), inspected=sum(r['status'] == 'INSPECTED' for r in subset),
            uninspectable=sum(r['status'] != 'INSPECTED' for r in subset),
            false_alarm_images=sum(r['predictions'] > 0 for r in subset),
            false_candidates=sum(r['predictions'] for r in subset))
    passed = all(sha(p) == value for p, value in protected.items())
    if not passed:
        raise RuntimeError('A protected input changed; do not use experiment results')
    summary = dict(total_images=77, scratch_images=11, no_scratch_images=66,
        positive=dict(inspected=sum(r['status'] == 'INSPECTED' for r in positive),
            uninspectable=sum(r['status'] != 'INSPECTED' for r in positive),
            image_hits=sum(r['predictions'] > 0 for r in positive),
            annotated_polylines=sum(r['gt_polylines'] for r in positive),
            covered_polylines=sum(r['detected_gt_polylines'] for r in positive),
            matched_predictions=sum(r['matched_predictions'] for r in positive),
            unsupported_predictions=sum(r['unsupported_predictions'] for r in positive)),
        negative_all=negative_summary(negative),
        negative_calibration=negative_summary([r for r in negative if r['calibration_image']]),
        negative_heldout=negative_summary([r for r in negative if not r['calibration_image']]),
        inputs_unchanged=passed, no_ai_or_training=True, camera_pipeline_changed=False,
        physical_board_independence_verified=False, localization_tolerance_original_px=args.localization_tolerance,
        coverage_rule='GT line detected if >=50% of points sampled every 2 original px are within tolerance of prediction mask',
        precision_rule='Prediction supported if >=50% of its centerline points are within tolerance of manual GT',
        notes=['Calibration negatives are resubstitution, reported separately from 50 held-out negatives.',
            'Uninspectable frames receive no OK/NO_SCRATCH verdict and remain explicit failures.',
            'Polyline ground truth has no width, so region IoU is not reported.',
            'Held-out source photos are distinct, but physical board identities of old negatives are unknown.',
        'Final geometry is fixed; photometric thresholds adapt to measured sensor noise, not SCRATCH recall. '
        'This is development-set evaluation, not a blinded independent test.'])
    save_json(output/'summary.json', summary)
    save_json(output/'protected_inputs.json', {str(p): value for p, value in protected.items()})
    lines = ['# OpenCV scratch detection — initial experiment', '',
        'Data audit passed: 77 originals; 11 SCRATCH with 96 manual polylines; 66 NO_SCRATCH. No input modifications.', '',
        'Clean calibration: 16 evenly sampled negative photos. Independent feature registration, local illumination flattening, '
        'bright/dark thin ridges, clean-structure suppression, directional continuity, then geometric component rejection. '
        'Registration failure produces UNINSPECTABLE, never a clean verdict.', '',
        'Summary:', '', '```json', json.dumps(summary, ensure_ascii=False, indent=2), '```', '',
        'Inspect per_image.csv, comparisons/, predictions/ and rejections/. Orange pixels are rejected photometric anomalies '
        'including components without enough line support; rejection does not prove that an object is physically dust.', '',
        'Run: python src/evaluate_pcb_scratch_opencv.py', '']
    with (output/'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print('FINAL', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
