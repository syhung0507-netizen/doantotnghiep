"""Capture integration adapter: reuse the existing label-free detector unchanged.

No camera or Qt imports. Called by the capture worker in test_2.py. Every call
preserves the original capture and writes an exclusive timestamped result run.
Only final pair status drives annotation: red candidate, yellow insufficient.
"""
import copy
import json
import shutil
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import blind_solder_bridge_test as detector
from pcb_outline import read_image, write_image


ROOT = Path(__file__).resolve().parents[1]
SCOPE_PATH = ROOT/'results/bridge_inspection_scope/PCB_20261024_103452_281760/20261027_154222_939697/retained_pairs.json'
ALIGNMENT_REFERENCE = ROOT/'results/pcb_outline/PCB_20261024_103452_281760/20261027_000457_321453/07_board_aligned.png'
OUTPUT_ROOT = ROOT/'results'/'capture_bridge_inspection'
COLORS = {'bridge_candidate': (0, 0, 255), 'insufficient_data': (0, 255, 255)}


def preview(image, size):
    width, height = size
    scale = min(1., max(1, width)/image.shape[1], max(1, height)/image.shape[0])
    return cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))),
                      interpolation=cv2.INTER_AREA).copy()


def annotate_pairs(aligned, records):
    """Render aggregate states, never individual warnings/threshold observations."""
    if any(row.get('status') not in detector.STATES for row in records):
        raise ValueError('Unsupported pair status; refusing an implicit status mapping.')
    marked = aligned.copy()
    height, width = marked.shape[:2]
    thickness = max(2, round(max(width, height)/420))
    font_scale = max(.5, max(width, height)/1500)
    # Candidates are drawn last so yellow regions cannot hide candidate marks.
    for status in ('insufficient_data', 'bridge_candidate'):
        for row in records:
            if row['status'] != status:
                continue
            box = row.get('geometry', {}).get('context_bbox_aligned_image')
            if box is None:
                raise ValueError(f'{row["pair_id"]}: no aligned-image annotation coordinates.')
            x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                raise ValueError('Annotation outside aligned-image bounds.')
            color = COLORS[status]
            cv2.rectangle(marked, (x, y), (x+w-1, y+h-1), color, thickness)
            label = row['pair_id']
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness//2))
            tx = max(0, min(x, width-tw-4))
            ty = min(height-baseline-2, max(th+3, y-7))
            cv2.rectangle(marked, (tx, ty-th-3), (min(width-1, tx+tw+3), ty+baseline+2), (20, 20, 20), -1)
            cv2.putText(marked, label, (tx+1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, color, max(1, thickness//2), cv2.LINE_AA)
    return marked


def validate_records(records, scope, alignment_valid):
    expected = {p['pair_id']: p['roi_ids'] for p in scope['pairs']}
    if len(records) != 29 or {r['pair_id'] for r in records} != set(expected):
        raise ValueError('Pipeline must return each of the 29 retained pairs exactly once.')
    for row in records:
        if row['roi_ids'] != expected[row['pair_id']] or row['status'] not in detector.STATES:
            raise ValueError('Pipeline ROI IDs/status do not match the retained scope.')
        if alignment_valid:
            methods = row.get('methods', [])
            if {m['method'] for m in methods} != set(detector.METHODS) or len(methods) != 3:
                raise ValueError('Missing aggregate method results.')
            if row['status'] != detector.pair_state(methods):
                raise ValueError('Pair status differs from the pipeline aggregate; no annotation rendered.')
            box = row.get('geometry', {}).get('context_bbox_aligned_image', {})
            if any(type(box.get(k)) is not int for k in ('x', 'y', 'width', 'height')):
                raise ValueError('Pipeline did not return valid aligned-image coordinates.')
            if min(box['x'], box['y']) < 0 or min(box['width'], box['height']) <= 0 or box['x']+box['width'] > scope['width'] or box['y']+box['height'] > scope['height']:
                raise ValueError('Pipeline coordinates extend beyond the aligned image.')
        elif row['status'] != 'insufficient_data':
            raise ValueError('Unconfirmed alignment cannot produce a candidate or no-connection observation.')


def validate_coordinate_reference(scope, reference_path):
    """Bind the frozen ROI pixel coordinates to their actual reference image."""
    source = json.loads(SCOPE_PATH.read_text(encoding='utf-8-sig'))
    roi_path = Path(source['roi_json']).resolve()
    rois = json.loads(roi_path.read_text(encoding='utf-8-sig'))
    if (rois.get('coordinate_space') != 'full_resolution_aligned_image' or
            (rois.get('image_width'), rois.get('image_height')) != (scope['width'], scope['height']) or
            rois.get('source_sha256') != detector.digest(reference_path)):
        raise ValueError('Ảnh tham chiếu không cùng hệ tọa độ/nguồn ảnh với individual_rois.json.')
    return dict(compatible=True, width=scope['width'], height=scope['height'],
                coordinate_space=rois['coordinate_space'], origin=rois['origin'],
                x_axis=rois['x_axis'], y_axis=rois['y_axis'], units=rois['units'],
                individual_rois=str(roi_path), individual_rois_sha256=detector.digest(roi_path),
                reference_sha256=rois['source_sha256'], covered_roi_ids=scope['covered_roi_ids'],
                excluded_roi_ids=scope['excluded_roi_ids'])


def roi_overlay(image, scope):
    """Diagnostic only: show exactly the retained scope in canonical pixels."""
    marked = image.copy()
    for roi in scope['rois']:
        if roi['id'] not in scope['covered_roi_ids']:
            continue
        x, y, w, h = (roi[k] for k in ('x', 'y', 'width', 'height'))
        cv2.rectangle(marked, (x, y), (x+w-1, y+h-1), (0, 255, 0), 2)
        cv2.putText(marked, str(roi['id']), (x, max(20, y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
    return marked


def inspect_capture(image_path, output_root=OUTPUT_ROOT, progress=None, raw_preview=None,
                    preview_size=(900, 900)):
    """Run in a worker. All decoding, alignment, analysis and disk I/O stay here."""
    progress = progress or (lambda text: None)
    image_path = Path(image_path).resolve()
    stamp = datetime.now().astimezone()
    output = Path(output_root).resolve()/(stamp.strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    suffix = image_path.suffix.lower() if image_path.suffix.lower() in ('.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff') else '.bin'
    original_path = output/('original'+suffix)
    shutil.copyfile(image_path, original_path)
    image = None
    aligned = None
    records = []
    scope = None
    alignment = {}
    error = None
    protocol = {}
    source_provenance = {}
    diagnostic_images = {}
    coordinate_compatibility = {}
    try:
        progress('Đang đọc ảnh đã chụp…')
        image = read_image(original_path)
        if raw_preview:
            raw_preview(preview(image, preview_size))
        progress('Đang kiểm tra cấu hình 29 cặp…')
        scope = detector.technical_scope(SCOPE_PATH)
        reference = read_image(ALIGNMENT_REFERENCE)
        if reference.shape[:2] != (scope['height'], scope['width']):
            raise ValueError('Ảnh tham chiếu không khớp kích thước tọa độ ROI.')
        coordinate_compatibility = validate_coordinate_reference(scope, ALIGNMENT_REFERENCE)
        protocol = dict(canonical_size=[scope['width'], scope['height']],
                        optical_config=copy.deepcopy(detector.optical.CONFIG),
                        minimum_spanning_gap_projection_fraction=.90)
        if protocol['optical_config']['opening_iterations'] != 0:
            raise ValueError('Cấu hình morphology đã khác pipeline cố định; dừng kiểm tra.')
        source_provenance = dict(retained_pairs=str(SCOPE_PATH), retained_pairs_sha256=detector.digest(SCOPE_PATH),
                                 alignment_reference=str(ALIGNMENT_REFERENCE), alignment_reference_sha256=detector.digest(ALIGNMENT_REFERENCE))
        source_provenance['alignment_source_sha256'] = detector.digest(Path(__file__).with_name('pcb_outline.py'))
        progress('Đang căn chỉnh PCB và kiểm tra 29 cặp…')
        aligned, diagnostics, alignment, results = detector.predict(image, reference, scope, protocol)
        diagnostics['09_reference_roi_overlay'] = roi_overlay(reference, scope)
        if alignment.get('accepted_for_pair_analysis') and aligned is not None:
            diagnostics['10_aligned_roi_overlay'] = roi_overlay(aligned, scope)
            diagnostics['11_roi_comparison_reference_left'] = np.hstack([
                preview(diagnostics['09_reference_roi_overlay'], (900, 900)),
                preview(diagnostics['10_aligned_roi_overlay'], (900, 900))])
        diagnostic_dir = output/'alignment'
        diagnostic_dir.mkdir()
        for name, pixels in diagnostics.items():
            artifact = diagnostic_dir/(name+'.png')
            write_image(artifact, pixels)
            diagnostic_images[name] = dict(path=artifact.relative_to(output).as_posix(),
                width=pixels.shape[1], height=pixels.shape[0],
                role=('rectified_candidate_not_content_verified' if name == '07_board_aligned' else
                      'axis_aligned_candidate_bbox' if name == '06_board_crop' else
                      'reference_roi_overlay' if name == '09_reference_roi_overlay' else
                      'confirmed_canonical_roi_overlay' if name.startswith(('10_', '11_')) else 'alignment_diagnostic'))
        if '06_board_crop' in diagnostics:
            write_image(output/'board_crop.png', diagnostics['06_board_crop'])
        if '07_board_aligned' in diagnostics:
            write_image(output/'rectified_candidate.png', diagnostics['07_board_aligned'])
        records = [row for _, row in results]
        valid = bool(alignment.get('accepted_for_pair_analysis'))
        validate_records(records, scope, valid)
        if not valid:
            if alignment.get('success'):
                alignment['failure_code'] = 'CONTENT_REGISTRATION_REJECTED'
            details = (alignment.get('content_registration', {}).get('reason') if alignment.get('success')
                       else alignment.get('reason'))
            error = ('Không xác nhận được căn chỉnh PCB. Chưa đủ dữ liệu cho cả 29 cặp. '
                     f"Chi tiết [{alignment.get('failure_code', 'ALIGNMENT_NOT_CONFIRMED')}]: {details}")
            aligned = None
        if aligned is not None:
            write_image(output/'aligned.png', aligned)
            pairs_dir = output/'pairs'
            pairs_dir.mkdir()
            for images, row in results:
                folder = pairs_dir/row['pair_id']
                folder.mkdir()
                for key in ('input_crop', 'otsu_mask_1', 'clahe_otsu_mask_1', 'adaptive_mask_1'):
                    write_image(folder/f'{key}.png', images[key])
                row['artifact_directory'] = folder.relative_to(output).as_posix()
    except Exception as exc:
        error = f'Kiểm tra thất bại: {exc}'
        aligned = None
        if scope:
            records = [dict(pair_id=p['pair_id'], roi_ids=p['roi_ids'], status='insufficient_data',
                            methods=[], reasons=['INSPECTION_ERROR: '+str(exc)]) for p in scope['pairs']]
        else:
            records = []
    progress('Đang lưu ảnh và báo cáo kết quả…')
    if aligned is not None:
        annotated = annotate_pairs(aligned, records)
    elif image is not None:
        # These pixels are still the original image, not a fabricated alignment.
        annotated = image.copy()
    else:
        raise RuntimeError(f'{error or "Không đọc được ảnh"}. Ảnh gốc được giữ tại {original_path}')
    write_image(output/'annotated.png', annotated)
    counts = Counter(r['status'] for r in records)
    report = dict(schema_version=1, operation='capture_bridge_inspection', created_at=stamp.isoformat(),
                  algorithm_id=detector.ALGORITHM_ID, detector_source_sha256=detector.digest(detector.__file__),
                  inspection_status='completed' if error is None else 'insufficient_data' if scope and not alignment.get('accepted_for_pair_analysis') else 'error',
                  error=error, captured_source=str(image_path), captured_sha256=detector.digest(original_path),
                  source_configuration=source_provenance, protocol=protocol,
                  coordinate_compatibility=coordinate_compatibility,
                  expected_pair_count=29, executed_pair_count=len(records) if aligned is not None else 0,
                  reported_pair_count=len(records), pair_counts={s: counts[s] for s in detector.STATES},
                  alignment=alignment, aligned_image_available=aligned is not None,
                  diagnostics=dict(images=diagnostic_images,
                      candidate_details='alignment.candidates',
                      content_registration=alignment.get('content_registration', {}),
                      accepted_for_pair_analysis=bool(alignment.get('accepted_for_pair_analysis'))),
                  covered_roi_ids=scope['covered_roi_ids'] if scope else [], excluded_roi_ids=[30,31,32],
                  labels_read=False, automatic_quality_verdict=None,
                  state_mapping=dict(bridge_candidate='red_pair_context_and_ID',
                                     no_connection_observed='summary_only_not_OK',
                                     insufficient_data='yellow_pair_context_and_ID_only_if_alignment_confirmed'),
                  outputs=dict(original_image=str(original_path), aligned_image=str(output/'aligned.png') if aligned is not None else None,
                               board_crop_image=str(output/'board_crop.png') if (output/'board_crop.png').is_file() else None,
                               rectified_candidate_image=str(output/'rectified_candidate.png') if (output/'rectified_candidate.png').is_file() else None,
                               board_crop_role='candidate_bounding_box_not_canonical',
                               rectified_candidate_role='geometric_warp_not_content_confirmation',
                               annotated_image=str(output/'annotated.png'), pair_results_csv=str(output/'pair_results.csv')),
                  limitations=['Geometric pair adjacency is not independently verified.',
                               'Insufficient data and no_connection_observed never imply PCB OK.',
                               'No confirmed bridge-positive validation or generalized accuracy claim.'], pairs=records)
    detector.csv_write(output/'pair_results.csv', [dict(pair_id=r['pair_id'], roi_ids=r['roi_ids'],
        status=r['status'], reasons=r['reasons']) for r in records] or [dict(status='error', reasons=error)])
    detector.csv_write(output/'method_metrics.csv', [dict(pair_id=r['pair_id'], **m) for r in records for m in r['methods']]
                       or [dict(status='unavailable', reasons=error)])
    detector.json_write(output/'report.json', report)
    return dict(report=report, output_dir=str(output), preview_image=preview(annotated, preview_size),
                insufficient_pair_ids=[r['pair_id'] for r in records if r['status']=='insufficient_data'])
