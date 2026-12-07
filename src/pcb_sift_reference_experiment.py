"""Experimental bridge inspection using direct SIFT and the new PCB reference."""
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np

from experiment_pcb_direct_sift import (
    NEW, ROOT, ROI_FILE, ROI_IDS, Features, bridge_rois, load, load_reference,
    mapped_rois, match_image, overlay, read_bytes, register, save_csv, save_image, save_json, sha,
)
from pcb_mobilenet_data import INPUT_SIZE, MEAN, STD
from pcb_mobilenet_inspection import AlignmentVerificationError, build_prediction_display


APPROVED_ROI_SHA = 'e64f7c2f6413e1c6ebc536d0809ac5f2d0aed3c61b3431b4f6c866407c2ea987'
NEW_REFERENCE_SHA = 'a759ab69e2530dbeb437c99ef5667614cb3772109dfd663b0d51a32420a3800b'
CHECKPOINT_SHA = 'bba4d960ba3cb30f1030eb08352214afea16af3056aa859c597d247ead402e2c'


def sift_tools():
    return cv2.SIFT_create(nfeatures=8500), cv2.createCLAHE(2., (8, 8))


@lru_cache(maxsize=1)
def reference_assets():
    raw_rois = ROI_FILE.read_bytes()
    if sha(raw_rois) != APPROVED_ROI_SHA:
        raise ValueError('Checksum cấu hình 25 ROI gốc không khớp.')
    document = load(ROI_FILE)
    config = load(NEW)
    if config['reference_sha256'] != NEW_REFERENCE_SHA:
        raise ValueError('Checksum cấu hình reference mới không khớp.')
    new_path = Path(config['file'])
    new = load_reference(new_path, NEW_REFERENCE_SHA)
    old = load_reference(ROOT/document['source_image'], document['source_sha256'])
    detector, clahe = sift_tools()
    old_features = Features(old, 1100, detector, clahe, True)
    new_features = Features(new, 1100, detector, clahe, True)
    transfer, matrix, matches, inliers = register(old_features, new_features, reference_transfer=True)
    rois = bridge_rois(document)
    proposed = None
    if matrix is not None:
        try:
            proposed = mapped_rois(rois, matrix, new.shape)
        except ValueError as exc:
            transfer.update(status='UNCERTAIN', reason=str(exc))
    transfer['old_to_new_homography'] = matrix.tolist() if matrix is not None else None
    return (new_path, new_features, rois, proposed, matrix, transfer,
            match_image(old_features, new_features, matches, inliers))


def prediction_crops(image, source_to_old, rois):
    """Keep the approved ROI grid and crop size using a composed transform."""
    valid = np.full(image.shape, 255, np.uint8)
    crops = []
    for roi in rois:
        source_to_crop = np.vstack((roi['source_to_crop_affine'], [0., 0., 1.])) @ source_to_old
        size = roi['crop_size']['width'], roi['crop_size']['height']
        coverage = cv2.warpPerspective(valid, source_to_crop, size, flags=cv2.INTER_NEAREST)
        if not np.all(coverage == 255):
            raise ValueError(f'{roi["id"]}: crop thiếu pixel nguồn.')
        crops.append(cv2.warpPerspective(image, source_to_crop, size, flags=cv2.INTER_LINEAR))
    return crops


def check_checkpoint(predictor, rois):
    if predictor is None:
        raise ValueError('MobileNet chưa sẵn sàng.')
    meta = predictor.metadata
    norm = meta['normalization']
    if (meta['sha256'] != CHECKPOINT_SHA or meta['class_to_idx'] != {'OK': 0, 'BRIDGE': 1}
            or INPUT_SIZE != 224 or norm['tensor_dtype'] != 'float32'
            or not np.isclose(norm['scale'], 1/255)
            or not np.allclose(norm['mean'], MEAN) or not np.allclose(norm['std'], STD)):
        raise ValueError('Checkpoint hoặc tiền xử lý không khớp cấu hình cầu hàn vòng 3.')
    if len(rois) != 25 or {r['id'] for r in rois} != ROI_IDS:
        raise ValueError('Bộ đầu vào không có đủ 25 ROI ngang/dọc đã xác nhận.')


def verify_fixed_roi_context(reference, aligned, feature_mask, rois, *, support_radius=350):
    """Check the fixed warp using distributed, non-solder gradient patches."""
    def gradient(image):
        small = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        smooth = cv2.GaussianBlur(small, (5, 5), 1.2)
        return np.clip(cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
                                    cv2.Sobel(smooth, cv2.CV_32F, 0, 1)), 0, 180)

    ref, query = gradient(reference), gradient(aligned)
    mask = cv2.resize(feature_mask, ref.shape[::-1], interpolation=cv2.INTER_NEAREST)
    def measure(radius, centers, step):
        search = 20
        border = radius+search
        controls = []
        for y in range(border+9, ref.shape[0]-border-9, step):
            for x in range(border+9, ref.shape[1]-border-9, step):
                if centers is not None and np.min(np.linalg.norm(centers-[2*x, 2*y], axis=1)) > support_radius:
                    continue
                delta = match(x, y, radius, search, border)
                if delta is not None:
                    controls.append((2*x, 2*y, delta))
        return np.asarray(controls, np.float64).reshape(-1, 3)

    def match(x, y, radius, search, border):
        template = ref[y-radius:y+radius+1, x-radius:x+radius+1]
        visible = mask[y-radius:y+radius+1, x-radius:x+radius+1] > 0
        if visible.mean() < .75 or template[visible].std() < 13:
            return None
        window = query[y-border:y+border+1, x-border:x+border+1]
        score = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED, mask=visible.astype(np.uint8))
        score[~np.isfinite(score)] = -1
        _, peak, _, (u, v) = cv2.minMaxLoc(score)
        score[max(0, v-4):v+5, max(0, u-4):u+5] = -1
        if peak >= .55 and peak-score.max() >= .09 and 0 < u < 2*search and 0 < v < 2*search:
            return float(2*np.hypot(u-search, v-search))
        return None

    evidence = measure(26, None, 24)
    support = evidence[evidence[:, 2] <= 20]
    quadrants = (support[:, 0] >= reference.shape[1]/2).astype(int) + 2*(
        support[:, 1] >= reference.shape[0]/2).astype(int)
    counts = np.bincount(quadrants, minlength=4)
    fraction = len(support)/max(1, len(evidence))
    median = float(np.median(evidence[:, 2])) if len(evidence) else None
    uncovered = []
    nearest = {}
    for r in rois:
        distances = np.linalg.norm(support[:, :2]-r['center_xy'], axis=1)
        distance = float(distances.min()) if len(distances) else None
        nearest[r['id']] = distance
        if distance is None or distance > support_radius:
            uncovered.append(r['id'])
    additional = {}
    if uncovered and len(support) >= 20 and fraction >= .65 and counts.min() >= 3 and median <= 12:
        centers = {r['id']: r['center_xy'] for r in rois if r['id'] in uncovered}
        local = measure(16, np.asarray(list(centers.values())), 18)
        for roi_id, center in centers.items():
            distance = np.linalg.norm(local[:, :2]-center, axis=1)
            near = local[distance <= support_radius]
            accepted = near[near[:, 2] <= 20]
            additional[roi_id] = dict(matches=len(near), support=len(accepted))
            if len(accepted) >= 2 and len(accepted)/len(near) >= .65:
                uncovered.remove(roi_id)
    distributed_pass = bool(len(support) >= 20 and fraction >= .65 and counts.min() >= 3
                            and median is not None and median <= 12)
    passed = distributed_pass and not uncovered
    reason = ''
    if not passed:
        median_text = f'{median:.2f} px' if median is not None else 'chưa đo được'
        reason = (f'Đối chiếu vùng mạch cố định chưa đạt: {len(support)}/{len(evidence)} điểm hỗ trợ, '
                  f'median {median_text}, điểm hỗ trợ theo góc {counts.tolist()}.')
        if uncovered:
            reason += ' Thiếu điểm gần '+', '.join(uncovered)+'.'
    return dict(passed=passed, distributed_pass=distributed_pass, reason=reason,
                support_count=len(support), match_count=len(evidence),
                support_fraction=fraction, median_residual_px=median, quadrant_counts=counts.tolist(),
                nearest_support_px=nearest, additional_context=additional, uncovered_roi_ids=uncovered,
                thresholds=dict(min_support=20, min_fraction=.65, min_per_quadrant=3,
                                max_median_px=12, max_support_error_px=20, max_roi_distance_px=support_radius))


def verify_roi_geometry(image, source_to_old, transfer, inspector, rois):
    if transfer['status'] == 'PASS':
        return dict(passed=True, method='reference_transfer_sift')
    if inspector is None or getattr(inspector, 'roi_sha', None) != APPROVED_ROI_SHA:
        return dict(passed=False, reason='Chưa có bộ xác minh SIFT cho hệ tọa độ 25 ROI gốc.')
    aligned = cv2.warpPerspective(image, source_to_old, inspector.reference.shape[::-1])
    try:
        metrics = inspector.verify_alignment(aligned)
    except AlignmentVerificationError as exc:
        # Keep the SIFT threshold. Check the same fixed warp by another signal
        # when global descriptor counts are weak on this experimental reference.
        context = verify_fixed_roi_context(inspector.reference, aligned, inspector.feature_mask, rois)
        return dict(passed=context['passed'], method='fixed_roi_gradient_context',
                    reason=context['reason'], metrics=exc.metrics, context=context)
    return dict(passed=True, method='same_frame_sift_in_approved_roi_coordinates', metrics=metrics)


def verify_missing_bridge_pads(source, source_to_old, verification, report, rois, inspector):
    context = verification.get('context', {})
    missing = context.get('uncovered_roi_ids', [])
    solder = getattr(inspector, 'solder_inspector', None)
    if verification['passed'] or not context.get('distributed_pass') or not missing or solder is None:
        return
    from pcb_insufficient_solder_camera_inspection import PAD_TO_JOINT, projected_rois

    try:
        alignment = sift_branch_alignment('solder', source, report)
        if alignment is None:
            return
        matrix, evidence = alignment
        snapshot = report['snapshot']
        projected = projected_rois(solder.config, matrix, (snapshot['width'], snapshot['height']))
    except (ValueError, KeyError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
        verification['pad_crosscheck_error'] = str(exc)
        return
    polygons = {r['id']: np.asarray(r['polygon_xy'], np.float32) for r in projected}
    inverse = np.linalg.inv(source_to_old)
    checks = {}
    for roi in rois:
        if roi['id'] not in missing:
            continue
        points = cv2.perspectiveTransform(np.asarray(roi['pad_centers_xy'], np.float64)[None], inverse)[0]
        pads = {}
        for pad, point in zip(roi['pad_ids'], points, strict=True):
            joint = PAD_TO_JOINT.get(pad)
            if joint is not None and f'ROI_{joint:03}' in polygons:
                polygon = polygons[f'ROI_{joint:03}']
                pads[pad] = cv2.pointPolygonTest(polygon, tuple(point), True)
        checks[roi['id']] = dict(distances_to_joint_edge_px=pads,
                                 passed=len(pads) == 2 and min(pads.values()) >= 2)
    verification['pad_crosscheck'] = dict(roi_checks=checks, alignment=evidence)
    if set(checks) == set(missing) and all(c['passed'] for c in checks.values()):
        verification.update(passed=True, reason='', method='fixed_roi_context_and_verified_joint_mapping')


def inspect_capture(source, folder, snapshot, predictor, progress, *, inspector=None, auto_rotation=False):
    folder, source = Path(folder), Path(source)
    report = dict(mode='experimental_direct_sift_new_reference', source_path=str(source), success=False,
                  snapshot=snapshot, sift_status='NOT_EVALUATED', roi_status='NOT_EVALUATED',
                  expected_roi_ids=sorted(ROI_IDS), expected_roi_count=25, overlay_roi_count=0,
                  executed_roi_count=0, counts=None, predictions=[], error=None)
    preview = None
    if auto_rotation:
        report['auto_rotation'] = dict(status='NOT_EVALUATED', detected_clockwise=None, correction_clockwise=None)
    try:
        raw = source.read_bytes()
        image = read_bytes(raw, cv2.IMREAD_UNCHANGED)
        if (image.dtype != np.uint8 or image.shape != (snapshot['height'], snapshot['width'])
                or sha(image.tobytes()) != snapshot['pixel_bytes_sha256']):
            raise ValueError('Ảnh BMP không khớp frame Mono8 đã lưu.')
        report['source_sha256'] = sha(raw)
        preview = cv2.resize(image, (1320, round(image.shape[0]*1320/image.shape[1])),
                             interpolation=cv2.INTER_AREA)
        progress('Đang căn chỉnh SIFT trực tiếp với reference mới…')
        reference, ref, rois, projected, old_to_new, transfer, transfer_matching = reference_assets()
        report.update(reference_path=str(reference), reference_sha256=NEW_REFERENCE_SHA,
                      roi_file=str(ROI_FILE), roi_sha256=APPROVED_ROI_SHA, roi_transfer=transfer)
        save_image(folder/'reference_transfer_matching.jpg', transfer_matching)
        detector, clahe = sift_tools()
        query = Features(image, 2000, detector, clahe)
        sift, matrix, matches, inliers = register(query, ref)
        preview_source, preview_matrix = image, matrix
        if auto_rotation:
            from experiment_pcb_cardinal_rotation import normalize_capture
            from experiment_pcb_direct_sift import points

            progress('Auto Rotation đang xác minh hướng PCB và căn chỉnh về 0°…')
            direct = sift
            save_image(folder/'orientation_matching.jpg', match_image(query, ref, matches, inliers))
            upright_match = (query, sift, matrix, matches, inliers)

            def match_upright(normalized):
                nonlocal upright_match
                normalized_query = Features(normalized, 2000, detector, clahe)
                upright_match = (normalized_query, *register(normalized_query, ref))
                return upright_match[1:3]

            centers = points(old_to_new, [r['center_xy'] for r in rois])
            rotation, normalized, upright_matrix, composed = normalize_capture(
                image, direct, matrix, centers, match_upright)
            report['auto_rotation'] = dict(rotation, direct=direct, upright=upright_match[1] if normalized is not None else None)
            query, sift, _, matches, inliers = upright_match
            if normalized is not None:
                save_image(folder/'pcb_upright.png', normalized)
            if rotation['status'] == 'PASS':
                preview_source, preview_matrix, matrix = normalized, upright_matrix, composed
            else:
                sift = dict(sift, status='FAIL', reason=rotation['reason'])
                matrix = None
        report.update(sift_status=sift['status'], sift=sift,
                      source_to_reference=matrix.tolist() if matrix is not None else None)
        save_image(folder/'sift_matching.jpg', match_image(query, ref, matches, inliers))
        if sift['status'] != 'PASS':
            report['error'] = sift['reason']
        else:
            ref_coordinates = [ref.keys[m.trainIdx].pt for m, accepted in zip(matches, inliers, strict=True) if accepted]
            report['sift_support_xy'] = (np.asarray(ref_coordinates)/ref.scale.diagonal()[:2]).tolist()
            report['roi_status'] = 'UNVERIFIED'
            aligned = cv2.warpPerspective(preview_source, preview_matrix, ref.image.shape[::-1])
            preview = aligned
            save_image(folder/'pcb_aligned.png', aligned)
            if projected is None:
                report['error'] = 'Không chiếu được đủ 25 ROI: '+transfer['reason']
            else:
                projected_in_source = mapped_rois(projected, np.linalg.inv(matrix), image.shape)
                report['overlay_roi_count'] = len(projected_in_source)
                preview = overlay(aligned, projected, '25 ROI - CHUA XAC MINH', tentative=True)
                save_image(folder/'roi_overlay.png', preview)
                source_to_old = np.linalg.solve(old_to_new, matrix)
                verification = verify_roi_geometry(image, source_to_old, transfer, inspector, rois)
                verify_missing_bridge_pads(source, source_to_old, verification, report, rois, inspector)
                report['roi_verification'] = verification
                if not verification['passed']:
                    report['error'] = 'Xác minh 25 ROI trên frame chưa đạt. '+verification['reason']
                else:
                    check_checkpoint(predictor, rois)
                    crops = prediction_crops(image, source_to_old, rois)
                    report['roi_status'] = 'VERIFIED'
                    progress('MobileNetV3-Small đang kiểm tra 25 cặp đã xác minh…')
                    predictions = predictor.predict(crops)
                    if len(predictions) != 25 or any(
                            not np.isfinite([p['probability_ok'], p['probability_bridge'], p['confidence']]).all()
                            for p in predictions):
                        raise ValueError('Mô hình không trả đủ 25 kết quả hợp lệ.')
                    rows = [dict(p, roi_id=r['id']) for r, p in zip(rois, predictions, strict=True)]
                    display_rois = [dict(p, center_xy=np.mean(p['polygon_xy'], axis=0).tolist(), number=r['number'])
                                    for r, p in zip(rois, projected, strict=True)]
                    marked, counts = build_prediction_display(aligned, display_rois, rows, expected_ids=ROI_IDS)
                    save_image(folder/'roi_predictions.png', marked)
                    save_csv(folder/'predictions.csv', rows)
                    preview = marked
                    report.update(success=True, executed_roi_count=25, counts=counts, predictions=rows,
                                  model=predictor.metadata, inspection_scope='same_row_or_column',
                                  active_roi_ids=sorted(ROI_IDS), registration=dict(
                                      source_to_reference_homography=source_to_old.tolist()))
    except (ValueError, KeyError, OSError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
        report['error'] = str(exc)
    save_json(folder/'report.json', report)
    return dict(report=report, preview_image=preview, output_dir=str(folder))


def scratch_module_path():
    branch = str(Path(__file__).with_name('pcb_scratch_experiment'))
    if branch not in sys.path:
        sys.path.append(branch)


@lru_cache(maxsize=2)
def template_to_new(branch):
    scratch_module_path()
    from trace_batch_geometry import alignment

    if branch == 'scratch':
        from efficientnet_camera_preview import scratch_reference

        template, holes, traces = scratch_reference()
    else:
        from pcb_insufficient_solder_camera_inspection import CONFIG, read_gray
        from pcb_bridge_hole_alignment import mounting_holes

        config = load(CONFIG)
        template, digest = read_gray(config['reference_path'])
        if digest != config['reference_sha256']:
            raise ValueError('Checksum ảnh chuẩn thiếu thiếc không khớp.')
        holes, _ = mounting_holes(template)
        traces = None
    config = load(NEW)
    ref = load_reference(Path(config['file']), NEW_REFERENCE_SHA)
    matrix, evidence = alignment(template, ref, holes, np.float32(config['hole_centers_reference']))
    if not evidence['passed']:
        raise ValueError('Chưa xác minh được phép chuyển mẫu riêng sang reference SIFT.')
    return template, holes, traces, matrix, evidence


def sift_branch_alignment(branch, source, bridge):
    if bridge['sift_status'] != 'PASS':
        return None
    template, holes, traces, transfer, evidence = template_to_new(branch)
    seed = np.linalg.solve(np.asarray(bridge['source_to_reference']), transfer)
    if branch == 'solder':
        from trace_batch_geometry import alignment

        image = read_bytes(source.read_bytes(), cv2.IMREAD_UNCHANGED)
        matrix, check = alignment(template, image, holes, initial_homography=seed)
        if check['passed']:
            return matrix, dict(check, seed='direct_sift', template_to_new=evidence)
        return None

    # The scratch template transfer has passed held-out verification. Require
    # live SIFT support close to the entire mapped contour of each of its regions.
    controls = np.asarray(bridge['sift_support_xy'], np.float32)
    distances = {}
    contours = {}
    for region, trace in enumerate(traces, 1):
        polygon = cv2.perspectiveTransform(np.asarray(trace['points'], np.float32)[None], transfer)[0]
        contours[f'{region:03}'] = polygon
        delta = np.linalg.norm(polygon[:, None]-controls[None, :], axis=2)
        distances[f'{region:03}'] = dict(max_nearest_px=float(delta.min(axis=1).max()),
                                         near_inliers=int(np.count_nonzero(delta.min(axis=0) <= 240)))
    weak = [n for n, x in distances.items() if x['max_nearest_px'] > 240 or x['near_inliers'] < 3]
    context = None
    if weak:
        _, ref, *_ = reference_assets()
        image = read_bytes(source.read_bytes(), cv2.IMREAD_UNCHANGED)
        aligned = cv2.warpPerspective(image, np.asarray(bridge['source_to_reference']), ref.image.shape[::-1])
        mask = np.zeros_like(ref.image)
        mask[80:-80, 80:-80] = 255
        probes = []
        for region in weak:
            polygon = contours[region]
            _, indices = np.unique(np.rint(polygon/48).astype(int), axis=0, return_index=True)
            probes.extend(dict(id=f'{region}:{i}', center_xy=polygon[i]) for i in indices)
        context = verify_fixed_roi_context(ref.image, aligned, mask, probes, support_radius=240)
        if not context['passed']:
            return None
    return seed, dict(passed=True, method='direct_sift_with_verified_template_transfer',
                      template_to_new=evidence, region_support=distances, gradient_context=context,
                      max_nearest_px=240, min_near_inliers=3)


def inspect_solder(source, snapshot, folder, inspector, bridge, progress):
    from pcb_insufficient_solder_camera_inspection import BLOCKED, bridge_exclusions

    solder = getattr(inspector, 'solder_inspector', None)
    if solder is None:
        raise ValueError(getattr(inspector, 'solder_initialization_error', None) or 'Mô hình thiếu thiếc chưa sẵn sàng.')
    if bridge['sift_status'] != 'PASS':
        if bridge.get('sift', {}).get('reason') == 'Đã xác nhận PCB xoay 180 độ.':
            raise ValueError('PCB xoay 180°, chưa đánh giá thiếu thiếc.')
        from pcb_bridge_hole_alignment import align_by_mounting_holes

        # Keep the existing orientation check when the new reference cannot
        # supply it. A rejection here is local to the solder branch.
        gray = read_bytes(source.read_bytes(), cv2.IMREAD_UNCHANGED)
        aligned, _, _ = align_by_mounting_holes(gray, inspector.reference, inspector.holes)
        inspector.verify_alignment(aligned)
    progress('Đang kiểm tra thiếu thiếc trên 32 ROI riêng…')
    # Evaluate the solder branch independently. Cross-check pad exclusions only
    # after both branches have returned valid results for this frame.
    verified = sift_branch_alignment('solder', source, bridge)
    if verified is None and bridge.get('auto_rotation', {}).get('correction_clockwise'):
        raise ValueError('Chưa xác minh được 32 ROI thiếu thiếc sau Auto Rotation.')
    report = solder.inspect(source, folder, None, snapshot, verified_alignment=verified)['report']
    try:
        excluded, status, unmapped = bridge_exclusions(bridge, solder.bridge_doc, report['roi_geometry'])
    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as exc:
        return dict(report, mapping_status='UNVERIFIED_PAD_MAPPING', mapping_warning=str(exc))
    rows = [dict(r, status=BLOCKED, probability_insufficient_solder=None, bridge_rois=excluded[r['roi_id']])
            if r['roi_id'] in excluded else r for r in report['predictions']]
    counts = {label: sum(r['status'] == label for r in rows) for label in report['counts']}
    return dict(report, predictions=rows, counts=counts, checked=len(rows)-counts[BLOCKED],
                mapping_status=status, unmapped_bridge_pads=unmapped,
                bridge_inspection_scope=bridge.get('inspection_scope'))


def inspect_scratch(source, snapshot, folder, progress, *, orientation=None, bridge=None):
    scratch_module_path()
    from efficientnet_camera_preview import inspect_scratch as inspect_regions
    from pcb_bridge_hole_alignment import mounting_holes

    if orientation == 'ROTATED_180':
        raise ValueError('PCB xoay 180°, chưa đánh giá xước.')
    progress('Đang xác minh hình học riêng cho 8 vùng xước…')
    verified = sift_branch_alignment('scratch', source, bridge) if bridge else None
    if verified is not None:
        return inspect_regions(source, snapshot, {}, folder, progress, verified_alignment=verified)
    if bridge and bridge.get('auto_rotation', {}).get('correction_clockwise'):
        raise ValueError('Chưa xác minh được 8 vùng xước sau Auto Rotation.')
    gray = read_bytes(source.read_bytes(), cv2.IMREAD_UNCHANGED)
    holes, _ = mounting_holes(gray)
    anchors = dict(orientation='UPRIGHT', registration=dict(source_hole_centers_xy=holes.tolist()))
    return inspect_regions(source, snapshot, anchors, folder, progress)


def run_branch(folder, inspect):
    try:
        return inspect()
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, cv2.error, np.linalg.LinAlgError) as exc:
        report = dict(success=False, error=str(exc))
        folder.mkdir(exist_ok=True)
        if not (folder/'report.json').exists():
            save_json(folder/'report.json', report)
        return report


def mark_defects(preview, transform, solder, scratch):
    if preview.ndim == 2:
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    else:
        preview = preview.copy()

    def mark(label, polygon, color):
        points = cv2.perspectiveTransform(np.asarray(polygon, dtype=np.float64)[None], transform)[0]
        xy = np.round(points).astype(np.int32)
        cv2.polylines(preview, [xy], True, color, 3, cv2.LINE_AA)
        anchor = tuple(xy[0]+[0, -6])
        cv2.putText(preview, label, anchor, 0, .72, (15, 15, 15), 4, cv2.LINE_AA)
        cv2.putText(preview, label, anchor, 0, .72, color, 2, cv2.LINE_AA)

    if solder.get('success'):
        geometry = {r['id']: r['polygon_xy'] for r in solder['roi_geometry']}
        for row in solder['predictions']:
            if row['status'] == 'INSUFFICIENT_SOLDER':
                roi = row['roi_id']
                mark('T'+roi[-3:], geometry[roi], (255, 220, 0))
    if scratch.get('success'):
        for row in scratch['results']:
            if row['prediction'] == 'SCRATCH':
                region = row['region']
                mark('S'+region, scratch['geometry'][region]['points'], (255, 0, 255))
    return preview


def inspect_all(source, folder, snapshot, inspector, progress, *, auto_rotation=False):
    source, folder = Path(source), Path(folder)
    bridge_folder = folder/'bridge'
    bridge_folder.mkdir()
    bridge_result = inspect_capture(source, bridge_folder, snapshot, getattr(inspector, 'predictor', None), progress,
                                    inspector=inspector, auto_rotation=auto_rotation)
    bridge, preview = bridge_result['report'], bridge_result['preview_image']
    solder_folder, scratch_folder = folder/'insufficient_solder', folder/'scratch_efficientnet'
    if auto_rotation and (bridge['sift_status'] != 'PASS' or bridge['roi_status'] != 'VERIFIED'):
        solder = dict(success=False, error='Dừng vì Auto Rotation hoặc kiểm chứng 25 ROI chưa đạt.')
        scratch = solder.copy()
    else:
        solder = run_branch(solder_folder, lambda: inspect_solder(
            source, snapshot, solder_folder, inspector, bridge, progress))
        sift = bridge.get('sift', {})
        orientation = 'ROTATED_180' if sift.get('reason') == 'Đã xác nhận PCB xoay 180 độ.' else None
        scratch = run_branch(scratch_folder, lambda: inspect_scratch(
            source, snapshot, scratch_folder, progress, orientation=orientation, bridge=bridge))
    if preview is not None:
        if bridge['sift_status'] == 'PASS':
            transform = np.asarray(bridge['source_to_reference'])
        else:
            height, width = preview.shape[:2]
            transform = np.diag([width/snapshot['width'], height/snapshot['height'], 1.])
        preview = mark_defects(preview, transform, solder, scratch)
    ratios = dict(
        bridge=(bridge['counts']['BRIDGE'], bridge['executed_roi_count']) if bridge.get('success') else None,
        solder=(solder['counts']['INSUFFICIENT_SOLDER'], solder['checked'])
        if solder.get('success') and solder['checked'] else None,
        scratch=(scratch['counts']['SCRATCH'], scratch['evaluated']) if scratch.get('success') else None,
    )
    verdict = ('NG' if any(r and r[0] for r in ratios.values()) else
               'OK' if all(r is not None for r in ratios.values()) else None)
    if preview is not None:
        save_image(folder/'combined_overlay.png', preview)
    save_json(folder/'report.json', dict(mode=bridge['mode'], source_path=str(source), snapshot=snapshot,
              sift_status=bridge['sift_status'], bridge=bridge, insufficient_solder=solder, scratch=scratch,
              ratios=ratios, verdict=verdict))
    return dict(report=bridge, preview_image=preview, output_dir=str(folder),
                solder=solder, scratch=scratch, ratios=ratios, verdict=verdict)
