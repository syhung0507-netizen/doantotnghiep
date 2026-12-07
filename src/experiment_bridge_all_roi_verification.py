"""Offline four-hole alignment and independent context/pad checks for all 43 bridge ROIs."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from build_ok_v2_aligned_crops import crop_with_roi, gradient
from experiment_align_pcb_four_holes import (
    CAMERA, ROOT, align_by_mounting_holes, geometry, load, project, read_bytes,
    roi_sheet, save_csv, save_image, save_json, sha,
)
from experiment_bridge_sift_threshold import latest_sources
from experiment_verify_four_hole_rois import assess_orientation, prepare_patches, render
from mobilenet_bridge_inference import MobileNetBridgePredictor
from pcb_bridge_roi_geometry_experiment import GeometryConfig, ROIGeometryExperiment, masked_zncc
from pcb_mobilenet_inspection import AlignmentVerificationError, PcbMobileNetInspector, build_prediction_display


OLD = ROOT/'results/four_holes_only_20261201_192206_962854_28a1f9af'
MIN_PAD_CORRELATION = .42
MIN_PEAK_GAP = .045
MAX_CONTEXT_AGREEMENT = 6.
MAX_PAD_SHIFT = 12.
MIN_CLEARANCE = 0.


class LocalChecks(ROIGeometryExperiment):
    """Reuse the two endpoint context checks without initializing SIFT."""

    def __init__(self, comparator):
        self.config = GeometryConfig()
        self.reference = comparator.reference
        self.rois = comparator.rois
        self.document = load(comparator.roi_file)
        self.pads = {p['id']: p for p in self.document['pads']}
        self.ref_gradient = gradient(self.reference)
        self.context_mask = np.zeros_like(self.reference)
        self.context_mask[50:-50, 50:-50] = 255
        for pad in self.pads.values():
            xy = tuple(np.rint(pad['center_xy']).astype(int))
            cv2.circle(self.context_mask, xy, pad['radius_px']+self.config.pad_exclusion_margin_px, 0, -1)
        for point in comparator.holes:
            cv2.circle(self.context_mask, tuple(np.rint(point).astype(int)), 180, 0, -1)
        self.patches, self.center = prepare_patches(self.reference, self.pads, comparator.holes, self.rois)

    def pad_forms(self, query):
        """Track a pad-shaped annulus rather than matching the shiny center of the joint."""
        result = {}
        search = 20
        for pid, pad in self.pads.items():
            x, y = np.rint(pad['center_xy']).astype(int)
            radius = pad['radius_px']
            extent = round(1.18*radius)
            dx, dy = np.meshgrid(np.arange(-extent, extent+1), np.arange(-extent, extent+1))
            r2 = dx*dx+dy*dy
            mask = ((r2 >= (.52*radius)**2) & (r2 <= extent**2)).astype(np.uint8)
            y0, y1 = y-extent, y+extent+1
            x0, x1 = x-extent, x+extent+1
            template = self.ref_gradient[y0:y1, x0:x1]
            window = query[y0-search:y1+search, x0-search:x1+search]
            info = dict(pad=pid, reliable=False, correlation=None, peak_gap=None, center=None,
                        shift_px=None, cycle_px=None, reason='pad_context_out_of_bounds')
            result[pid] = info
            if (y0-search < 0 or x0-search < 0 or window.shape != (template.shape[0]+2*search,
                                                                  template.shape[1]+2*search)):
                continue
            scores = masked_zncc(window, template, mask)
            if scores is None:
                info['reason'] = 'reference_pad_annulus_without_texture'
                continue
            _, peak, _, (u, v) = cv2.minMaxLoc(scores)
            tx, ty = u-search, v-search
            scores[max(0, v-5):v+6, max(0, u-5):u+6] = -1
            gap = float(peak-scores.max())
            back = masked_zncc(self.ref_gradient[y0-search:y1+search, x0-search:x1+search],
                               query[y0+ty:y1+ty, x0+tx:x1+tx], mask)
            cycle = None
            if back is not None:
                _, _, _, (bx, by) = cv2.minMaxLoc(back)
                cycle = float(np.hypot(bx-search, by-search))
            reliable = (peak >= MIN_PAD_CORRELATION and gap >= MIN_PEAK_GAP
                        and abs(tx) < search and abs(ty) < search and cycle is not None and cycle <= 3)
            info.update(correlation=float(peak), peak_gap=gap, cycle_px=cycle,
                        center=(np.asarray(pad['center_xy'])+[tx, ty]).tolist(),
                        shift_px=float(np.hypot(tx, ty)), reliable=reliable,
                        reason='' if reliable else 'pad_edge_weak_ambiguous_or_inconsistent')
        return result

    def verify(self, aligned, valid, registration, missing):
        orientation, upright, reversed_, _ = assess_orientation(aligned, self.patches, self.center)
        query = gradient(aligned)
        forms = self.pad_forms(query)
        holes_verified = all(d['fitted_ring_contours'] > 0 for d in registration['hole_detection'])
        checks = []
        for roi in self.rois:
            context = self.check_roi(aligned, valid, query, roi)
            reasons, failures, pads = [], [], []
            size = roi['crop_size']
            affine = np.asarray(roi['source_to_crop_affine'])
            if orientation == 'ROTATED_180':
                failures.append('rotated_180')
            elif orientation != 'UPRIGHT':
                reasons.append('orientation_unconfirmed')
            if not holes_verified:
                reasons.append('hole_contour_unconfirmed')
            if roi['id'] in missing:
                failures.append('roi_missing_source_pixels')
            for i, (pid, reference, radius, anchor) in enumerate(zip(
                    roi['pad_ids'], roi['pad_centers_xy'], roi['pad_envelope_radii_px'], context['anchors'], strict=True), 1):
                pad = dict(forms[pid], estimated_center=None, context_agreement_px=None, clearance_px=None, center_margin_px=None)
                pads.append(pad)
                if not anchor['passed']:
                    reasons.append(f'endpoint_{i}_context_unverified')
                if not pad['reliable']:
                    reasons.append(f'endpoint_{i}_pad_edge_unverified')
                if not (anchor['passed'] and pad['reliable']):
                    continue
                estimated = np.asarray(pad['center'])
                local = np.asarray(reference)+[anchor['dx_px'], anchor['dy_px']]
                agreement = float(np.linalg.norm(estimated-local))
                if agreement > MAX_CONTEXT_AGREEMENT:
                    reasons.append(f'endpoint_{i}_context_and_pad_disagree')
                    pad['context_agreement_px'] = agreement
                    continue
                x, y = affine@np.r_[estimated, 1]
                margin = float(min(x, y, size['width']-1-x, size['height']-1-y))
                clearance = margin-radius
                pad.update(estimated_center=estimated.tolist(), context_agreement_px=agreement,
                           clearance_px=float(clearance), center_margin_px=margin)
                if margin < -3 or clearance < -3:
                    failures.append(f'endpoint_{i}_pad_outside_fixed_roi')
                elif clearance < MIN_CLEARANCE or pad['shift_px'] > MAX_PAD_SHIFT:
                    reasons.append(f'endpoint_{i}_pad_margin_or_shift')
            status = 'FAIL' if failures else 'UNCERTAIN' if reasons else 'PASS'
            checks.append(dict(roi_id=roi['id'], status=status, reasons=failures+reasons,
                               reason=';'.join(failures+reasons), pads=pads, context=context))
        return checks, dict(status=orientation, upright=upright, rotated=reversed_, holes_verified=holes_verified)


def cases():
    from csv import DictReader
    with (OLD/'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        existing = list(DictReader(stream))
    recent = latest_sources()
    if len(existing) != 105:
        raise ValueError('Expected original 105-image inventory.')
    old = [(CAMERA/r['capture']/r['image'], 'old_105') for r in existing]
    choices = old + [(path, 'recent_5') for _, path, _ in recent]
    if len({p.resolve() for p, _ in choices}) != 110:
        raise ValueError('The recent five and historical 105 images must be distinct.')
    return choices


def rejected_rows(rois):
    return [dict(roi_id=r['id'], status='UNCERTAIN', reasons=['no_valid_homography'],
                 reason='no_valid_homography', pads=[], context={}) for r in rois]


def inspect(path, cohort, dest, comparator, verifier, predictor):
    dest.mkdir(parents=True)
    old = load(path.parent/'report.json')
    raw = path.read_bytes()
    image = read_bytes(raw, cv2.IMREAD_UNCHANGED)
    snapshot = old['snapshot']
    if (Path(old['source_path']).resolve() != path.resolve() or image.dtype != np.uint8 or
            image.shape != (snapshot['height'], snapshot['width']) or
            sha(image.tobytes()) != snapshot['pixel_bytes_sha256']):
        raise ValueError(f'Original capture is not verified: {path}')
    report = dict(image=path.name, cohort=cohort, source=str(path), source_sha256=sha(raw),
                  original_sift_success=old['success'], current_sift_pass=False, mobile_roi_count=0)
    rois = verifier.rois
    try:
        aligned, valid, reg = align_by_mounting_holes(image, verifier.reference, comparator.holes)
        holes, missing = geometry(image, verifier.reference, reg, rois, valid)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
        rows = rejected_rows(rois)
        report.update(status='FAIL', reason=str(error), checks=rows, roi_counts={'UNCERTAIN': 43})
        save_json(dest/'report.json', report)
        return report, rows
    report.update(registration=reg, holes=holes)
    # This baseline is comparison only. Its decision never enters the 43-ROI gate.
    try:
        sift = comparator.verify_alignment(aligned)
    except AlignmentVerificationError as error:
        sift = error.metrics
    report.update(current_sift_pass=sift['passed'], sift_comparison=sift)
    rows, orientation = verifier.verify(aligned, valid, reg, missing)
    inverse = np.linalg.inv(reg['source_to_reference_homography'])
    for roi, row in zip(rois, rows, strict=True):
        row['polygon_source_xy'] = project(inverse, np.asarray(roi['polygon_xy'])).tolist()
    counts = Counter(r['status'] for r in rows)
    status = 'FAIL' if counts['FAIL'] else 'UNCERTAIN' if counts['UNCERTAIN'] else 'PASS'
    report.update(status=status, roi_counts=dict(counts), orientation=orientation, checks=rows,
                  reason=';'.join(sorted({reason for row in rows for reason in row['reasons']})))
    save_image(dest/'aligned.png', aligned)
    save_image(dest/'roi_overlay.jpg', render(aligned, rois, rows))
    for i in range(0, len(rois), 12):
        page = rois[i:i+12]
        if len(page) % 2:
            # Existing sheet renderer expects paired tiles. Pad only the presentation.
            sheet = roi_sheet(verifier.reference, aligned, page[:-1])
            tile = roi_sheet(verifier.reference, aligned, [page[-1], page[-1]])
            tile[:, tile.shape[1]//2:] = 235
            sheet = cv2.vconcat([sheet, tile])
        else:
            sheet = roi_sheet(verifier.reference, aligned, page)
        save_image(dest/f'roi_comparison_{i//12+1:02}.jpg', sheet)
    if (len(rows) == 43 and len({row['roi_id'] for row in rows}) == 43 and counts['PASS'] == 43
            and orientation['holes_verified'] and orientation['status'] == 'UPRIGHT'):
        crops = [crop_with_roi(aligned, roi) for roi in rois]
        report['mobile_roi_count'] = len(crops)
        try:
            predictions = [dict(p, roi_id=roi['id']) for roi, p in zip(rois, predictor.predict(crops), strict=True)]
            marked, labels = build_prediction_display(aligned, rois, predictions)
            save_image(dest/'mobilenet_overlay.png', marked)
            save_csv(dest/'mobilenet.csv', predictions)
            report['model_counts'] = labels
        except (ValueError, RuntimeError, OSError, cv2.error) as error:
            report['model_error'] = str(error)
    save_json(dest/'report.json', report)
    return report, rows


def main():
    cv2.setNumThreads(4)
    import logging
    logging.getLogger('pcb_mobilenet_inspection').setLevel(logging.ERROR)
    comparator = PcbMobileNetInspector(predictor=object(), scope='all_pairs')
    verifier = LocalChecks(comparator)
    predictor = MobileNetBridgePredictor()
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    out = ROOT/'results'/f'bridge_43_roi_verification_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    chosen = cases()
    out.mkdir()
    save_json(out/'config.json', dict(roi_sha256=comparator.roi_sha, reference=str(comparator.reference_path),
                                     model=predictor.metadata, image_count=len(chosen),
                                     thresholds=dict(pad_correlation=MIN_PAD_CORRELATION, pad_peak_gap=MIN_PEAK_GAP,
                                                     context_agreement_px=MAX_CONTEXT_AGREEMENT, pad_shift_px=MAX_PAD_SHIFT,
                                                     minimum_clearance_px=MIN_CLEARANCE)))
    print(out, flush=True)
    images, details = [], []
    for i, (path, cohort) in enumerate(chosen, 1):
        cv2.setRNGSeed(42)
        dest = out/cohort/path.stem
        report, rows = inspect(path, cohort, dest, comparator, verifier, predictor)
        counts = report['roi_counts']
        images.append(dict(image=path.name, cohort=cohort, status=report['status'],
                           previous_capture_success=report['original_sift_success'], current_sift_45=report['current_sift_pass'],
                           pass_rois=counts.get('PASS', 0), fail_rois=counts.get('FAIL', 0),
                           uncertain_rois=counts.get('UNCERTAIN', 0), mobile_roi_count=report['mobile_roi_count'],
                           reason=report['reason'], report=str(dest/'report.json')))
        for row in rows:
            pads, context = row['pads'], row['context'].get('anchors', [])
            item = dict(image=path.name, cohort=cohort, roi_id=row['roi_id'], status=row['status'], reason=row['reason'])
            for k in range(2):
                pad = pads[k] if pads else {}
                anchor = context[k] if context else {}
                for field in ('pad', 'correlation', 'center', 'estimated_center', 'shift_px', 'clearance_px',
                              'center_margin_px', 'context_agreement_px', 'peak_gap', 'cycle_px'):
                    item[f'pad{k+1}_{field}'] = pad.get(field)
                item[f'pad{k+1}_context_correlation'] = anchor.get('correlation')
            details.append(item)
        if i % 10 == 0 or i == len(chosen):
            print(f'{i}/{len(chosen)} {Counter(r["status"] for r in images)}', flush=True)
    save_csv(out/'image_summary.csv', images)
    save_csv(out/'roi_details.csv', details)
    lines = ['# Xác minh độc lập 43 ROI cầu hàn', '',
             'Dùng bộ tìm 4 lỗ, ảnh chuẩn, homography và ROI của nhánh cầu hàn hiện tại. So khớp biên đường mạch quanh '
             'từng đầu cặp theo hai chiều, tách khỏi pad và khoảng trống. Đối chiếu riêng các vành gradient của từng pad '
             'để ước tính tâm, độ dịch, độ tương đồng hình dạng biên, độ rõ của đỉnh khớp và khoảng cách tới mép ROI.',
             '', 'Kiểm tra chiều 0°/180° trên mảng biên. Phép kiểm chứng này giữ nguyên homography. '
             'SIFT 45% chỉ chạy riêng để lấy số so sánh, từ ảnh đã căn chỉnh cùng lần chạy. '
             'Cột kết quả lúc chụp trong CSV có thể đến từ phiên bản cũ.',
             '', 'PASS cần đủ bằng chứng tại cả hai đầu. FAIL dành cho ảnh xoay, vị trí pad có bằng chứng nằm sai vượt '
             'dung sai, thiếu pixel ROI hoặc lỗi homography ở cấp ảnh. UNCERTAIN ghi nhận biên pad yếu, tương quan '
             'mơ hồ, thiếu bằng chứng vùng lân cận hoặc tâm và ngữ cảnh không thống nhất. Tâm pad là ước tính qua '
             'đối sánh vành ảnh và có thể bị ảnh hưởng bởi phản sáng hoặc thay đổi hình dạng mối hàn.',
             '', '| Nhóm | Ảnh | SIFT 45% đạt | 43 ROI PASS | FAIL | UNCERTAIN | Crop gửi MobileNet |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in ('old_105', 'recent_5', 'total'):
        group = [r for r in images if r['cohort'] == name or name == 'total']
        c = Counter(r['status'] for r in group)
        lines.append(f'| {name} | {len(group)} | {sum(r["current_sift_45"] for r in group)} | {c["PASS"]} | {c["FAIL"]} | {c["UNCERTAIN"]} | {sum(r["mobile_roi_count"] for r in group)} |')
    lines += ['', '## Kết quả từng ảnh', '',
              '| Ảnh | SIFT 45% | Kết quả | ROI PASS / FAIL / UNCERTAIN | Crop gửi |',
              '|---|---|---|---:|---:|']
    for r in images:
        suffix = Path(r['report']).relative_to(out).as_posix()
        lines.append(f'| [{r["image"]}]({suffix}) | {r["current_sift_45"]} | {r["status"]} | '
                     f'{r["pass_rois"]} / {r["fail_rois"]} / {r["uncertain_rois"]} | {r["mobile_roi_count"]} |')
    (out/'BAO_CAO_SO_SANH.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
