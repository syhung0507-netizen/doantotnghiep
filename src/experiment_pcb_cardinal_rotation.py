"""Offline cardinal rotation and 25-ROI repeatability check on camera BMPs."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from bridge_alignment_4holes_4pads import frame
from experiment_pcb_direct_sift import LIMITS, points
from pcb_insufficient_solder_camera_inspection import CONFIG, CONFIG_SHA
from pcb_mobilenet_inspection import PcbMobileNetInspector
from pcb_sift_reference_experiment import (
    APPROVED_ROI_SHA, ROOT, ROI_FILE, Features, load, mapped_rois, match_image,
    overlay, reference_assets, register, save_csv, save_image, save_json, sha,
    sift_tools, verify_missing_bridge_pads, verify_roi_geometry,
)


ANGLES = (0, 90, 180, 270)
MAX_ROI_DISAGREEMENT = 20.  # Existing multi-reference geometric consistency check.
ORIENTATION_ONLY = {'Đã xác nhận PCB xoay 180 độ.', 'Hướng PCB ngoài phạm vi kiểm tra.'}
CAMERA = ROOT/'results/sift_new_reference_gui_experiment'
DEFAULT_STEMS = ('PCB_20261201_224025_784080', 'PCB_20261201_223956_809686',
                 'PCB_20261201_224118_061892', 'PCB_20261116_162814_992638')


def rotate(image, angle):
    h, w = image.shape
    if angle == 0:
        return image, np.eye(3)
    code, rows = {
        90: (cv2.ROTATE_90_CLOCKWISE, [[0, -1, h-1], [1, 0, 0]]),
        180: (cv2.ROTATE_180, [[-1, 0, w-1], [0, -1, h-1]]),
        270: (cv2.ROTATE_90_COUNTERCLOCKWISE, [[0, 1, 0], [-1, 0, w-1]]),
    }[angle]
    return cv2.rotate(image, code), np.float64([*rows, [0, 0, 1]])


def orientation(report):
    if report['status'] != 'PASS' and report['reason'] not in ORIENTATION_ONLY:
        return None, None
    p = np.float64(report['source_pcb_polygon'])
    x = (p[1]+p[2]-p[0]-p[3])/2
    y = (p[2]+p[3]-p[0]-p[1])/2
    x_angle = np.degrees(np.arctan2(x[1], x[0]))
    y_angle = np.degrees(np.arctan2(y[1], y[0]))-90
    distance = lambda measured, cardinal: abs((measured-cardinal+180) % 360-180)
    # Reuse the existing upright angular tolerance on both board axes.
    candidates = [v for v in ANGLES if max(distance(x_angle, v), distance(y_angle, v)) <= 35]
    return (candidates[0] if len(candidates) == 1 else None), [float(x_angle), float(y_angle)]


def normalize_capture(image, direct, direct_H, centers, match_upright):
    """Recognize a cardinal angle and independently check the corrected warp."""
    angle, axes = orientation(direct)
    result = dict(detected_clockwise=angle, correction_clockwise=None, axes_deg=axes,
                  direct_sift=direct, status='FAIL', reason=None)
    if angle is None:
        result['reason'] = 'Không xác định được hướng PCB: '+direct['reason']
        return result, None, None, None
    correction = (-angle) % 360
    normalized, rotation = rotate(image, correction)
    upright, H = match_upright(normalized) if correction else (direct, direct_H)
    result.update(correction_clockwise=correction, upright_sift=upright)
    if upright['status'] != 'PASS':
        result['reason'] = 'SIFT sau khi đưa PCB về 0° chưa đạt: '+upright['reason']
        return result, normalized, None, None
    composed = H @ rotation
    errors = np.linalg.norm(points(composed @ np.linalg.inv(direct_H), centers)-centers, axis=1)
    maximum = float(errors.max())
    result.update(max_roi_disagreement_px=maximum, roi_displacements_px=errors.tolist())
    if maximum > MAX_ROI_DISAGREEMENT:
        result['reason'] = f'Hai phép căn chỉnh lệch {maximum:.2f} px tại tâm ROI (giới hạn 20 px).'
        return result, normalized, None, None
    result['status'] = 'PASS'
    return result, normalized, H, composed


def camera_paths():
    out = []
    for stem in DEFAULT_STEMS:
        paths = [p for root in (CAMERA, ROOT/'results/mobilenet_camera_inspection')
                 for p in root.glob(f'*/{stem}.bmp')]
        if len(paths) != 1:
            raise ValueError(f'Cần đúng một BMP camera cho {stem}.')
        out.append(paths[0])
    return out


def view(image, rois, title, tentative):
    marked = overlay(image, rois, title, tentative)
    scale = min(1., 1550/max(marked.shape[:2]))
    return cv2.resize(marked, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def inspect(path, out, ref, active, preview, old_to_ref, transfer, inspector, detector, clahe):
    image, digest = frame(path)
    snapshot = load(path.parent/'report.json')['snapshot']
    out.mkdir()
    centers = points(old_to_ref, [r['center_xy'] for r in active])
    registrations = {}
    rows, projections = [], []

    def match(pixels):
        query = Features(pixels, 2000, detector, clahe)
        return query, *register(query, ref)

    for added in ANGLES:
        raw, rotation = rotate(image, added)
        query, direct, H, matches, mask = match(raw)
        angle, axes = orientation(direct)
        folder = out/f'rotation_{added:03}'
        folder.mkdir()
        save_image(folder/'matching.jpg', match_image(query, ref, matches, mask))
        status, reason = 'REJECTED', direct['reason']
        upright = geometry = corrections = final_matrix = None
        if angle is not None:
            correction = (-angle) % 360
            normalized, normalizer = rotate(raw, correction)
            net = (added+correction) % 360
            if net not in registrations:
                trial = (query, direct, H, matches, mask) if correction == 0 else match(normalized)
                registrations[net] = trial[1], trial[2]
            upright, normalized_H = registrations[net]
            if upright['status'] == 'PASS':
                trial_H = normalized_H @ normalizer
                # Compare the direct fit and the upright fit in the same reference pixels.
                corrections = np.linalg.norm(points(trial_H @ np.linalg.inv(H), centers)-centers, axis=1)
                if corrections.max() > MAX_ROI_DISAGREEMENT:
                    reason = 'Hai phép căn chỉnh lệch quá 20 px tại tâm ROI.'
                else:
                    try:
                        mapped = mapped_rois(preview, np.linalg.inv(trial_H), raw.shape)
                        source_to_old = np.linalg.solve(old_to_ref, trial_H @ rotation)
                        geometry = verify_roi_geometry(image, source_to_old, transfer, inspector, active)
                        verify_missing_bridge_pads(path, source_to_old, geometry, dict(
                            snapshot=snapshot, sift_status='PASS', source_to_reference=trial_H @ rotation),
                            active, inspector)
                        status = 'PASS' if geometry['passed'] else 'UNCERTAIN'
                        reason = geometry.get('reason') or 'Đạt kiểm chứng 25 ROI.'
                        final_matrix = trial_H
                        aligned = cv2.warpPerspective(raw, trial_H, ref.image.shape[::-1])
                        save_image(folder/'aligned.jpg', aligned)
                        save_image(folder/'roi_overlay.jpg', view(aligned, preview, f'25 ROI - {status}', status!='PASS'))
                        save_image(folder/'camera_overlay.jpg', view(raw, mapped, f'25 ROI - {status}', status!='PASS'))
                    except (ValueError, KeyError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                        status, reason = 'UNCERTAIN', str(exc)
            else:
                reason = 'SIFT sau khi xoay về hướng chuẩn: '+upright['reason']
        save_json(folder/'report.json', dict(applied_clockwise=added, detected_clockwise=angle, axes_deg=axes,
            direct=direct, upright=upright, geometry=geometry, status=status, reason=reason,
            homography_to_reference=final_matrix.tolist() if final_matrix is not None else None))
        rows.append(dict(image=path.name, applied_clockwise=added, detected_clockwise=angle, status=status,
            reason=reason, direct_status=direct['status'], inliers=direct['inliers'],
            inlier_ratio=direct['inlier_ratio'], reprojection_median_px=direct['median_px'],
            reprojection_p90_px=direct['p90_px'], upright_inliers=upright['inliers'] if upright else None,
            max_roi_disagreement_px=float(corrections.max()) if corrections is not None else None))
        projections.append((rotation, final_matrix, corrections))

    roi_rows = []
    base_H = projections[0][1]
    for row, (rotation, matrix, corrections) in zip(rows, projections, strict=True):
        comparable = row['status']=='PASS' and rows[0]['status']=='PASS'
        displacement = (np.linalg.norm(points(matrix @ rotation @ np.linalg.inv(base_H), centers)-centers, axis=1)
                        if comparable else None)
        for i, roi in enumerate(active):
            roi_rows.append(dict(image=path.name, applied_clockwise=row['applied_clockwise'], roi_id=roi['id'],
                status=row['status'], direct_vs_upright_px=float(corrections[i]) if corrections is not None else None,
                delta_vs_unrotated_px=float(displacement[i]) if displacement is not None else None))
    save_csv(out/'image_results.csv', rows)
    save_csv(out/'roi_displacements.csv', roi_rows)
    return rows, roi_rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='*', type=Path, help='Camera BMP files with report.json next to each BMP')
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.images or camera_paths())]
    if len({p.stem for p in paths}) != len(paths):
        parser.error('Tên ảnh BMP phải duy nhất.')
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    ref_path, ref, active, preview, old_to_ref, transfer, _ = reference_assets()
    if preview is None or sha(ROI_FILE.read_bytes()) != APPROVED_ROI_SHA or sha(CONFIG.read_bytes()) != CONFIG_SHA:
        raise ValueError('Cấu hình reference hoặc ROI không hợp lệ.')
    inspector = PcbMobileNetInspector(predictor=object(), scope='same_row_or_column')
    inspector.solder_inspector = SimpleNamespace(config=load(CONFIG))
    detector, clahe = sift_tools()
    out = ROOT/'results'/f'pcb_cardinal_rotation_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir()
    print(out, flush=True)
    rows, roi_rows, sources = [], [], []
    for path in paths:
        result, displacement, digest = inspect(path, out/path.stem, ref, active, preview, old_to_ref,
                                               transfer, inspector, detector, clahe)
        rows.extend(result)
        roi_rows.extend(displacement)
        sources.append(dict(path=str(path), sha256=digest))
        print(path.name, [(r['applied_clockwise'],r['detected_clockwise'],r['status']) for r in result], flush=True)
    save_csv(out/'image_results.csv', rows)
    save_csv(out/'roi_displacements.csv', roi_rows)
    save_json(out/'config.json', dict(reference=str(ref_path), reference_sha256=sha(ref_path.read_bytes()),
        sources=sources, sift_limits=LIMITS, roi_ids=[r['id'] for r in active],
        roi_sha256=APPROVED_ROI_SHA, camera_rotation_clockwise=list(ANGLES),
        max_roi_disagreement_px=MAX_ROI_DISAGREEMENT))
    counts = Counter((r['applied_clockwise'],r['status']) for r in rows)
    values = [r['delta_vs_unrotated_px'] for r in roi_rows if r['delta_vs_unrotated_px'] is not None
              and r['applied_clockwise'] != 0]
    lines = ['# Căn chỉnh PCB xoay theo bốn hướng', '',
        'Dùng reference của chế độ SIFT trong GUI. Xoay BMP theo chiều kim đồng hồ, giữ nguyên pixel. '
        'Đo hướng bằng hai trục từ homography. Chỉ chấp nhận hướng duy nhất khi bằng chứng SIFT đạt, '
        'lượt đưa về chiều chuẩn cũng PASS, hai phép chiếu nhất quán và kiểm tra 25 ROI hiện tại đạt.',
        '', '| Góc xoay thêm | PASS | UNCERTAIN | REJECTED |', '|---|---:|---:|---:|']
    lines.extend(f'| {a}° | {counts[a,"PASS"]} | {counts[a,"UNCERTAIN"]} | {counts[a,"REJECTED"]} |' for a in ANGLES)
    if values:
        lines += ['', f'Độ chênh tâm ROI so với ảnh chưa xoay thêm trên các cặp PASS có median '
                  f'{np.median(values):.3f} px, lớn nhất {max(values):.3f} px trong hệ tọa độ reference.']
    lines += ['', 'Sai số reprojection SIFT tính ở ảnh reference thu về 1100 px mỗi cạnh. Chênh lệch ROI tính '
              'ở kích thước reference gốc. Thử nghiệm bằng ảnh xoay số đo độ nhất quán phép chiếu. '
              'Các tâm pad thực tế chưa được đánh dấu để đo sai số tuyệt đối.',
              '', '[CSV theo ảnh](image_results.csv) · [CSV theo ROI](roi_displacements.csv) · [Cấu hình](config.json)']
    (out/'BAO_CAO_XOAY_PCB.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
