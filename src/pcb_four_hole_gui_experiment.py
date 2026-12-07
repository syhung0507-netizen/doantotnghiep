"""Run the offline four-hole ROI checks on one camera snapshot."""
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np

from experiment_align_pcb_four_holes import (
    IMPORTANT_ROIS, ROI_FILE, ROOT, align_by_mounting_holes, geometry, load,
    mounting_holes, read_bytes, roi_sheet, save_image, save_json, sha, validated_points,
)
from experiment_verify_four_hole_rois import assess_orientation, evaluate_rois, prepare_patches, render


@lru_cache(maxsize=1)
def reference_assets():
    doc = load(ROI_FILE)
    data = (ROOT/doc['source_image']).read_bytes()
    if sha(data) != doc['source_sha256']:
        raise ValueError('Checksum ảnh chuẩn không khớp.')
    reference = read_bytes(data, cv2.IMREAD_GRAYSCALE)
    centers, rings = mounting_holes(reference)
    validated_points(centers, reference.shape[::-1])
    if any(not ring['fitted_ring_contours'] for ring in rings):
        raise ValueError('Ảnh chuẩn có tâm lỗ chưa được contour xác nhận.')
    pads = {pad['id']: pad for pad in doc['pads']}
    rois = doc['rois']
    priority = [r for r in rois if r['id'] in IMPORTANT_ROIS]
    if len(rois) != 43 or len(priority) != 10:
        raise ValueError('Danh sách ROI của thí nghiệm không khớp.')
    patches, center = prepare_patches(reference, pads, centers, priority)
    if not patches:
        raise ValueError('Không tạo được vùng đối chiếu trên ảnh chuẩn.')
    return reference, centers, pads, rois, priority, patches, center


def inspect_capture(source, folder, snapshot, progress):
    source, folder = Path(source), Path(folder)
    folder.mkdir(exist_ok=False)
    report = dict(mode='four_hole_roi_experiment', source_path=str(source), snapshot=snapshot,
                  status='FAIL', roi_results=[], orientation=None, preview_space='source')
    preview = None
    stage = 'source'
    try:
        raw = source.read_bytes()
        image = read_bytes(raw, cv2.IMREAD_UNCHANGED)
        if (image.dtype != np.uint8 or image.shape != (snapshot['height'], snapshot['width'])
                or sha(image.tobytes()) != snapshot['pixel_bytes_sha256']):
            raise ValueError('Ảnh BMP không khớp frame Mono8 đã lưu.')
        report['source_sha256'] = sha(raw)
        preview = cv2.resize(image, (1320, round(image.shape[0]*1320/image.shape[1])),
                             interpolation=cv2.INTER_AREA)
        stage = 'alignment'
        progress('Thử nghiệm đang căn chỉnh theo 4 lỗ vít…')
        ref, centers, pads, rois, priority, patches, center = reference_assets()
        aligned, valid, registration = align_by_mounting_holes(image, ref, centers)
        holes, missing = geometry(image, ref, registration, rois, valid)
        report.update(registration=registration, holes=holes, missing_roi_pixels=missing)
        save_image(folder/'aligned.png', aligned)
        unsupported = [r['corner'] for r in holes if not r['fitted_ring_contours']]
        if unsupported:
            raise ValueError('Thiếu contour vòng xác nhận tâm lỗ '+', '.join(unsupported)+'.')
        if missing:
            raise ValueError('Thiếu pixel nguồn tại '+', '.join(missing)+'.')
        stage = 'roi_verification'
        progress('Đang đối chiếu chiều đặt PCB và 10 ROI…')
        orientation, upright, rotated, matches = assess_orientation(aligned, patches, center)
        results = evaluate_rois(priority, pads, matches, orientation)
        statuses = [row['status'] for row in results]
        status = 'FAIL' if 'FAIL' in statuses else 'UNCERTAIN' if 'UNCERTAIN' in statuses else 'PASS'
        preview = render(aligned, priority, results)
        report['preview_space'] = 'aligned'
        save_image(folder/'roi_overlay.jpg', preview)
        save_image(folder/'reference_vs_aligned.jpg', roi_sheet(ref, aligned, priority))
        report.update(status=status, orientation=orientation, upright=upright, rotated=rotated,
                      roi_results=results)
        stage = 'complete'
    except (ValueError, KeyError, OSError, cv2.error, np.linalg.LinAlgError) as error:
        report['error'] = str(error)
        if stage not in ('source', 'alignment'):
            report['status'] = 'UNCERTAIN'
    report['stage'] = stage
    save_json(folder/'report.json', report)
    return dict(report=report, preview_image=preview, output_dir=str(folder))


def inspect_with_scratch(source, folder, snapshot, progress):
    result = inspect_capture(source, folder/'alignment', snapshot, progress)
    branch = str(Path(__file__).with_name('pcb_scratch_experiment'))
    if branch not in sys.path:
        sys.path.append(branch)
    try:
        from efficientnet_camera_preview import inspect_scratch
        scratch = inspect_scratch(source, snapshot, result['report'], folder/'scratch_efficientnet', progress)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        scratch = dict(model='EfficientNet-B0', success=False, evaluated=0, results=[], error=str(error))
    result['scratch'] = scratch
    preview = result['preview_image']
    if scratch['success'] and preview is not None:
        report = result['report']
        if report['preview_space'] == 'aligned':
            transform = np.array(report['registration']['source_to_reference_homography'])
            height, width = reference_assets()[0].shape
        else:
            transform = None
            width, height = snapshot['width'], snapshot['height']
        if preview.ndim == 2:
            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        else:
            preview = preview.copy()
        scale = np.array([preview.shape[1]/width, preview.shape[0]/height])
        for row in scratch['results']:
            if row['prediction'] != 'SCRATCH':
                continue
            points = np.array(scratch['geometry'][row['region']]['points'], np.float64)
            if transform is not None:
                points = cv2.perspectiveTransform(points[None], transform)[0]
            points = np.rint(points*scale).astype(np.int32)
            cv2.polylines(preview, [points], True, (255, 0, 255), 2, cv2.LINE_AA)
            point = tuple(points[0]+[4, 18])
            cv2.putText(preview, 'S'+row['region'], point, 0, .55, (10, 10, 10), 4, cv2.LINE_AA)
            cv2.putText(preview, 'S'+row['region'], point, 0, .55, (255, 0, 255), 1, cv2.LINE_AA)
        result['preview_image'] = preview
        save_image(folder/'combined_overlay.jpg', preview)
    save_json(folder/'experiment_report.json', dict(alignment=result['report'], scratch=scratch))
    result['output_dir'] = str(folder)
    return result
