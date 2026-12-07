"""Offline four-hole alignment experiment using the existing bridge hole detector."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from build_bridge_v2_candidates import ROOT, ROI_FILE, align_by_mounting_holes, mounting_holes
from build_ok_v2_aligned_crops import crop_with_roi


CAMERA = ROOT / 'results/mobilenet_camera_inspection'
CORNERS = ('TL', 'TR', 'BR', 'BL')
IMPORTANT_ROIS = {'ROI_001', 'ROI_006', 'ROI_021', 'ROI_027', 'ROI_028', 'ROI_029',
                  'ROI_031', 'ROI_034', 'ROI_037', 'ROI_043'}
KNOWN_REVERSED = 'PCB_20261116_162814_992638.bmp'


class Rejected(ValueError):
    pass


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(data, mode):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if image is None:
        raise Rejected('Không đọc được ảnh.')
    return image


def save_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f'Không ghi được ảnh {path}')
    with path.open('xb') as f:
        f.write(encoded.tobytes())


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def save_csv(path, rows, fields=None):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def captures():
    folders = sorted(p for p in CAMERA.iterdir() if p.is_dir())
    if len(folders) != 105:
        raise ValueError(f'Dự kiến 105 thư mục lần chụp, tìm thấy {len(folders)}.')
    return folders


def validated_points(points, size):
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points > np.array(size)-1)
            or not cv2.isContourConvex(points.astype(np.float32))
            or cv2.contourArea(points.astype(np.float32), oriented=True) <= 0):
        raise Rejected('Bốn tâm không tạo thành tứ giác lồi đúng chiều hoặc nằm ngoài ảnh.')
    tl, tr, br, bl = points
    if not (tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]):
        raise Rejected('Sai thứ tự bốn góc TL, TR, BR, BL.')


def project(matrix, points):
    xy = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return xy[:, :2]/xy[:, 2:]


def geometry(original, ref, registration, rois, valid):
    source = np.asarray(registration['source_hole_centers_xy'], np.float64)
    target = np.asarray(registration['reference_hole_centers_xy'], np.float64)
    validated_points(source, original.shape[::-1])
    validated_points(target, ref.shape[::-1])
    matrix = np.asarray(registration['source_to_reference_homography'], np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise Rejected('Homography suy biến hoặc không hữu hạn.')
    inverse = np.linalg.inv(matrix)
    roi_vertices = np.concatenate([r['polygon_xy'] for r in rois])
    denominator = np.column_stack((roi_vertices, np.ones(len(roi_vertices)))) @ inverse[2]
    if (np.min(np.abs(denominator)) <= 1e-9 or denominator.min()*denominator.max() <= 0):
        raise Rejected('Homography gấp qua khu vực ROI.')
    mapped = project(matrix, source)
    delta = mapped - target
    radial = np.linalg.norm(delta, axis=1)
    if not np.isfinite(radial).all() or radial.max() > .1:
        raise Rejected('Sai số chiếu bốn điểm neo vượt 0,1 px.')
    holes = [dict(corner=corner, source_xy=s.tolist(), aligned_xy=m.tolist(), reference_xy=t.tolist(),
                  dx_px=float(d[0]), dy_px=float(d[1]), error_px=float(e),
                  fitted_ring_contours=item['fitted_ring_contours'])
             for corner, s, m, t, d, e, item in zip(
                 CORNERS, source, mapped, target, delta, radial, registration['hole_detection'], strict=True)]
    missing = []
    for roi in rois:
        polygon = np.float32(roi['polygon_xy'])
        back = project(inverse, polygon)
        if (not np.isfinite(back).all() or not cv2.isContourConvex(back.astype(np.float32))
                or cv2.contourArea(back.astype(np.float32), oriented=True) <= 0):
            raise Rejected(f'Homography làm sai hình học {roi["id"]}.')
        coverage = crop_with_roi(valid, roi, nearest=True)
        if float(np.mean(coverage == 255)) < .999:
            missing.append(roi['id'])
    return holes, missing


def overlay(ref, aligned, rois, holes):
    red = cv2.Canny(ref, 40, 100) > 0
    green = cv2.Canny(aligned, 40, 100) > 0
    image = cv2.cvtColor((aligned//3), cv2.COLOR_GRAY2BGR)
    image[red, 2] = 255
    image[green, 1] = 255
    for r in rois:
        points = np.rint(r['polygon_xy']).astype(np.int32)
        cv2.polylines(image, [points], True, (240, 210, 30), 3, cv2.LINE_AA)
        cv2.putText(image, r['id'][-3:], tuple(points[0]), 0, .7, (240, 210, 30), 2, cv2.LINE_AA)
    for row in holes:
        point = tuple(np.rint(row['aligned_xy']).astype(int))
        cv2.drawMarker(image, point, (255, 255, 255), cv2.MARKER_CROSS, 31, 3)
        cv2.putText(image, row['corner'], (point[0]+18, point[1]-13), 0, .8, (255, 255, 255), 2)
    return image


def roi_sheet(ref, aligned, rois):
    tiles = []
    for roi in rois:
        points = np.rint(roi['polygon_xy']).astype(np.int32)
        x, y, w, h = cv2.boundingRect(points)
        a, b = max(0, x-32), max(0, y-32)
        c, d = min(ref.shape[1], x+w+32), min(ref.shape[0], y+h+32)
        tile = np.full((152, 322, 3), 235, np.uint8)
        for i, img in enumerate((ref, aligned)):
            patch = cv2.cvtColor(img[b:d, a:c], cv2.COLOR_GRAY2BGR)
            cv2.polylines(patch, [points-[a,b]], True, (50, 220, 245), 2)
            scale = min(152/patch.shape[1], 119/patch.shape[0])
            patch = cv2.resize(patch, None, fx=scale, fy=scale)
            offset = i*160+4
            tile[27:27+patch.shape[0], offset:offset+patch.shape[1]] = patch
        cv2.putText(tile, f'{roi["id"]}   REF / ALIGNED', (7, 20), 0, .5, (15, 15, 15), 1, cv2.LINE_AA)
        tiles.append(tile)
    return cv2.vconcat([cv2.hconcat(tiles[i:i+2]) for i in range(0, len(tiles), 2)])


def process(folder, out, ref, ref_holes, rois):
    old = load(folder/'report.json')
    path = Path(old['source_path']).resolve()
    if path.parent != folder.resolve() or path.suffix.lower() != '.bmp':
        raise ValueError(f'Đường dẫn nguồn không khớp báo cáo: {folder}')
    data = path.read_bytes()
    original = read_bytes(data, cv2.IMREAD_UNCHANGED)
    if original.ndim != 2 or original.dtype != np.uint8 or sha(original.tobytes()) != old['snapshot']['pixel_bytes_sha256']:
        raise ValueError(f'Ảnh nguồn không khớp checksum camera: {path}')
    folder_out = out/'captures'/path.stem
    folder_out.mkdir(parents=True)
    row = dict(image=path.name, capture=folder.name, legacy_success=old['success'], success=False,
               stage='hole_detector', reason='', max_anchor_error_px=None, unsupported_holes='')
    report = dict(source=str(path), source_sha256=sha(data), registration=None, holes=[])
    try:
        aligned, valid, registration = align_by_mounting_holes(original, ref, ref_holes)
        report['registration'] = registration
        row['stage'] = 'geometry'
        holes, missing = geometry(original, ref, registration, rois, valid)
        report.update(holes=holes, missing_roi_pixels=missing)
        row['max_anchor_error_px'] = max(h['error_px'] for h in holes)
        unsupported = [h['corner'] for h in holes if h['fitted_ring_contours'] == 0]
        row['unsupported_holes'] = ','.join(unsupported)
        if unsupported:
            raise Rejected('Tâm Hough thiếu contour vòng xác nhận: '+row['unsupported_holes'])
        if missing:
            raise Rejected('Thiếu ảnh nguồn tại ROI: '+', '.join(missing))
        row.update(success=True, stage='complete')
    except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
        row['reason'] = str(error)
    if report['holes']:
        # Rejected frames with a finite transform retain diagnostic-only images.
        key_rois = [r for r in rois if r['id'] in IMPORTANT_ROIS]
        save_image(folder_out/'aligned.png', aligned)
        save_image(folder_out/'edge_overlay.jpg', overlay(ref, aligned, key_rois, report['holes']))
        save_image(folder_out/'important_rois.jpg', roi_sheet(ref, aligned, key_rois))
    save_json(folder_out/'report.json', {**report, **row, 'orientation_verified': False,
                                        'visual_review': 'pending'})
    return row, report['holes']


def overview(out, rows):
    for name, subset in (('accepted', [r for r in rows if r['success']]),
                         ('rejected', [r for r in rows if not r['success']])):
        tiles = []
        for row in subset:
            folder = out/'captures'/Path(row['image']).stem
            path = folder/'edge_overlay.jpg'
            if path.exists():
                img = read_bytes(path.read_bytes(), cv2.IMREAD_COLOR)
            else:
                source = Path(load(folder/'report.json')['source'])
                img = read_bytes(source.read_bytes(), cv2.IMREAD_COLOR)
            scale = 245/max(img.shape[:2])
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            tile = np.full((286, 257, 3), 237, np.uint8)
            tile[22:22+small.shape[0], 6:6+small.shape[1]] = small
            cv2.putText(tile, row['image'][4:-4], (5, 15), 0, .43, (20,20,20), 1, cv2.LINE_AA)
            tag = 'PRIOR PASS' if row['legacy_success'] else 'PRIOR FAIL'
            if row['image'] == KNOWN_REVERSED:
                tag = 'USER: REVERSED BOARD'
            cv2.putText(tile, tag, (5, 280), 0, .47, (25,40,150), 1, cv2.LINE_AA)
            tiles.append(tile)
        for start in range(0, len(tiles), 20):
            page = tiles[start:start+20]
            page += [np.full_like(page[0], 237)]*((-len(page)) % 5)
            sheet = cv2.vconcat([cv2.hconcat(page[i:i+5]) for i in range(0, len(page), 5)])
            save_image(out/f'{name}_{start//20+1:02}.jpg', sheet)


def main():
    cv2.setNumThreads(4)
    source_folders = captures()
    config = load(ROI_FILE)
    reference = ROOT/config['source_image']
    data = reference.read_bytes()
    if sha(data) != config['source_sha256']:
        raise ValueError('Checksum reference sai.')
    ref = read_bytes(data, cv2.IMREAD_GRAYSCALE)
    ref_holes, ref_details = mounting_holes(ref)
    validated_points(ref_holes, ref.shape[::-1])
    rois = config['rois']
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    out = ROOT/'results'/f'four_holes_only_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True)
    print(out, flush=True)
    save_json(out/'config.json', dict(reference=str(reference), reference_sha256=sha(data),
                                      reference_holes=ref_holes.tolist(), reference_detection=ref_details,
                                      roi_file=str(ROI_FILE), roi_sha256=sha(ROI_FILE.read_bytes()),
                                      important_roi_ids=sorted(IMPORTANT_ROIS), anchor_error_limit_px=.1,
                                      roi_valid_pixel_min=.999, source_count=len(source_folders)))
    rows, holes = [], []
    for i, folder in enumerate(source_folders, 1):
        row, points = process(folder, out, ref, ref_holes, rois)
        rows.append(row)
        for point in points:
            s, a, t = (point[k] for k in ('source_xy', 'aligned_xy', 'reference_xy'))
            holes.append(dict(image=row['image'], success=row['success'], corner=point['corner'],
                              source_x=s[0], source_y=s[1], aligned_x=a[0], aligned_y=a[1],
                              reference_x=t[0], reference_y=t[1], dx_px=point['dx_px'], dy_px=point['dy_px'],
                              error_px=point['error_px'], fitted_ring_contours=point['fitted_ring_contours']))
        if i % 15 == 0 or i == len(source_folders):
            print(f'{i}/{len(source_folders)} | accepted={sum(r["success"] for r in rows)}', flush=True)
    save_csv(out/'summary.csv', rows)
    save_csv(out/'hole_coordinates.csv', holes)
    overview(out, rows)
    print('failures', Counter(r['reason'] if not r['unsupported_holes'] else 'unconfirmed_ring'
                              for r in rows if not r['success']))
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
