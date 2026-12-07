"""Compose the results of one capture in original camera coordinates."""
import cv2
import numpy as np


def compose(source, bridge_rois, bridge, scratch, solder):
    image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Không đọc được ảnh gốc để tổng hợp.')

    def draw(label, points, color, closed):
        xy = np.rint(points).astype(np.int32)
        cv2.polylines(image, [xy], closed, color, 6, cv2.LINE_AA)
        x, y = xy[0]
        position = (max(0, int(x)), max(36, int(y)-8))
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 1, (15, 15, 15), 6, cv2.LINE_AA)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

    bridge_ratio = solder_ratio = scratch_ratio = None
    blocked = 0
    if bridge.get('success'):
        polygons = {r['id']: r['polygon_xy'] for r in bridge_rois}
        inverse = np.linalg.inv(bridge['registration']['source_to_reference_homography'])
        rows = bridge['predictions']
        flagged = [r for r in rows if r['label'] == 'BRIDGE']
        for row in flagged:
            roi = row['roi_id']
            points = cv2.perspectiveTransform(np.float32(polygons[roi])[None], inverse)[0]
            draw('B'+roi[-3:], points, (0, 0, 255), True)
        bridge_ratio = (len(flagged), len(rows))
    if scratch.get('success'):
        candidates = scratch['candidates']
        for row in candidates:
            draw(row['id'], row['polyline_original'], (255, 0, 255), False)
        scratch_ratio = (len(candidates), 1)
    if solder.get('success'):
        polygons = {r['id']: r['polygon_xy'] for r in solder['roi_geometry']}
        rows = solder['predictions']
        flagged = [r for r in rows if r['status'] == 'INSUFFICIENT_SOLDER']
        for row in flagged:
            roi = row['roi_id']
            draw('T'+roi[-3:], polygons[roi], (255, 220, 0), True)
        blocked = sum(r['status'] == 'NOT_ASSESSED_BRIDGE' for r in rows)
        if solder['checked']:
            solder_ratio = (len(flagged), solder['checked'])
    ratios = dict(bridge=bridge_ratio, solder=solder_ratio, scratch=scratch_ratio)
    if any(r is not None and r[0] for r in ratios.values()):
        verdict = 'NG'
    elif all(r is not None for r in ratios.values()):
        verdict = 'OK'
    else:
        verdict = None
    return image, dict(ratios=ratios, solder_skipped=blocked, verdict=verdict)


def ratio_text(ratio):
    if ratio is None:
        return 'Chưa có kết quả'
    errors, total = ratio
    return f'{errors}/{total} × 100% = {100 * errors / total:.2f}%'
