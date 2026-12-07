"""Project the eight hand-drawn boundaries onto verified camera originals."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from annotate_pcb_traces import load_session


ROOT = Path(__file__).resolve().parents[2]
CAMERA = ROOT/'results/mobilenet_camera_inspection'
OUTPUT = ROOT/'datasets/pcb_scratch_v1/trace_batch_annotations/nov10_to_nov24'
FIRST = 'PCB_20261110_175138_055691.bmp'
LAST = 'PCB_20261124_200729_354490.bmp'
TEMPLATE = ROOT/'datasets/pcb_scratch_v1/trace_annotations/trace_20261130_151046_638ad269/annotation.json'
PREVIOUS = ROOT/'results/pcb_trace_region_review_20261130_152556_128273_bdfaff6a/region_labels.json'
CLEAN = ROOT/'results/pcb_trace_transfer_20261130_161808_162522_cd09e6e8/confirmed_region_labels.json'
SCRATCHES = ROOT/'datasets/pcb_scratch_v1/region_scratch_annotations/trace_20261130_151046_638ad269/scratches.json'
APPROVED = ROOT/'results/pcb_trace_transfer_20261130_161316_161192_c4294a48'
REGIONS = tuple(f'{i:03}' for i in range(1, 9))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def camera_frame(path):
    report = load(path.parent/'report.json')
    raw = path.read_bytes()
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    snap = report['snapshot']
    if (gray is None or gray.ndim != 2 or gray.dtype != np.uint8 or
            gray.shape != (snap['height'], snap['width']) or
            Path(report['source_path']).resolve() != path.resolve() or
            sha(gray.tobytes()) != snap['pixel_bytes_sha256']):
        raise ValueError(f'Ảnh BMP không khớp bản ghi camera: {path.name}')
    return gray, sha(raw), report


def project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64)[None], matrix)[0]


def anchors(report):
    points = np.asarray(report['registration']['source_hole_centers_xy'], dtype=np.float32)
    if (points.shape != (4, 2) or not np.isfinite(points).all() or
            cv2.contourArea(points, oriented=True) <= 0 or not cv2.isContourConvex(points)):
        raise ValueError('Không đủ bốn tâm lỗ theo đúng thứ tự.')
    return points


def gradients(image):
    smooth = cv2.GaussianBlur(image, (5, 5), 1.2)
    return np.clip(cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
                                cv2.Sobel(smooth, cv2.CV_32F, 0, 1)), 0, 180)


def alignment(reference, target, source_holes, target_holes=None, *, initial_homography=None):
    seed = (cv2.getPerspectiveTransform(source_holes, target_holes)
            if initial_homography is None else np.asarray(initial_homography, dtype=np.float64))
    if not np.isfinite(seed).all() or abs(np.linalg.det(seed)) < 1e-12:
        raise ValueError('Phép chiếu khởi tạo không hợp lệ.')
    half = np.diag([.5, .5, 1.])
    a = gradients(cv2.resize(reference, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    b = cv2.resize(target, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    b = gradients(cv2.warpPerspective(b, half@np.linalg.inv(seed)@np.linalg.inv(half), a.shape[::-1]))
    lo = np.maximum(57, np.ceil(source_holes.min(0)*.5).astype(int)+30)
    hi = np.minimum(np.array(a.shape[::-1])-57, np.floor(source_holes.max(0)*.5).astype(int)-30)
    src, dst, held = [], [], []
    radius, search = 26, 30
    for j, y in enumerate(range(lo[1], hi[1], 31)):
        for i, x in enumerate(range(lo[0], hi[0], 31)):
            patch = a[y-radius:y+radius+1, x-radius:x+radius+1]
            if patch.std() < 13:
                continue
            d = radius+search
            window = b[y-d:y+d+1, x-d:x+d+1]
            scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (u, v) = cv2.minMaxLoc(scores)
            scores[max(0, v-4):v+5, max(0, u-4):u+5] = -1
            if peak < .55 or peak - scores.max() < .09:
                continue
            src.append((2*x, 2*y))
            dst.append((2*(x+u-search), 2*(y+v-search)))
            held.append((i+j) % 3 == 0)
    subset = np.asarray(held, dtype=bool)
    diagnostic = dict(method='hole_seed_gradient_patches' if initial_homography is None else 'sift_seed_gradient_patches',
                      matches=len(src), passed=False)
    if subset.sum() < 8 or (~subset).sum() < 12:
        return seed, diagnostic
    src = np.asarray(src)
    dst = project(dst, seed)
    matrix, inliers = cv2.findHomography(src[~subset].astype(float), dst[~subset], cv2.RANSAC, 5,
                                        confidence=.999, maxIters=4000)
    if matrix is None or inliers.sum() < 12 or not np.isfinite(matrix).all():
        return seed, diagnostic
    errors = np.linalg.norm(project(src[subset], matrix)-dst[subset], axis=1)
    close = errors <= 8
    quadrant = src[subset][close] >= source_holes.mean(0)
    counts = [int(np.sum((quadrant[:, 0] == x) & (quadrant[:, 1] == y)))
              for y in (False, True) for x in (False, True)]
    diagnostic.update(method='gradient_patch_ransac', held_count=len(errors), within_8px=int(close.sum()),
                      median_px=float(np.median(errors)), quadrant_counts=counts,
                      passed=bool(close.sum() >= 20 and close.mean() >= .65 and min(counts) >= 3
                                  and np.median(errors) <= 5))
    return matrix, diagnostic


def validate_regions(regions, width, height):
    if set(regions) != set(REGIONS):
        raise ValueError('Thiếu một hoặc nhiều biên mạch.')
    for number, row in regions.items():
        p = np.asarray(row['points'], dtype=np.float32)
        if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all()
                or (p < 0).any() or (p > [width-1, height-1]).any() or cv2.contourArea(p) < 20):
            raise ValueError(f'Biên vùng {number} bị gấp, rỗng hoặc ra ngoài ảnh.')


def inventory():
    files = sorted((p for p in CAMERA.glob('*/PCB_*.bmp') if FIRST <= p.name <= LAST),
                   key=lambda p: p.name)
    names = [p.name for p in files]
    if not names or names[0] != FIRST or names[-1] != LAST or len(set(names)) != len(names):
        raise ValueError('Thiếu ảnh đầu/cuối hoặc trùng tên ảnh trong khoảng.')
    return files


def build_manifest(destination):
    files = inventory()
    name, data, ref, traces = load_session(TEMPLATE)
    source = next(p for p in files if p.name == name)
    _, source_sha, report = camera_frame(source)
    if (source_sha != sha(data) or len(traces) != 8 or not all(t['confirmed'] for t in traces)):
        raise ValueError('Mẫu 8 vùng mạch không hợp lệ.')
    source_holes = anchors(report)
    old, clean, lines = load(PREVIOUS), load(CLEAN), load(SCRATCHES)
    if (old['source_image_sha256'] != source_sha or lines['image_sha256'] != source_sha
            or old['source_annotation_sha256'] != sha(TEMPLATE.read_bytes())
            or lines['region_labels_sha256'] != sha(PREVIOUS.read_bytes())):
        raise ValueError('Nhãn hôm qua không khớp ảnh mẫu.')
    if ({r['region_number'] for r in old['regions']} != set(REGIONS) or
            {r['region'] for r in clean['regions']} != set(REGIONS) or
            any(r['label'] != 'NO_SCRATCH' for r in clean['regions']) or
            any(r['label'] not in ('OK', 'SCRATCH') or
                (r['label'] == 'SCRATCH' and not lines['scratches'].get(r['region_number']))
                for r in old['regions'])):
        raise ValueError('Nhãn hôm qua chưa đủ 8 vùng hoặc thiếu nét xước.')
    reviewed, transfer = load(APPROVED/'geometry_review.json'), load(APPROVED/'transfer.json')
    rows, skipped = [], []
    for path in files:
        row = dict(filename=path.name, path=str(path), regions={})
        try:
            image, digest, report = camera_frame(path)
            row.update(sha256=digest, width=image.shape[1], height=image.shape[0])
            if path == source or (path.name == Path(clean['source_image']).name and digest == clean['source_image_sha256']):
                skipped.append(dict(filename=path.name, reason='ALL_8_PREVIOUSLY_LABELED',
                                    labels=str(PREVIOUS if path == source else CLEAN)))
                continue
            approved = (Path(reviewed['target']).resolve() == path.resolve()
                        and Path(transfer['target']).resolve() == path.resolve()
                        and reviewed['source_sha256'] == digest
                        and reviewed['visual_geometry_status'] == 'USER_APPROVED'
                        and set(reviewed['approved_region_numbers']) == set(REGIONS))
            if approved:
                matrix = np.asarray(transfer['H_source_to_target'])
                diagnostic = dict(method='previous_user_review', passed=True)
            else:
                matrix, diagnostic = alignment(ref, image, source_holes, anchors(report))
            regions = {n: dict(trace_id=t['id'], points=project(t['points'], matrix).tolist())
                       for n, t in zip(REGIONS, traces, strict=True)}
            validate_regions(regions, row['width'], row['height'])
            row.update(regions=regions, alignment=diagnostic, geometry_preapproved=approved)
        except (OSError, ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
            row['error'] = str(error)
        rows.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as handle:
        json.dump(dict(schema='pcb_trace_batch_manifest_v1', template=str(TEMPLATE),
                       template_sha256=sha(TEMPLATE.read_bytes()), images=rows, skipped=skipped),
                  handle, ensure_ascii=False, indent=2)
    return rows, skipped
