"""Inspect the 32 individual solder joints from a saved camera snapshot."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from insufficient_solder_new_data import projected_rois
from pcb_bridge_hole_alignment import mounting_holes
from pcb_mobilenet_inspection import BRIDGE_SCOPE_IDS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'datasets/pcb_insufficient_solder_new_board_v1/roi_configs/roi_config_20261118_012022_813415_79e7c931/rois.json'
CHECKPOINT = ROOT / 'results/pcb_insufficient_solder_new_board_v1/group_kfold_whole_roi_20261124_181445_458400_be83ec6c/fold_02_test_PCB_B/final_model.pt'
IMAGENET = ROOT / 'results/pcb_insufficient_solder_new_board_v1/group_kfold_3pcb_20261124_164226_706063_2cf29e52/mobilenet_v3_small-047dcff4.pth'
BRIDGE_SHA = 'e64f7c2f6413e1c6ebc536d0809ac5f2d0aed3c61b3431b4f6c866407c2ea987'
CONFIG_SHA = '89c4c2b2f38e3dfb110d07f7bbb7b36bdc5dbb6b9f17921c9081e0f16dcc3f4d'
LABELS = {'OK': 0, 'INSUFFICIENT_SOLDER': 1}
BLOCKED = 'NOT_ASSESSED_BRIDGE'

# Match pad centers across the two fixed templates. A1/A2 have no individual
# solder ROI in this template. The two top individual joints have no bridge pair.
PAD_TO_JOINT = {
    **{f'U{i:02}': i + 9 for i in range(1, 8)},
    **{f'L{i:02}': i + 16 for i in range(1, 9)},
    **{f'CTRL{i}': i + 25 for i in range(1, 7)},
    'OUT_L1': 5, 'OUT_L2': 6, 'OUT_R1': 3, 'OUT_R2': 4,
    'CTRL_AUX1': 25, 'CTRL_AUX2': 32, 'PWR1': 7, 'PWR2': 8, 'PWR3': 9,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_gray(path):
    data = Path(path).read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError('Cần ảnh camera Mono8.')
    return image, digest(data)


def bridge_exclusions(report, bridge_doc, projected):
    if not report or not report.get('success'):
        return {}, 'BRIDGE_UNAVAILABLE', []
    rows = report['predictions']
    pairs = {r['id']: r['pad_ids'] for r in bridge_doc['rois']}
    scope = report.get('inspection_scope', 'all_pairs')
    expected = BRIDGE_SCOPE_IDS.get(scope)
    if expected is None:
        raise ValueError('Phạm vi cầu hàn không được hỗ trợ.')
    if (report.get('roi_sha256') != BRIDGE_SHA or not expected <= pairs.keys()
            or set(report.get('active_roi_ids', expected)) != expected
            or report.get('executed_roi_count') != len(expected)
            or len(rows) != len(expected) or {r['roi_id'] for r in rows} != expected
            or any(r['label'] not in ('OK', 'BRIDGE') for r in rows)):
        raise ValueError('Danh sách cặp cầu hàn không khớp cấu hình ánh xạ.')
    pads = {r['id']: r['center_xy'] for r in bridge_doc['pads']}
    ids = list(PAD_TO_JOINT)
    matrix = np.linalg.inv(np.asarray(report['registration']['source_to_reference_homography']))
    points = cv2.perspectiveTransform(np.float32([pads[k] for k in ids])[None], matrix)[0]
    polygons = {r['id']: np.float32(r['polygon_xy']) for r in projected}
    for pad, point in zip(ids, points, strict=True):
        roi = f'ROI_{PAD_TO_JOINT[pad]:03}'
        # Confirm the expected joint polygon contains this bridge pad center on this frame.
        if cv2.pointPolygonTest(polygons[roi], tuple(point), False) < 0:
            raise ValueError(f'Hai phép căn chỉnh không khớp ở chân {pad} / {roi}.')
    excluded, unmapped = {}, []
    for row in rows:
        if row['label'] != 'BRIDGE':
            continue
        for pad in pairs[row['roi_id']]:
            if pad in PAD_TO_JOINT:
                roi = f'ROI_{PAD_TO_JOINT[pad]:03}'
                excluded.setdefault(roi, []).append(row['roi_id'])
            else:
                unmapped.append(dict(pad_id=pad, bridge_roi=row['roi_id']))
    return excluded, 'VERIFIED_PAD_MAPPING', unmapped


class InsufficientSolderCameraInspector:
    def __init__(self, bridge_roi_file, checkpoint=CHECKPOINT):
        # Training scripts in this project use sibling imports.
        branch = str(Path(__file__).with_name('insufficient_solder_experiment'))
        if branch not in sys.path:
            sys.path.append(branch)
        from train_group_kfold_whole_roi import ALL_FEATURES, WholeROIMobileNet, extract
        from train_group_kfold_opencv import FusionCrops

        raw = CONFIG.read_bytes()
        bridge_raw = Path(bridge_roi_file).read_bytes()
        if digest(raw) != CONFIG_SHA or digest(bridge_raw) != BRIDGE_SHA:
            raise ValueError('Bộ ROI đã thay đổi. Cần kiểm tra lại ánh xạ chân hàn.')
        self.config = json.loads(raw)
        self.bridge_doc = json.loads(bridge_raw)
        if sorted(r['id'] for r in self.config['rois']) != [f'ROI_{n:03}' for n in range(1, 33)]:
            raise ValueError('Cần đúng 32 ROI thiếu thiếc.')
        reference, sha = read_gray(self.config['reference_path'])
        if sha != self.config['reference_sha256']:
            raise ValueError('Checksum ảnh chuẩn thiếu thiếc không khớp.')
        self.reference_holes, _ = mounting_holes(reference)
        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha = digest(self.checkpoint.read_bytes())
        saved = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        fold = saved['fold_config']
        if saved['class_to_idx'] != LABELS or tuple(fold['run_config']['feature_order']) != ALL_FEATURES:
            raise ValueError('Checkpoint thiếu thiếc không khớp nhãn hoặc 18 đặc trưng.')
        self.scaler = fold['scaler']
        if any(len(self.scaler[key]) != len(ALL_FEATURES) or not np.isfinite(self.scaler[key]).all()
               for key in ('mean', 'scale')) or min(self.scaler['scale']) <= 0:
            raise ValueError('Chuẩn hóa thiếu thiếc không hợp lệ.')
        self.train_pcbs = fold['train_pcbs']
        self.model = WholeROIMobileNet(torch.load(IMAGENET, map_location='cpu', weights_only=True))
        self.model.load_state_dict(saved['model_state_dict'])
        self.model.eval()
        self.extract = extract
        self.dataset = FusionCrops

    def inspect(self, source, folder, bridge_report, snapshot, *, verified_alignment=None):
        folder.mkdir(exist_ok=False)
        gray, sha = read_gray(source)
        if gray.shape != (snapshot['height'], snapshot['width']) or digest(gray.tobytes()) != snapshot['pixel_bytes_sha256']:
            raise ValueError('Ảnh thiếu thiếc không khớp frame đã chụp.')
        if bridge_report and Path(bridge_report['source_path']).resolve() != source.resolve():
            raise ValueError('Ảnh nguồn của nhánh cầu hàn không khớp.')
        if verified_alignment is None:
            holes, _ = mounting_holes(gray)
            H = cv2.getPerspectiveTransform(np.float32(self.reference_holes), np.float32(holes))
        else:
            H, evidence = verified_alignment
            if not evidence.get('passed'):
                raise ValueError('Căn chỉnh riêng cho thiếu thiếc chưa đạt.')
        projected = projected_rois(self.config, H, gray.shape[::-1])
        blocked, mapping_status, unmapped = bridge_exclusions(bridge_report, self.bridge_doc, projected)
        inverse = np.linalg.inv(H)
        mask = np.full(gray.shape, 255, np.uint8)
        crops, descriptors = [], {}
        (folder/'crops').mkdir()
        for r in self.config['rois']:
            roi = r['id']
            if roi in blocked:
                continue
            x, y, w, h = (r[k] for k in ('x', 'y', 'width', 'height'))
            transform = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ inverse
            if not np.all(cv2.warpPerspective(mask, transform, (w, h), flags=cv2.INTER_NEAREST) == 255):
                raise ValueError(f'{roi} thiếu pixel nguồn.')
            image = cv2.warpPerspective(gray, transform, (w, h), flags=cv2.INTER_LINEAR)
            path = folder/'crops'/f'{roi}.png'
            if not cv2.imwrite(str(path), image):
                raise OSError(f'Không lưu được {path}')
            crops.append(dict(sample_id=roi, relative_crop_path=str(path.relative_to(folder)), class_index=0))
            descriptors[roi] = self.extract(path)
        probs = {}
        if crops:
            dataset = self.dataset(folder, crops, descriptors, self.scaler, False)
            with torch.inference_mode():
                scores = torch.cat([self.model(img, feats).softmax(1)
                                    for img, feats, _ in torch.utils.data.DataLoader(dataset, batch_size=16)]).numpy()
            if scores.shape != (len(crops), 2) or not np.isfinite(scores).all():
                raise ValueError('Dự đoán thiếu thiếc không đủ hoặc không hợp lệ.')
            probs = {item['sample_id']: p for item, p in zip(crops, scores, strict=True)}
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        rows = []
        for r in projected:
            roi = r['id']
            if roi in blocked:
                rows.append(dict(roi_id=roi, status=BLOCKED, probability_insufficient_solder=None, bridge_rois=blocked[roi]))
                continue
            p = probs[roi]
            label = tuple(LABELS)[p.argmax()]
            rows.append(dict(roi_id=roi, status=label, probability_insufficient_solder=float(p[1]), bridge_rois=[]))
            if label == 'INSUFFICIENT_SOLDER':
                poly = np.rint(r['polygon_xy']).astype(np.int32)
                color = (255, 220, 0)
                cv2.polylines(overlay, [poly], True, color, 6, cv2.LINE_AA)
                cv2.putText(overlay, 'T'+roi[-3:], tuple(poly[0]-[0, 8]), 0, 1, color, 3, cv2.LINE_AA)
        points = np.concatenate([r['polygon_xy'] for r in projected])
        lo = np.maximum(0, np.floor(points.min(0)).astype(int) - 240)
        hi = np.minimum(gray.shape[::-1], np.ceil(points.max(0)).astype(int) + 240)
        view = overlay[lo[1]:hi[1], lo[0]:hi[0]]
        preview = cv2.resize(view, (1000, round(view.shape[0]*1000/view.shape[1])), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(folder/'overlay.jpg'), overlay):
            raise OSError('Không lưu được ảnh đánh dấu thiếu thiếc.')
        with (folder/'predictions.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({**row, 'bridge_rois': ';'.join(row['bridge_rois'])} for row in rows)
        counts = Counter(row['status'] for row in rows)
        report = dict(success=True, source_path=str(source), source_sha256=sha, checkpoint=str(self.checkpoint),
                      checkpoint_sha256=self.checkpoint_sha, train_pcbs=self.train_pcbs,
                      checked=len(crops), counts={k: counts[k] for k in (*LABELS, BLOCKED)},
                      mapping_status=mapping_status, bridge_inspection_scope=(
                          bridge_report.get('inspection_scope', 'all_pairs') if bridge_report else None),
                      unmapped_bridge_pads=unmapped, predictions=rows,
                      roi_geometry=projected, H_reference_to_source=H.tolist(), verdict=None)
        if verified_alignment is not None:
            report['alignment'] = evidence
        (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return dict(report=report, preview_image=preview, output_dir=str(folder))
