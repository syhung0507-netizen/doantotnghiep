"""EfficientNet-B0 scratch inspection for the optional four-hole camera experiment."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import efficientnet_b0

from inspect_trace_regions import CLASSES, masked_crop, source_path, tensor, write_csv
from trace_batch_geometry import REGIONS, ROOT, TEMPLATE, alignment, anchors, camera_frame, project, sha, validate_regions
from annotate_pcb_traces import load_session


CHECKPOINT = ROOT/'results/pcb_scratch_experiment/efficientnet_b0_20261201_171930_726463_7d96325b/best_model.pt'


@lru_cache(maxsize=1)
def get_model():
    saved = torch.load(CHECKPOINT, weights_only=True, map_location='cpu')
    config = saved['config']
    if (config['model'] != 'efficientnet_b0' or tuple(config['classes']) != CLASSES
            or config['input_size'] != 224 or config['outside_mask'] != 127
            or config['template_sha256'] != sha(TEMPLATE.read_bytes())):
        raise ValueError('Checkpoint EfficientNet không khớp bộ 8 vùng hoặc tiền xử lý.')
    model = efficientnet_b0(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model.load_state_dict(saved['model_state_dict'])
    model.eval()
    return model, saved['epoch'], sha(CHECKPOINT.read_bytes())


@lru_cache(maxsize=1)
def scratch_reference():
    name, data, image, traces = load_session(TEMPLATE)
    _, digest, report = camera_frame(source_path(name))
    if sha(data) != digest or len(traces) != len(REGIONS) or not all(t['confirmed'] for t in traces):
        raise ValueError('Ảnh mẫu hoặc 8 đường biên xước không khớp.')
    return image, anchors(report), traces


def inspect_scratch(source, snapshot, alignment_report, folder, progress, *, verified_alignment=None):
    from experiment_align_pcb_four_holes import read_bytes, save_json

    report = dict(model='EfficientNet-B0', checkpoint=str(CHECKPOINT), success=False, evaluated=0,
                  source_path=str(source), results=[])
    folder.mkdir(exist_ok=False)
    try:
        if alignment_report.get('orientation') == 'ROTATED_180':
            raise ValueError('PCB xoay 180°, chưa đánh giá xước.')
        registration = alignment_report.get('registration')
        if not registration and verified_alignment is None:
            raise ValueError('Thiếu bốn tâm lỗ để khởi tạo căn chỉnh 8 vùng mạch.')
        raw = Path(source).read_bytes()
        gray = read_bytes(raw, cv2.IMREAD_UNCHANGED)
        if (gray.dtype != np.uint8 or gray.shape != (snapshot['height'], snapshot['width'])
                or sha(gray.tobytes()) != snapshot['pixel_bytes_sha256']):
            raise ValueError('Ảnh xước không khớp frame đã lưu.')
        report['source_sha256'] = sha(raw)
        ref, holes, traces = scratch_reference()
        progress('Đang căn chỉnh riêng 8 vùng mạch cho EfficientNet-B0…')
        if verified_alignment is None:
            matrix, evidence = alignment(ref, gray, holes, anchors(alignment_report))
        else:
            matrix, evidence = verified_alignment
        report['alignment'] = evidence
        if not evidence['passed']:
            raise ValueError('Căn chỉnh 8 vùng mạch chưa đạt kiểm chứng. Dừng trước dự đoán.')
        regions = {n: dict(points=project(trace['points'], matrix).tolist())
                   for n, trace in zip(REGIONS, traces, strict=True)}
        validate_regions(regions, gray.shape[1], gray.shape[0])
        images = []
        for n in REGIONS:
            crop, mask, _ = masked_crop(gray, regions[n]['points'])
            images.append(tensor(crop, mask))
        progress('EfficientNet-B0 đang kiểm tra xước trong 8 vùng mạch…')
        model, epoch, digest = get_model()
        with torch.inference_mode():
            scores = model(torch.stack(images)).softmax(1).numpy()
        if scores.shape != (8, 2) or not np.isfinite(scores).all():
            raise ValueError('Không có đủ 8 kết quả xước hợp lệ.')
        rows = [dict(region=n, prediction=CLASSES[int(p.argmax())], scratch_score=float(p[1]))
                for n, p in zip(REGIONS, scores, strict=True)]
        write_csv(folder/'predictions.csv', rows)
        counts = Counter(r['prediction'] for r in rows)
        report.update(success=True, evaluated=8, counts={label: counts[label] for label in CLASSES},
                      results=rows, geometry=regions, epoch=epoch, checkpoint_sha256=digest)
    except (ValueError, KeyError, OSError, RuntimeError, cv2.error, np.linalg.LinAlgError) as error:
        report['error'] = str(error)
    save_json(folder/'report.json', report)
    return report
