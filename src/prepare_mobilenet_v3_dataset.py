"""Prepare labeled PCB pair data and source-image-group splits, without training."""

import csv
import itertools
import json
import random
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from pcb_mobilenet_data import letterbox,normalized_array,MEAN,STD,FILL
from build_ok_v2_aligned_crops import ROOT,sha,json_write

OK_LABELS=ROOT/'datasets/pcb_pairs_v2/annotations/ok_labels_20261030_173020_155194_cd8dd348/labels_172.csv'
MANUAL_LABELS=ROOT/'datasets/pcb_pairs_v2/annotations/manual_labels/bridge_candidates_20261030_203735_941265_121dd8ab/labels.csv'
CLASS_TO_IDX={'OK':0,'BRIDGE':1}
SPLITS=('train','validation','test')


def csv_read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path,rows,fields):
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows({key:row.get(key,'') for key in fields} for row in rows)


def grouped_split(records):
    """Seven groups: five train, one validation, one test; both classes in each."""
    groups=defaultdict(list)
    for row in records:
        groups[row['source_group']].append(row)
    if len(groups)!=7:
        raise ValueError('This preparation plan expects seven source-image groups; revise the plan for new batches.')
    order=sorted(groups)
    random.Random(42).shuffle(order)
    target=[.7,.15,.15]
    total=len(records)
    class_total=Counter(row['label'] for row in records)
    candidates=[]
    for validation,test in itertools.permutations(order,2):
        assignment={group:('validation' if group==validation else 'test' if group==test else 'train') for group in order}
        counts={split:Counter(row['label'] for group in order if assignment[group]==split for row in groups[group]) for split in SPLITS}
        if any(counts[split][label]==0 for split in SPLITS for label in CLASS_TO_IDX):
            continue
        score=sum((sum(counts[split].values())/total-ratio)**2+
            sum((counts[split][label]/class_total[label]-ratio)**2 for label in CLASS_TO_IDX)
            for split,ratio in zip(SPLITS,target))
        candidates.append((score,assignment))
    if not candidates:
        raise ValueError('Cannot form three source-group splits with both classes.')
    # Stable ordering resolves equally good held-out pairs, without random crop splitting.
    return min(candidates,key=lambda value:value[0])[1]


def main():
    label_paths=[OK_LABELS,MANUAL_LABELS]
    input_hashes={path:sha(path) for path in label_paths}
    records,excluded=[],[]
    for label_path in label_paths:
        rows=csv_read(label_path)
        expected=172 if label_path==OK_LABELS else 129
        if len(rows)!=expected:
            raise ValueError(f'Expected {expected} label rows in {label_path}')
        for row in rows:
            label=(row['formal_label'] if label_path==OK_LABELS else row['label']).strip().upper()
            sample_id=row['review_id'] if label_path==OK_LABELS else row['sample_id']
            if label not in CLASS_TO_IDX:
                if label not in ('','UNCERTAIN'):
                    raise ValueError(f'Invalid label: {label}')
                excluded.append(dict(sample_id=sample_id,label=label or 'UNLABELED',reason='not_eligible_class',source_label_file=str(label_path.relative_to(ROOT))))
                continue
            source=ROOT/row['crop_path']
            checksum=sha(source)
            if checksum!=row['crop_sha256']:
                raise ValueError(f'Crop changed since labeling: {source}')
            group=Path(row['source_image']).stem if label_path==OK_LABELS else row['pcb']
            input_hashes[source]=checksum
            records.append(dict(sample_id=sample_id,label=label,class_index=CLASS_TO_IDX[label],
                source_group=group,physical_board_id='unknown',roi_id=row['roi_id'],
                source_crop_path=str(source.relative_to(ROOT)),source_sha256=checksum,
                source_label_file=str(label_path.relative_to(ROOT)),
                quality_warnings=row.get('quality_warnings',''),
                uncertain_visibility_warning=row.get('uncertain_candidate',''),
                split='',prepared_path=''))
    assert len({r['sample_id'] for r in records})==len(records)
    # Reject exact duplicate crop content rather than leaking copies across splits.
    content=defaultdict(list)
    for record in records:
        content[record['source_sha256']].append(record['sample_id'])
    if any(len(ids)>1 for ids in content.values()):
        raise ValueError('Exact duplicate labeled crops found; resolve grouping before splitting.')
    assignment=grouped_split(records)
    now=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    output=ROOT/'datasets/pcb_pairs_v2/training'/f'mobilenet_v3_small_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True,exist_ok=False)
    (output/'manifests').mkdir()
    for split in SPLITS:
        for label in CLASS_TO_IDX:
            (output/'images'/split/label).mkdir(parents=True)
    preprocess=[]
    for record in records:
        split=assignment[record['source_group']]
        destination=output/'images'/split/record['label']/f'{record["sample_id"]}.png'
        with Image.open(ROOT/record['source_crop_path']) as image:
            prepared,geometry=letterbox(image)
        with destination.open('xb') as stream:
            prepared.save(stream,format='PNG')
        tensor=normalized_array(destination)
        assert tensor.shape==(3,224,224) and tensor.dtype==np.float32 and np.isfinite(tensor).all()
        record['split']=split
        record['prepared_path']=destination.relative_to(output).as_posix()
        record['prepared_sha256']=sha(destination)
        preprocess.append(dict(sample_id=record['sample_id'],**geometry))
    fields=list(records[0])
    for split in SPLITS:
        write_csv(output/'manifests'/f'{split}.csv',[r for r in records if r['split']==split],fields)
    write_csv(output/'manifests/all_samples.csv',records,fields)
    write_csv(output/'manifests/excluded.csv',excluded,['sample_id','label','reason','source_label_file'])
    counts={split:{label:sum(r['split']==split and r['label']==label for r in records) for label in CLASS_TO_IDX} for split in SPLITS}
    train_count=sum(counts['train'].values())
    config=dict(schema_version=1,architecture='torchvision.models.mobilenet_v3_small',
        weights_for_future_training='MobileNet_V3_Small_Weights.IMAGENET1K_V1',
        num_classes=2,class_to_idx=CLASS_TO_IDX,
        manifests={split:f'manifests/{split}.csv' for split in SPLITS},
        input=dict(shape_chw=[3,224,224],color_mode='RGB',image_dtype='uint8',
            preprocessing='bilinear aspect-preserving letterbox; entire ROI retained; no center crop',
            padding_rgb=list(FILL),normalization=dict(tensor_dtype='float32',scale=1/255,mean=list(MEAN),std=list(STD)),
            runtime='Images on disk already RGB 224x224. Apply only scale/normalize; no second resize or center crop.'),
        source_group_split=dict(seed=42,target_ratios=dict(train=.7,validation=.15,test=.15),
            group_field='source_group',group_counts=dict(train=5,validation=1,test=1),
            physical_board_independence_verified=False,assignments=assignment),
        training_template=dict(enabled=False,seed=42,batch_size=16,num_workers=0,
            loss='CrossEntropyLoss',class_weights_train_only=[train_count/(2*counts['train'][label]) for label in CLASS_TO_IDX],
            random_crop=False,augmentation_enabled=False,
            note='Template only; no model initialized, no weights downloaded, no optimizer or training run.'),
        loader='src/pcb_mobilenet_data.py:create_torch_datasets(config_path)',
        upstream_pretrained_transform_reference='https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html')
    json_write(output/'training_config.json',config)
    json_write(output/'preprocessing_geometry.json',dict(samples=preprocess))
    warnings=[
        'Only 16 BRIDGE samples across 3 source photographs in the current labels; class imbalance is retained.',
        'Split isolation is by source photograph only. Physical PCB/physical bridge identities are unknown; repeated photos of one board or one bridge may still correlate across splits.',
        'Input length is letterboxed, not center-cropped, so both solder joints remain visible. ImageNet channel mean/std are applied at loading time.',
        'Physical-board independent evaluation requires board IDs and additional boards; current held-out scores would be exploratory, not proof of generalization.',
    ]
    for split in SPLITS:
        assert all(assignment[r['source_group']]==split for r in records if r['split']==split)
    assert all(sha(path)==checksum for path,checksum in input_hashes.items())
    summary=dict(created_at=now.isoformat(),total_eligible=len(records),total_excluded=len(excluded),
        class_counts=dict(Counter(r['label'] for r in records)),split_class_counts=counts,
        group_assignments=assignment,group_count=len(assignment),excluded_label_counts=dict(Counter(r['label'] for r in excluded)),
        source_labels=[dict(path=str(path.relative_to(ROOT)),sha256=input_hashes[path]) for path in label_paths],
        all_inputs_unchanged=True,checked_input_count=len(input_hashes),
        source_group_leakage=False,exact_crop_duplicate_leakage=False,warnings=warnings,
        training_executed=False)
    json_write(output/'dataset_summary.json',summary)
    lines=['# Dữ liệu MobileNetV3-Small PCB v2 — chưa huấn luyện','',
        f'Tổng {len(records)} ảnh đủ nhãn; loại khỏi bộ xuất {len(excluded)} UNCERTAIN/chưa gán nhãn (file gốc vẫn giữ).','',
        '| Tập | OK | BRIDGE | Tổng | Ảnh PCB nguồn |','|---|---:|---:|---:|---:|']
    for split in SPLITS:
        row=counts[split]
        lines.append(f'| {split} | {row["OK"]} | {row["BRIDGE"]} | {sum(row.values())} | {sum(s==split for s in assignment.values())} |')
    lines+=['','## Cấu trúc','',
        '- `images/{train,validation,test}/{OK,BRIDGE}/`: PNG RGB 224 × 224, giữ tỷ lệ bằng đệm.',
        '- `manifests/*.csv`: mẫu, nhãn, ảnh nguồn, đường dẫn gốc, checksum và tập chia.',
        '- `training_config.json`: ánh xạ OK=0, BRIDGE=1, chuẩn hóa và cấu hình dự kiến.',
        '- `preprocessing_geometry.json`: kích thước và đệm cho từng ảnh.',
        '- `dataset_summary.json`: thống kê, nhãn đầu vào và nhóm ảnh nguồn.','',
        '## Chuẩn hóa','',
        'Chuyển grayscale thành RGB; resize bilinear giữ tỷ lệ rồi thêm đệm, không center-crop. '
        'Ảnh PNG được lưu uint8. Khi tải vào mô hình: float32 CHW, chia 255, trừ mean '
        '[0.485, 0.456, 0.406] và chia std [0.229, 0.224, 0.225]. '
        'Đây là mean/std của trọng số ImageNet MobileNetV3-Small; letterbox là lựa chọn riêng '
        'cho ROI hai mối hàn để tránh mất đầu chân, thay cho center-crop của preset ImageNet.','',
        '`src/pcb_mobilenet_data.py:normalized_array` thực hiện chuẩn hóa và đã được kiểm tra '
        'cho mọi ảnh. `create_torch_datasets` là loader tùy chọn cho lần huấn luyện sau; '
        'môi trường hiện chưa có torch/torchvision, không cài hoặc tải trọng số trong bước này.','',
        '## Chia tập và giới hạn','',
        'Chia theo toàn bộ ảnh PCB nguồn: 5/1/1 ảnh nguồn, không xáo crop riêng lẻ. '
        'Nhãn BRIDGE được phân bố để cả ba tập có cả hai lớp. Nhãn ở CSV hiện có là nguồn '
        'quyết định, không suy từ tên thư mục BRIDGE_candidates. Cảnh báo ảnh mờ/lóa/lệch '
        'không tự loại các mẫu đã có nhãn hợp lệ.','',
        '**Chỉ độc lập theo ảnh chụp, chưa chứng minh độc lập PCB vật lý/lỗi vật lý.** '
        'Nếu ba ảnh lỗi là cùng một PCB với cùng cầu hàn, kết quả kiểm thử sau này có thể '
        'lạc quan do mẫu tương quan. Cần thêm mã PCB vật lý và ảnh các PCB/lỗi độc lập '
        'để lập tập kiểm thử độc lập thực sự.','',
        'Hiện BRIDGE chỉ có 16 crop; không nhân bản mẫu để làm đẹp số lượng. '
        'Trọng số loss dự kiến được tính chỉ từ Train và ghi trong config.','',
        'Không thay đổi ảnh/nhãn gốc; không huấn luyện hoặc sửa GUI/camera.','',
        'Nguồn chuẩn hóa: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html','']
    with (output/'REPORT.md').open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(output=str(output),total=len(records),excluded=len(excluded),counts=counts,
        source_groups=assignment),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
