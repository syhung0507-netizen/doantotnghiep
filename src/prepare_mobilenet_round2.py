"""Prepare round 2 in a new directory, preserving round-1 source-image holdouts."""

import copy
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from prepare_mobilenet_v3_dataset import ROOT,OK_LABELS,MANUAL_LABELS,csv_read,write_csv
from pcb_mobilenet_data import letterbox,normalized_array
from build_ok_v2_aligned_crops import sha,json_write

OLD_DATA=ROOT/'datasets/pcb_pairs_v2/training/mobilenet_v3_small_20261102_202113_737505_384313e1'
OLD_RESULTS=ROOT/'results/mobilenet_v3_small_20261102_205120_072722_711c130f'
NEW_LABELS=ROOT/'datasets/pcb_pairs_v2/annotations/manual_labels/bridge_candidates_20261103_003845_616264_b57bb797/labels.csv'
LABEL_INPUTS=((OK_LABELS,172,'formal_label'),(MANUAL_LABELS,129,'label'),(NEW_LABELS,172,'label'))
SPLITS=('train','validation','test')
CLASS_TO_IDX={'OK':0,'BRIDGE':1}


def split_preserving_holdouts(records,old_records):
    assignment={}
    for row in old_records:
        group=row['source_group']
        if group in assignment and assignment[group]!=row['split']:
            raise ValueError('Round-1 source group crosses splits.')
        assignment[group]=row['split']
    for row in records:
        assignment.setdefault(row['source_group'],'train')
    for split in SPLITS:
        if {r['label'] for r in records if assignment[r['source_group']]==split}!={'OK','BRIDGE'}:
            raise ValueError(f'{split} does not contain both classes')
    return assignment


def main():
    old_config=json.loads((OLD_DATA/'training_config.json').read_text(encoding='utf-8'))
    old_records=csv_read(OLD_DATA/'manifests/all_samples.csv')
    protected={p:sha(p) for folder in (OLD_DATA,OLD_RESULTS) for p in folder.rglob('*') if p.is_file()}
    records,excluded=[],[]
    for label_path,expected,label_field in LABEL_INPUTS:
        protected[label_path]=sha(label_path)
        rows=csv_read(label_path)
        if len(rows)!=expected:
            raise ValueError(f'Expected {expected} rows: {label_path}')
        for row in rows:
            sample_id=row.get('review_id') or row['sample_id']
            label=row[label_field]
            path=(ROOT/row['crop_path']).resolve(strict=True)
            if not path.is_relative_to(ROOT/'datasets/pcb_pairs_v2/crops') or path.suffix.lower()!='.png':
                raise ValueError(f'Unexpected crop path: {path}')
            checksum=sha(path)
            if checksum!=row['crop_sha256']:
                raise ValueError(f'Image differs from label checksum: {path}')
            with Image.open(path) as image:
                image.verify()
            protected[path]=checksum
            if label not in CLASS_TO_IDX:
                if label not in ('','UNCERTAIN'):
                    raise ValueError(f'Invalid user label: {label!r}')
                excluded.append(dict(sample_id=sample_id,label=label or 'UNLABELED',
                    reason='UNCERTAIN_or_unlabeled',source_crop_path=str(path.relative_to(ROOT)),
                    source_label_file=str(label_path.relative_to(ROOT))))
                continue
            group=Path(row['source_image']).stem if label_path==OK_LABELS else row['pcb']
            if label_path!=OK_LABELS and (path.parent.name!=group or path.stem!=row['roi_id']):
                raise ValueError(f'PCB/ROI identifiers differ from file path: {sample_id}')
            records.append(dict(sample_id=sample_id,label=label,class_index=CLASS_TO_IDX[label],
                source_group=group,physical_board_id='unknown',roi_id=row['roi_id'],
                source_crop_path=str(path.relative_to(ROOT)),source_sha256=checksum,
                source_label_file=str(label_path.relative_to(ROOT)),
                quality_warnings=row.get('quality_warnings',''),
                uncertain_visibility_warning=row.get('uncertain_candidate',''),split='',prepared_path=''))
    if len({r['sample_id'] for r in records})!=len(records):
        raise ValueError('Duplicate sample IDs')
    if len({r['source_sha256'] for r in records})!=len(records):
        raise ValueError('Duplicate content found; resolve groups before preparing dataset')
    assignment=split_preserving_holdouts(records,old_records)
    for split in ('validation','test'):
        old={(r['sample_id'],r['label'],r['source_sha256']) for r in old_records if r['split']==split}
        new={(r['sample_id'],r['label'],r['source_sha256']) for r in records if assignment[r['source_group']]==split}
        if old!=new:
            raise ValueError(f'{split} labels/content differ from round 1. Do not silently change confirmed labels or comparison set.')
    now=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    output=ROOT/'datasets/pcb_pairs_v2/training'/f'mobilenet_v3_small_round2_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True,exist_ok=False)
    (output/'manifests').mkdir()
    for split in SPLITS:
        for label in CLASS_TO_IDX:
            (output/'images'/split/label).mkdir(parents=True)
    geometry=[]
    old_lookup={r['sample_id']:r for r in old_records}
    for row in records:
        row['split']=assignment[row['source_group']]
        path=output/'images'/row['split']/row['label']/f'{row["sample_id"]}.png'
        with Image.open(ROOT/row['source_crop_path']) as image:
            prepared,info=letterbox(image)
        with path.open('xb') as stream:
            prepared.save(stream,format='PNG')
        row['prepared_path']=path.relative_to(output).as_posix()
        row['prepared_sha256']=sha(path)
        array=normalized_array(path)
        assert array.shape==(3,224,224) and array.dtype==np.float32 and np.isfinite(array).all()
        if row['sample_id'] in old_lookup:
            old=old_lookup[row['sample_id']]
            if row['prepared_sha256']!=old['prepared_sha256']:
                raise ValueError('Preprocessing differs from round 1 for an existing sample')
        geometry.append(dict(sample_id=row['sample_id'],**info))
    for split in SPLITS:
        write_csv(output/'manifests'/f'{split}.csv',[r for r in records if r['split']==split],list(records[0]))
    write_csv(output/'manifests/all_samples.csv',records,list(records[0]))
    write_csv(output/'manifests/excluded.csv',excluded,['sample_id','label','reason','source_crop_path','source_label_file'])
    counts={split:{label:sum(r['split']==split and r['label']==label for r in records) for label in CLASS_TO_IDX} for split in SPLITS}
    config=copy.deepcopy(old_config)
    config['source_group_split']=dict(seed=42,group_field='source_group',
        policy='preserve all round-1 assignments; add four newly labeled source images only to Train',
        comparison_holdouts_unchanged=True,physical_board_independence_verified=False,
        assignments=assignment,group_counts={split:sum(s==split for s in assignment.values()) for split in SPLITS},
        actual_sample_ratios={split:sum(counts[split].values())/len(records) for split in SPLITS})
    n=sum(counts['train'].values())
    config['training_template']['class_weights_train_only']=[n/(2*counts['train'][label]) for label in CLASS_TO_IDX]
    config['round']=2
    config['round1_dataset']=str(OLD_DATA.relative_to(ROOT))
    json_write(output/'training_config.json',config)
    json_write(output/'preprocessing_geometry.json',dict(samples=geometry))
    summary=dict(round=2,created_at=now.isoformat(),total_eligible=len(records),total_excluded=len(excluded),
        class_counts=dict(Counter(r['label'] for r in records)),split_class_counts=counts,
        group_count=len(assignment),group_assignments=assignment,
        source_labels=[dict(path=str(p.relative_to(ROOT)),sha256=protected[p]) for p,_,_ in LABEL_INPUTS],
        excluded_label_counts=dict(Counter(r['label'] for r in excluded)),
        comparison_holdouts_identical=True,source_group_leakage=False,
        physical_board_independence_verified=False,training_executed=False,
        warnings=['No physical PCB/defect IDs supplied. Source photos are disjoint but can depict the same physical bridge.',
                  'Holdout proportions differ from round 1 because all new sources are added to Train for a same-Test comparison.'])
    json_write(output/'dataset_summary.json',summary)
    if not all(sha(path)==checksum for path,checksum in protected.items()):
        raise RuntimeError('A protected source or round-1 artifact changed during preparation')
    json_write(output/'round1_and_inputs_integrity.json',dict(passed=True,files=[
        dict(path=str(path.relative_to(ROOT)),sha256=checksum) for path,checksum in protected.items()]))
    lines=['# Dataset MobileNetV3-Small lần 2','',
        f'Tổng {len(records)} ảnh; loại khỏi bản xuất {len(excluded)} UNCERTAIN/chưa gán nhãn. Nhãn gốc không đổi.','',
        '| Tập | OK | BRIDGE | Tổng |','|---|---:|---:|---:|']
    for split,c in counts.items():
        lines.append(f'| {split} | {c["OK"]} | {c["BRIDGE"]} | {sum(c.values())} |')
    lines+=['','Giữ nguyên Validation và Test lần 1, kể cả ID mẫu, nhãn, checksum và pixel đã tiền xử lý. '
        'Bốn nguồn mới được thêm toàn bộ vào Train. Vì vậy tỷ lệ mẫu mới không còn 70/15/15. '
        'Không chia ngẫu nhiên từng crop.','',
        'RGB 224×224, letterbox bilinear giữ tỷ lệ, cùng mean/std và ánh xạ OK=0/BRIDGE=1 như lần 1. '
        'Ảnh PNG uint8, tensor float32 CHW được chuẩn hóa khi nạp.','',
        'Chỉ dùng nhãn người dùng đã lưu, không tự sửa nhãn. Không loại mẫu có nhãn OK/BRIDGE chỉ vì cảnh báo mờ/lóa.','',
        '**Giới hạn:** chưa có mã PCB/lỗi vật lý, nên các ảnh khác nguồn có thể vẫn chụp cùng một lỗi. '
        'Việc đánh giá lại trên Test đã biết cũng không thay thế được Test độc lập mới.','',
        'Mọi file mới nằm trong thư mục riêng. Dataset, mô hình và kết quả lần 1 được kiểm tra checksum và giữ nguyên.','']
    with (output/'REPORT.md').open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(output=str(output),class_counts=summary['class_counts'],excluded=len(excluded),counts=counts),indent=2),flush=True)


if __name__=='__main__':
    main()
