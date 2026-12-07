"""Copy the active 128-row selection into source-disjoint, seeded splits.

No model/preprocessing/augmentation; existing sources and labels are read only.
"""
import csv
import io
import itertools
import json
import random
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from audit_insufficient_solder_dataset import Inputs,write_csv,write_json,sha_bytes

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/pcb_insufficient_solder_new_board_v1'
CLASSES={'OK':0,'INSUFFICIENT_SOLDER':1}
SPLITS=['train','validation','test']
TARGET=[.70,.15,.15]
SEED=42


def csv_rows(inputs,path):
    reader=csv.DictReader(io.StringIO(inputs.bytes(path).decode('utf-8-sig')))
    return list(reader),reader.fieldnames


def choose_partition(groups):
    if len(groups)>10:raise ValueError('Exhaustive group splitter supports at most 10 groups; choose a scalable group solver for larger data')
    total=sum(len(g['rows']) for g in groups);candidates=[]
    for assignment in itertools.product(range(3),repeat=len(groups)):
        if set(assignment)!={0,1,2}:continue
        counts=[Counter(r['label'] for g,i in zip(groups,assignment) if i==k for r in g['rows']) for k in range(3)]
        # A train set missing either class cannot teach the requested task.
        if any(counts[0][label]==0 for label in CLASSES):continue
        sizes=[sum(c.values()) for c in counts]
        ratio_error=sum(abs(n/total-t) for n,t in zip(sizes,TARGET))
        imbalance=sum(abs(c['OK']-c['INSUFFICIENT_SOLDER']) for c in counts)/total
        candidates.append(dict(assignment=assignment,counts=counts,sizes=sizes,
            score=(round(ratio_error,12),round(imbalance,12))))
    if not candidates:raise ValueError('Cannot make three nonempty source-group splits with both classes in Train')
    random.Random(SEED).shuffle(candidates)
    return min(candidates,key=lambda c:c['score']),candidates


def main():
    cv2.setNumThreads(4);inputs=Inputs()
    active=inputs.json(DATA/'active_selection.json');selection=inputs.json(active['manifest'])
    selected,fields=csv_rows(inputs,active['samples_csv']);current,_=csv_rows(inputs,DATA/'labels/labels.csv')
    if sha_bytes(Path(active['samples_csv']).read_bytes())!=selection['selected_csv_sha256']:raise ValueError('Active selection CSV changed')
    if len(selected)!=128 or len({r['sample_id'] for r in selected})!=128:raise ValueError('Need exactly 128 unique selected samples')
    current_map={r['sample_id']:r for r in current}
    if len(current_map)!=len(current):raise ValueError('Duplicate sample IDs in current label CSV')
    rows=[];batch_ids={};pixel_to_rows=defaultdict(list);source_groups=defaultdict(list)
    for snapshot in selected:
        row=dict(current_map[snapshot['sample_id']])
        if any(row[k]!=snapshot[k] for k in fields if k not in ('label','labeled_at')):raise ValueError('Selected/current metadata differs: '+row['sample_id'])
        if row['label']!=snapshot['label']:raise ValueError('Label changed after active selection; review selection before splitting: '+row['sample_id'])
        if row['label'] not in CLASSES:raise ValueError('UNCERTAIN/unlabeled/invalid sample in selection')
        crop=inputs.image(row['crop_path']);source=inputs.image(row['source_path']);ref=inputs.image(row['reference_path'])
        if crop['file_sha256']!=row['crop_sha256'] or source['file_sha256']!=row['source_sha256']:raise ValueError('Image checksum mismatch')
        capture=inputs.json(Path(row['source_path']).parent/'capture.json')
        if capture['capture_id']!=row['capture_id'] or capture['source_sha256']!=source['file_sha256']:raise ValueError('Source/capture metadata mismatch')
        config=inputs.json(row['roi_config_path']);refmeta=inputs.json(config['reference_json'])
        if config['reference_path']!=row['reference_path'] or ref['file_sha256']!=config['reference_sha256']:raise ValueError('Reference mismatch')
        if inputs.hashes[str(Path(config['reference_json']).resolve())]!=config['reference_json_sha256']:raise ValueError('Reference metadata changed')
        if refmeta['reference_sha256']!=ref['file_sha256']:raise ValueError('Reference metadata checksum mismatch')
        roi=next(r for r in config['rois'] if r['id']==row['roi_id'])
        if crop['image'].shape[:2]!=(roi['height'],roi['width']):raise ValueError('Crop/ROI dimensions mismatch')
        batch=Path(row['crop_path']).parent.parent;manifest=inputs.json(batch/'manifest.json')
        if manifest.get('status')!='READY' or inputs.hashes[str(Path(row['roi_config_path']).resolve())]!=manifest['roi_config_sha256']:raise ValueError('Batch/config invalid')
        member=next((r for r in manifest['rows'] if r['sample_id']==row['sample_id']),None)
        if member is None or any(row[k]!=member[k] for k in fields if k not in ('label','labeled_at')):raise ValueError('Batch sample metadata mismatch')
        batch_ids[row['sample_id']]=batch.name
        pixel_to_rows[crop['pixel_sha256']].append(row)
        source_groups[source['pixel_sha256']].append(row);rows.append(row)
    if Counter(r['label'] for r in rows)!=Counter({'OK':64,'INSUFFICIENT_SOLDER':64}):raise ValueError('Expected 64 OK + 64 INSUFFICIENT_SOLDER')
    # Do not silently remove/relocate rows to cure a duplicate-label problem.
    if any(len(g)>1 for g in pixel_to_rows.values()):raise ValueError('Exact crop pixel duplicates need review before splitting')
    groups=[]
    for i,(pixel,items) in enumerate(sorted(source_groups.items(),key=lambda g:min(r['source_path'] for r in g[1])),1):
        groups.append(dict(id=f'G{i:03}',source_pixel_sha256=pixel,rows=items))
    if len(groups)!=4 or any(len(g['rows'])!=32 for g in groups):raise ValueError('Source grouping changed from four 32-crop groups; review before using this small-data split')
    chosen,candidates=choose_partition(groups)
    out=DATA/'splits'/('group_split_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]);out.mkdir(parents=True,exist_ok=False)
    write_json(out/'input_hashes_before.json',inputs.hashes)
    assignment={g['id']:SPLITS[i] for g,i in zip(groups,chosen['assignment'])}
    by_sample={r['sample_id']:g['id'] for g in groups for r in g['rows']}
    output_rows={s:[] for s in SPLITS};output_hashes={};group_rows=[]
    for split in SPLITS:
        for label in CLASSES:(out/split/label).mkdir(parents=True,exist_ok=False)
    for row in rows:
        group=by_sample[row['sample_id']];split=assignment[group]
        source=Path(row['crop_path']);destination=out/split/row['label']/(row['sample_id']+source.suffix.lower())
        image_bytes=inputs.bytes(source)
        with destination.open('xb') as f:f.write(image_bytes)
        if sha_bytes(destination.read_bytes())!=row['crop_sha256']:raise ValueError('Copied image checksum mismatch')
        original=inputs.image(source)['image'];decoded=cv2.imread(str(destination),cv2.IMREAD_UNCHANGED)
        if decoded is None or not np.array_equal(decoded,original):raise ValueError('Copied pixels differ')
        output_hashes[str(destination)]=row['crop_sha256']
        copied=dict(row);copied.update(crop_path=str(destination),original_crop_path=row['crop_path'],
            source_group_id=group,class_index=CLASSES[row['label']],split=split)
        output_rows[split].append(copied)
    for split in SPLITS:write_csv(out/(split+'.csv'),output_rows[split])
    for group in groups:
        counts=Counter(r['label'] for r in group['rows'])
        group_rows.append(dict(source_group_id=group['id'],split=assignment[group['id']],
            source_paths=';'.join(sorted({r['source_path'] for r in group['rows']})),
            capture_ids=';'.join(sorted({r['capture_id'] for r in group['rows']})),
            source_pixel_sha256=group['source_pixel_sha256'],sample_count=len(group['rows']),
            OK=counts['OK'],INSUFFICIENT_SOLDER=counts['INSUFFICIENT_SOLDER'],physical_pcb_identity='UNVERIFIED'))
    write_csv(out/'source_groups.csv',group_rows)
    option_rows=[]
    for option in candidates:
        option_rows.append(dict(group_assignment=';'.join(g['id']+'='+SPLITS[i] for g,i in zip(groups,option['assignment'])),
            train=option['sizes'][0],validation=option['sizes'][1],test=option['sizes'][2],
            absolute_ratio_error=option['score'][0],class_imbalance=option['score'][1]))
    write_csv(out/'feasible_assignments.csv',option_rows)
    # Prove each source/capture/pixel group and each sample belongs to only one split.
    keys=['source_path','capture_id','source_sha256','source_group_id','sample_id']
    leakage={}
    for key in keys:
        memberships=defaultdict(set)
        for split,items in output_rows.items():
            for row in items:memberships[row[key]].add(split)
        leakage[key]=sum(len(s)>1 for s in memberships.values())
    assert not any(leakage.values())
    final_counts={s:{label:sum(r['label']==label for r in items) for label in CLASSES} for s,items in output_rows.items()}
    assert sum(len(items) for items in output_rows.values())==128
    changed=[p for p,h in inputs.hashes.items() if sha_bytes(Path(p).read_bytes())!=h]
    if changed:raise ValueError('Input files changed during split: '+str(changed))
    write_json(out/'class_mapping.json',CLASSES)
    report=dict(status='READY_EXPERIMENTAL_SINGLE_CLASS_HOLDOUTS',source_labels_csv=str(DATA/'labels/labels.csv'),
        active_selection=str(DATA/'active_selection.json'),selection_manifest=active['manifest'],selected_csv=active['samples_csv'],
        sample_count=128,label_counts={'OK':64,'INSUFFICIENT_SOLDER':64},seed=SEED,
        target_ratios=dict(zip(SPLITS,TARGET)),actual_ratios={s:len(items)/128 for s,items in output_rows.items()},
        counts=final_counts,source_groups=group_rows,source_image_group_count=len(groups),class_mapping=CLASSES,
        samples_csv={s:str(out/(s+'.csv')) for s in SPLITS},leakage_by_source_capture_or_exact_pixels=False,
        physical_pcb_identity='UNVERIFIED',physical_board_leakage_cannot_be_ruled_out=True,
        all_splits_have_both_classes=False,reliable_two_class_test_available=False,
        preprocessing='none; original PNG bytes and dimensions copied unchanged',augmentation=False,training=False,
        original_labels_or_images_modified=False,warning='Only two source groups per class. Validation/Test each contain one class; not suitable for reliable two-class evaluation or model selection.')
    write_json(out/'dataset_manifest.json',report)
    write_json(out/'verification.json',dict(input_files_unchanged=len(inputs.hashes),changed_inputs=changed,
        copied_images_verified=len(output_hashes),source_capture_group_overlap_counts=leakage,
        exact_pixel_duplicates_in_selected_set=0,output_sha256=output_hashes,
        script_sha256=sha_bytes(Path(__file__).read_bytes())))
    write_report(out,report)
    print('OUTPUT',out);print('COUNTS',json.dumps(final_counts));print('RATIOS',report['actual_ratios']);print('GROUP_ASSIGNMENT',assignment)


def write_report(out,d):
    lines=['# Chia dữ liệu thiếu thiếc PCB mới theo ảnh nguồn','',
        '**Chỉ chuẩn bị dữ liệu, chưa huấn luyện hoặc augmentation.**',
        'Đọc đúng active selection 128 mẫu, đối chiếu nhãn hiện tại trong CSV gốc 160 dòng. Chỉ một batch của ảnh 005718 được sử dụng; batch lặp vẫn giữ nguyên ở dữ liệu gốc.',
        f"Danh sách chọn: `{d['selected_csv']}`",'',
        '|Tập|OK|INSUFFICIENT_SOLDER|Tổng|Tỷ lệ thực tế|Mục tiêu|', '|---|---:|---:|---:|---:|---:|']
    for split in SPLITS:
        c=d['counts'][split];lines.append(f"|{split}|{c['OK']}|{c['INSUFFICIENT_SOLDER']}|{sum(c.values())}|{d['actual_ratios'][split]:.0%}|{d['target_ratios'][split]:.0%}|")
    lines += ['', '## Vì sao không đạt 70/15/15 và cân bằng mọi tập?',
        'Chỉ có bốn ảnh nguồn, mỗi ảnh 32 crop và thuần một lớp: hai nhóm OK, hai nhóm thiếu thiếc. Ba tập không rỗng bắt buộc phân nhóm 2/1/1. Train cần cả hai lớp nên nhận một nhóm mỗi lớp; hai nhóm còn lại phải phân cho Validation và Test, mỗi tập chỉ có một lớp.',
        '70/15/15 tương đương xấp xỉ 90/19/19 mẫu nhưng số lượng chỉ thay đổi theo bội 32. 64/32/32 = 50/25/25 là phương án gần mục tiêu nhất khi giữ nguyên nhóm và Train có cả hai lớp.',
        'Đã liệt kê các phép phân nhóm khả thi, ưu tiên sai lệch tỷ lệ nhỏ nhất rồi độ mất cân bằng lớp; seed 42 chọn thứ tự khi các phương án cùng điểm. Không tách crop cùng nguồn hoặc bỏ mẫu để ép tỷ lệ.', '',
        '## Cảnh báo sử dụng',
        '**Validation và Test mỗi tập chỉ có một lớp. Bộ chia này chỉ phù hợp chạy thử quy trình, chưa đủ để đánh giá mô hình phân biệt hai lớp đáng tin cậy.**',
        'Accuracy trên từng holdout chỉ phản ánh lớp có mặt; Precision/Recall/F1 cho lớp vắng mặt không có đủ support. Early stopping trên validation một lớp cũng có thể lệch lựa chọn mô hình. Không tự hiểu thư mục/CSV đã chuẩn bị là bằng chứng đủ dữ liệu huấn luyện.',
        'Mỗi lớp chỉ có hai nhóm nguồn nên không thể hiện diện trong cả ba tập không giao nhau. Muốn mỗi tập có cả hai lớp cần bổ sung nhóm độc lập; nếu mỗi nguồn thuần một lớp, điều kiện tối thiểu là ba nhóm mỗi lớp. Đây chỉ là điều kiện phân chia được, chưa bảo đảm độ ổn định.',
        'Danh tính PCB vật lý chưa được xác minh. Đã bảo đảm không trùng ảnh nguồn/capture/checksum giữa các tập, nhưng nếu các lần chụp là cùng một PCB vật lý thì cần gộp lại và chia lại trước đánh giá. Không suy từ bốn ảnh rằng có bốn PCB khác nhau.', '',
        '## Phân nhóm cụ thể', '|Nhóm|Ảnh nguồn|Tập|OK|Thiếu thiếc|', '|---|---|---|---:|---:|']
    for g in d['source_groups']:lines.append(f"|{g['source_group_id']}|{Path(g['source_paths'].split(';')[0]).name}|{g['split']}|{g['OK']}|{g['INSUFFICIENT_SOLDER']}|")
    lines += ['', '## Cấu trúc và tệp',
        '- train/OK, train/INSUFFICIENT_SOLDER; validation/...; test/...: bản sao crop PNG, giữ nguyên byte/pixel/kích thước.',
        '- train.csv, validation.csv, test.csv: đường dẫn crop đã sao chép, nhãn, class_index, nguồn/capture và nhóm. original_crop_path giữ đường dẫn crop gốc.',
        '- class_mapping.json: OK=0, INSUFFICIENT_SOLDER=1, áp dụng chung cho mọi tập. Giữ mapping cố định ngay cả tập thiếu một lớp; không suy class ID riêng theo thư mục có ảnh trong mỗi tập.',
        '- source_groups.csv: nhóm ảnh và tập, physical_pcb_identity=UNVERIFIED.',
        '- dataset_manifest.json: cấu hình nguồn/selection, số liệu và cảnh báo. feasible_assignments.csv: các phân nhóm khả thi.',
        '- verification.json, input_hashes_before.json: checksum đầu vào, bản sao và kiểm tra rò rỉ.', '',
        'Không copy lại BMP nguồn/reference; giữ nguyên đường dẫn truy vết đến bản gốc. Không đổi nhãn hoặc ROI, không resize/preprocess/augmentation. Không sửa CSV gốc, batch, ảnh, camera, GUI hoặc checkpoint. Chưa tạo mô hình.']
    (out/'BAO_CAO_CHIA_DU_LIEU.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
