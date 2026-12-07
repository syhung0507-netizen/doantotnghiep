"""Merge only the 96 Nov-23 and 128 Nov-24 crops; no split or training."""
import csv
import hashlib
import shutil
from collections import Counter,defaultdict
from pathlib import Path

from prepare_dataset import DATA,CLASSES,read_csv,save_json,stamp,write_csv

BATCH_NAMES=('candidates_20261123_152834_961428_32402896',
             'candidates_20261124_161556_544973_ebd69652')
GROUPS={BATCH_NAMES[0]+'__GROUP_A':'A',BATCH_NAMES[0]+'__GROUP_B':'B',
        'PCB_NEW_20261124_160847_109700':'C'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    entries=[];protected={};snapshots=[]
    expected=[Counter(OK=42,INSUFFICIENT_SOLDER=54),Counter(OK=54,INSUFFICIENT_SOLDER=74)]
    for name,counts,date in zip(BATCH_NAMES,expected,('20261123','20261124')):
        batch=DATA/'additional_candidates'/name
        labels=batch/'labels.csv';groups_path=batch/'source_groups.csv'
        rows=read_csv(labels);groups={r['source_path']:r['physical_group_id'] for r in read_csv(groups_path)}
        if Counter(r['label'] for r in rows)!=counts:raise ValueError('Label counts changed; stop instead of adjusting labels: '+name)
        for p in (labels,groups_path,batch/'manifest.json'):
            protected[str(p.resolve())]=sha(p)
            snapshots.append((p,date+'_'+p.name))
        for r in rows:
            group=r['physical_group_id']
            if group!=groups.get(r['source_path']) or group not in GROUPS:raise ValueError('Unconfirmed or inconsistent physical group.')
            if r['label'] not in CLASSES:raise ValueError('Unexpected/unlabeled class.')
            entries.append(dict(r,origin_batch=name,physical_group_alias=GROUPS[group],class_index=CLASSES[r['label']]))
    if len(entries)!=224 or len({r['sample_id'] for r in entries})!=224:raise ValueError('Expected 224 unique sample IDs.')
    group_sets=defaultdict(set)
    for r in entries:group_sets[r['source_path']].add(r['physical_group_id'])
    if any(len(v)!=1 for v in group_sets.values()):raise ValueError('One source has multiple physical PCB identities.')
    expected_groups={'A':Counter(OK=28,INSUFFICIENT_SOLDER=36),'B':Counter(OK=42,INSUFFICIENT_SOLDER=54),
                     'C':Counter(OK=26,INSUFFICIENT_SOLDER=38)}
    for group,counts in expected_groups.items():
        if Counter(r['label'] for r in entries if r['physical_group_alias']==group)!=counts:raise ValueError('Wrong physical group counts.')
    out=DATA/'merged_datasets'/('merged_nov23_nov24_224_'+stamp());out.mkdir(parents=True,exist_ok=False)
    (out/'source_snapshots').mkdir()
    for path,name in snapshots:shutil.copyfile(path,out/'source_snapshots'/name)
    confirmation=DATA/'additional_candidates'/BATCH_NAMES[1]/'physical_group_confirmation.json'
    shutil.copyfile(confirmation,out/'source_snapshots'/confirmation.name)
    protected[str(confirmation.resolve())]=sha(confirmation)
    merged=[]
    for row in entries:
        source=Path(row['crop_path']);target=out/'images'/row['label']/(row['sample_id']+'.png')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise ValueError('Refusing to overwrite a crop.')
        shutil.copyfile(source,target)
        # Byte integrity of the copy, not a repeated image quality audit.
        if sha(target)!=row['crop_sha256']:raise ValueError('Copied crop checksum mismatch: '+str(source))
        merged.append(dict(row,original_crop_path=str(source),crop_path=str(target.resolve()),
                           relative_crop_path=target.relative_to(out).as_posix()))
    write_csv(out/'samples.csv',merged)
    per_group=[];per_source=[]
    for group in ('A','B','C'):
        items=[r for r in merged if r['physical_group_alias']==group];counts=Counter(r['label'] for r in items)
        per_group.append(dict(physical_group_alias=group,physical_group_id=items[0]['physical_group_id'],
            samples=len(items),OK=counts['OK'],INSUFFICIENT_SOLDER=counts['INSUFFICIENT_SOLDER'],
            source_images=len({r['source_path'] for r in items})))
    for source in sorted(group_sets):
        items=[r for r in merged if r['source_path']==source];counts=Counter(r['label'] for r in items)
        per_source.append(dict(source_path=source,physical_group_id=items[0]['physical_group_id'],
            physical_group_alias=items[0]['physical_group_alias'],samples=len(items),
            OK=counts['OK'],INSUFFICIENT_SOLDER=counts['INSUFFICIENT_SOLDER']))
    write_csv(out/'physical_groups.csv',per_group);write_csv(out/'sources.csv',per_source)
    changed=[p for p,digest in protected.items() if sha(p)!=digest]
    if changed:raise ValueError('Original metadata changed during merge: '+str(changed))
    manifest=dict(dataset_id=out.name,sample_count=224,class_counts=dict(Counter(r['label'] for r in merged)),
        class_to_idx=CLASSES,included_batches=list(BATCH_NAMES),source_labels_csv=[str(DATA/'additional_candidates'/n/'labels.csv') for n in BATCH_NAMES],
        samples_csv=str((out/'samples.csv').resolve()),physical_group_count=3,source_image_count=len(per_source),
        physical_groups=per_group,source_metadata_sha256=protected,
        group_policy='Preserve physical PCB A/B across both dates. All lighting variants of one PCB must remain in one split later.',
        crop_copy_policy='Original PNG bytes copied unchanged; no resize, augmentation, ROI edits or automatic labels.',
        quality_audit_repeated=False,split_created=False,training_executed=False,
        excluded_source_without_crops='PCB_20261123_152225_418322.bmp',old_224_dataset_included=False)
    save_json(out/'manifest.json',manifest);save_json(out/'class_mapping.json',CLASSES)
    save_json(out/'verification.json',dict(unique_sample_ids=224,copied_crop_checksums_match=224,
        source_metadata_unchanged=True,changed_inputs=changed,physical_groups_consistent=True,
        quality_audit_repeated=False,split_created=False,training_executed=False))
    lines=['GỘP BATCH 23/11 VÀ 24/11 — THIẾU THIẾC','',str(out.resolve()),
        'Chỉ gồm 96 crop ngày 23/11 và 128 crop ngày 24/11; không dùng bộ 224 mẫu cũ ngày 22/11.',
        'Tổng 224 mẫu: 96 OK, 128 INSUFFICIENT_SOLDER, 0 UNCERTAIN, 0 chưa gán.','',
        'PCB       Ảnh nguồn       OK       Thiếu thiếc       Tổng']
    for g in per_group:lines.append(f"{g['physical_group_alias']:3} {g['source_images']:13} {g['OK']:8} {g['INSUFFICIENT_SOLDER']:17} {g['samples']:10}")
    lines += ['', 'A/B giữ nguyên ID xuyên hai ngày; C có hai ảnh cùng PCB mới. Khác ánh sáng không đồng nghĩa PCB mới.',
        'Có 7 ảnh nguồn. Không tách các ảnh cùng PCB sang nhiều tập khi chia dữ liệu sau này.',
        'Ảnh PCB_20261123_152225_418322.bmp đã được người dùng bỏ qua, không tạo crop thay thế.',
        'images/OK và images/INSUFFICIENT_SOLDER: bản sao PNG nguyên byte, chưa preprocess.',
        'samples.csv: nhãn, ID mẫu, nhóm PCB, nguồn crop/ảnh, batch gốc và đường dẫn bản sao.',
        'physical_groups.csv và sources.csv: thống kê nhóm PCB/ảnh nguồn.',
        'source_snapshots/: bản chụp CSV nhãn và metadata tại thời điểm gộp.',
        'Đã đối chiếu checksum 224 bản sao với checksum crop có sẵn trong CSV; không chạy lại audit chất lượng ảnh.',
        'Không sửa/xóa/di chuyển dữ liệu cũ, nhãn, ROI, checkpoint, camera hoặc GUI.',
        'CHƯA CHIA TRAIN/VALIDATION/TEST. CHƯA HUẤN LUYỆN.']
    (out/'BAO_CAO_GOP_DU_LIEU.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('DATASET',out.resolve());print('COUNTS',manifest['class_counts']);print('GROUPS',per_group)
    return out


if __name__=='__main__':main()
