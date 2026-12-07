"""Merge selected labels and copy source-disjoint splits; no repeated image QC."""
import csv
import hashlib
import itertools
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'datasets/pcb_insufficient_solder_new_board_v1'
CLASSES={'OK':0,'INSUFFICIENT_SOLDER':1}
SPLITS=('train','validation','test')
NEW=DATA/'additional_candidates/candidates_20261122_132842_940935_2c9ba811'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def save_json(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def stamp():return datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]


def write_csv(path,rows):
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def choose(groups):
    options=[]
    for assignment in itertools.product(range(3),repeat=len(groups)):
        counts=[Counter(r['label'] for g,i in zip(groups,assignment) if i==j for r in g) for j in range(3)]
        if any(not c[k] for c in counts for k in CLASSES):continue
        sizes=[sum(c.values()) for c in counts];n=sum(sizes)
        error=sum(abs(size/n-target) for size,target in zip(sizes,(.7,.15,.15)))
        imbalance=sum(abs(c['OK']-c['INSUFFICIENT_SOLDER']) for c in counts)
        options.append((assignment,counts,(round(error,12),imbalance)))
    if not options:raise ValueError('STOP: cannot provide both classes in Train, Validation and Test.')
    random.Random(42).shuffle(options)
    return min(options,key=lambda t:t[2])


def main():
    active=json.loads((DATA/'active_selection.json').read_text(encoding='utf-8'))
    old_csv=DATA/'labels/labels.csv';selected_csv=Path(active['samples_csv']);new_csv=NEW/'labels.csv'
    selected=read_csv(selected_csv);old_current=read_csv(old_csv);old_by_id={r['sample_id']:r for r in old_current}
    if len(old_by_id)!=len(old_current):raise ValueError('Duplicate IDs in current old labels CSV.')
    old=[dict(old_by_id[r['sample_id']]) for r in selected];new=read_csv(new_csv)
    if len(old)!=128 or len(new)!=96:raise ValueError('Expected exactly 128 selected old and 96 new labels.')
    if Counter(r['label'] for r in old)!=Counter(OK=64,INSUFFICIENT_SOLDER=64):raise ValueError('Old label counts changed.')
    if Counter(r['label'] for r in new)!=Counter(OK=64,INSUFFICIENT_SOLDER=32):raise ValueError('New label counts changed.')
    rows=[]
    for origin,items,path in [('old_selected',old,old_csv),('additional_96',new,new_csv)]:
        for r in items:
            if r['label'] not in CLASSES:raise ValueError('Only confirmed OK/INSUFFICIENT_SOLDER labels may be used.')
            rows.append(dict(sample_id=r['sample_id'],label=r['label'],class_index=CLASSES[r['label']],
                source_path=r['source_path'],source_sha256=r['source_sha256'],capture_id=r['capture_id'],
                roi_id=r['roi_id'],roi_config_path=r['roi_config_path'],reference_path=r['reference_path'],
                original_crop_path=r['crop_path'],original_crop_sha256=r['crop_sha256'],labeled_at=r['labeled_at'],
                origin=origin,source_labels_csv=str(path.resolve()),source_group=r['source_sha256']))
    if len({r['sample_id'] for r in rows})!=224:raise ValueError('Duplicate merged sample IDs.')
    grouped=defaultdict(list)
    for r in rows:grouped[r['source_group']].append(r)
    groups=[grouped[k] for k in sorted(grouped)]
    if len(groups)!=7 or any(len(g)!=32 for g in groups):raise ValueError('Expected seven 32-crop source groups.')
    assignment,counts,_=choose(groups)
    out=DATA/'training'/('mobilenet_v3_small_merged224_'+stamp());out.mkdir(parents=True,exist_ok=False)
    source_csvs=[old_csv,selected_csv,new_csv]
    fingerprints={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_csvs}
    merged=[];split_rows={s:[] for s in SPLITS};group_summary=[]
    for group,index in zip(groups,assignment):
        split=SPLITS[index]
        group_summary.append(dict(source_group=group[0]['source_group'],split=split,
            source_path=group[0]['source_path'],counts=dict(Counter(r['label'] for r in group))))
        for r in group:
            target=out/split/r['label']/(r['sample_id']+'.png');target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise ValueError('Refusing to overwrite crop.')
            shutil.copyfile(r['original_crop_path'],target)
            result=dict(r,split=split,crop_path=str(target.resolve()),relative_crop_path=target.relative_to(out).as_posix())
            merged.append(result);split_rows[split].append(result)
    write_csv(out/'samples.csv',merged)
    for split in SPLITS:write_csv(out/(split+'.csv'),split_rows[split])
    group_sets={s:{r['source_group'] for r in rs} for s,rs in split_rows.items()}
    assert all(not group_sets[a]&group_sets[b] for a,b in itertools.combinations(SPLITS,2))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in fingerprints.items())
    config=dict(sample_count=224,class_to_idx=CLASSES,seed=42,
        counts={s:dict(c) for s,c in zip(SPLITS,counts)},
        ratios={s:len(split_rows[s])/224 for s in SPLITS},manifests={s:s+'.csv' for s in SPLITS},
        groups=group_summary,source_csv_sha256=fingerprints,
        split_method='Exhaustive source-SHA grouping; both classes in all splits; nearest 70/15/15 then balance; seed 42 ties.',
        quality_audit_repeated=False,old_datasets_modified=False,
        physical_identity_note='New three sources confirmed different PCB from old four. Physical grouping within each set remains unverified; splits guarantee source/capture separation, not proven physical-PCB independence.',
        input=dict(size=[224,224],resize='preserve aspect, bilinear, centered RGB letterbox (127,127,127)',
            normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225])))
    save_json(out/'dataset_config.json',config)
    print('DATASET',out.resolve());print('COUNTS',json.dumps(config['counts']));print('GROUPS',json.dumps(group_summary))
    return out


if __name__=='__main__':main()
