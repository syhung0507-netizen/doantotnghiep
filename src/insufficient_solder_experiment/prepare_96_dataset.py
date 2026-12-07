"""Only the latest 96 manually labeled crops; PCB B Train, PCB A Validation."""
import hashlib
import shutil
from collections import Counter
from pathlib import Path

from prepare_dataset import ROOT,DATA,CLASSES,read_csv,write_csv,save_json,stamp

BATCH=DATA/'additional_candidates/candidates_20261123_152834_961428_32402896'


def prepare():
    label_csv=BATCH/'labels.csv';group_csv=BATCH/'source_groups.csv'
    originals={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (label_csv,group_csv,BATCH/'manifest.json')}
    rows=read_csv(label_csv);groups=read_csv(group_csv)
    source_groups={r['source_path']:r['physical_group_id'] for r in groups}
    if len(rows)!=96 or len({r['sample_id'] for r in rows})!=96:raise ValueError('Need exactly 96 unique samples.')
    if Counter(r['label'] for r in rows)!=Counter(OK=42,INSUFFICIENT_SOLDER=54):raise ValueError('Confirmed label counts changed; stop for review.')
    assignment={BATCH.name+'__GROUP_B':'train',BATCH.name+'__GROUP_A':'validation'}
    records={'train':[],'validation':[]}
    for r in rows:
        if r['physical_group_id']!=source_groups.get(r['source_path']):raise ValueError('Physical PCB group mismatch.')
        if r['physical_group_id'] not in assignment:raise ValueError('Unknown PCB group.')
        records[assignment[r['physical_group_id']]].append(r)
    expected={'train':Counter(OK=28,INSUFFICIENT_SOLDER=36),'validation':Counter(OK=14,INSUFFICIENT_SOLDER=18)}
    for split,items in records.items():
        if Counter(r['label'] for r in items)!=expected[split]:raise ValueError('Wrong split counts: '+split)
    assert not {r['physical_group_id'] for r in records['train']}&{r['physical_group_id'] for r in records['validation']}
    assert not {r['source_path'] for r in records['train']}&{r['source_path'] for r in records['validation']}
    out=DATA/'training'/('mobilenet_v3_small_only96_'+stamp());out.mkdir(parents=True,exist_ok=False)
    merged=[];prepared={}
    for split,items in records.items():
        prepared[split]=[]
        for r in items:
            target=out/split/r['label']/(r['sample_id']+'.png');target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise ValueError('Refusing to overwrite a crop.')
            shutil.copyfile(r['crop_path'],target)
            record=dict(r,split=split,class_index=CLASSES[r['label']],original_crop_path=r['crop_path'],
                crop_path=str(target.resolve()),relative_crop_path=target.relative_to(out).as_posix(),source_group=r['physical_group_id'])
            prepared[split].append(record);merged.append(record)
        write_csv(out/(split+'.csv'),prepared[split])
    write_csv(out/'samples.csv',merged)
    config=dict(experiment='only96_two_physical_pcbs_no_test',sample_count=96,class_to_idx=CLASSES,
        source_batch=str(BATCH.resolve()),source_csv_sha256=originals,
        counts={s:dict(c) for s,c in expected.items()},manifests={'train':'train.csv','validation':'validation.csv'},
        physical_group_assignment={g:s for g,s in assignment.items()},
        source_names={s:sorted({Path(r['source_path']).name for r in items}) for s,items in records.items()},
        excluded_source='PCB_20261123_152225_418322.bmp',old_224_samples_used=False,
        independent_test_available=False,test_split=None,
        validation_policy='Used for checkpoint selection; NOT final Test or an unbiased generalization estimate.',
        split_method='Physical PCB GROUP_B entirely Train; GROUP_A entirely Validation; user explicitly approved no Test.',
        input=dict(size=[224,224],resize='preserve aspect, bilinear, centered RGB letterbox (127,127,127)',
            normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225])))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in originals.items())
    save_json(out/'dataset_config.json',config)
    print('DATASET',out.resolve(),flush=True);print('SPLIT_COUNTS',config['counts'],flush=True)
    return out


if __name__=='__main__':prepare()
