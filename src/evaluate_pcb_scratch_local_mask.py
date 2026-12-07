"""Evaluate local-mask opening with the same clean-profile filter on both arms."""
import argparse
import copy
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo
import shutil

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig
from pcb_scratch_local_mask_experiment import LocalMaskDetector, LocalMaskConfig
from pcb_scratch_clean_profile_experiment import ProfileConfig, compare_clean_profile
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_opencv import (ROOT, DATASET, audit, sha, read_csv, save_json,
    save_image, sample_line, evaluate_localization)
from evaluate_pcb_scratch_clean_profile import result_mask

BASELINE = ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
PROFILE_CONTROL = ROOT/'results/scratch_clean_profile_20261110_215722_259817_79bf6e80'


def profile_filter(result, detector):
    kept, decisions = [], []
    for item in result['detections']:
        evidence = compare_clean_profile(result['aligned'], detector.normal_template, item,
            result['noise_sigma_original'], detector.template_noise)
        decisions.append(dict(candidate_id=item['candidate_id'], **evidence))
        if not evidence['remove_as_clean_structure']:
            kept.append(copy.deepcopy(item))
    return {**result, 'detections': kept, 'accepted_mask': result_mask(kept)}, decisions


def visualize(first, second, meta, entry, destination):
    panels = [cv2.cvtColor(first['aligned'], cv2.COLOR_GRAY2BGR) for _ in range(4)]
    for line in entry['polylines']:
        points = cv2.perspectiveTransform(np.float32(line['points'])[None], first['homography'])[0]
        cv2.polylines(panels[0], [np.rint(points).astype(np.int32)], False, (0,220,0), 3)
        cv2.polylines(panels[3], [np.rint(points).astype(np.int32)], False, (0,220,0), 2)
    for panel, result in zip(panels[1:3], [first,second]):
        for item in result['detections']:
            cv2.polylines(panel,[np.rint(item['polyline_canonical']).astype(np.int32)],False,(0,0,255),3)
    # Gray tint = original structure mask. Cyan = locally reopened pixels.
    masked = meta['original_mask']
    panels[3][masked] = (panels[3][masked]*.5+np.array([100,100,100])*.5).astype(np.uint8)
    panels[3][meta['opening']] = (255,255,0)
    tiles=[]
    titles=['MANUAL GT','FIXED MASK + CLEAN PROFILE','LOCAL MASK + SAME PROFILE','MASK: OPENED CYAN / GT GREEN']
    for title,panel in zip(titles,panels):
        tile=np.full((820,768,3),235,np.uint8);tile[52:]=cv2.resize(panel,(768,768),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),1)
        cv2.putText(tile,entry['image_id']+' '+entry['label'],(8,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        tiles.append(tile)
    save_image(destination,np.hstack(tiles))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=BASELINE)
    parser.add_argument('--profile-control',type=Path,default=PROFILE_CONTROL)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    parser.add_argument('--anchor-evidence',choices=['raw_anomaly','native_ridge'],default='native_ridge')
    args=parser.parse_args()
    local_settings=LocalMaskConfig(anchor_evidence=args.anchor_evidence)
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    base=args.baseline.resolve();profile_control=args.profile_control.resolve()
    for folder,names in [(base,['pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']),
        (profile_control,['pcb_scratch_clean_profile_experiment.py','evaluate_pcb_scratch_clean_profile.py'])]:
        for name in names:
            if sha(ROOT/'src'/name)!=sha(folder/'code_snapshot'/name):
                raise ValueError('Control source changed: '+name)
    rows,entries,protected=audit(args.dataset.resolve())
    byid={r['image_id']:r for r in rows}
    for folder in [base,profile_control]:
        protected.update({p:sha(p) for p in folder.rglob('*') if p.is_file()})
    for name,expected in json.loads((base/'protected_inputs.json').read_text()).items():
        if sha(Path(name))!=expected:raise ValueError('Baseline input changed: '+name)
    config=json.loads((base/'config.json').read_text())
    if config['detector']!=ScratchConfig().dictionary():raise ValueError('Detector config changed')
    previous=read_csv(base/'per_image.csv');old_byid={r['image_id']:r for r in previous}
    selected=[r for r in previous if r['status']=='INSPECTED']
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'NO_SCRATCH':58,'SCRATCH':8}:
        raise ValueError('Wrong experiment scope')
    out=ROOT/'results'/f'scratch_local_mask_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for name in ['comparisons','predictions','seeds','masks','code_snapshot']:(out/name).mkdir()
    for name in ['pcb_scratch_local_mask_experiment.py','evaluate_pcb_scratch_local_mask.py',
        'pcb_scratch_opencv.py','pcb_scratch_clean_profile_experiment.py','evaluate_pcb_scratch_opencv.py','evaluate_pcb_scratch_clean_profile.py']:
        shutil.copy2(ROOT/'src'/name,out/'code_snapshot'/name)
    save_json(out/'config.json',dict(baseline=str(base),profile_control=str(profile_control),
        detector=ScratchConfig().dictionary(),clean_profile=ProfileConfig().__dict__,local_mask=local_settings.__dict__,
        scope='66 aligned frames only',gt_only_used_after_detection=True,noise_support_frozen_to_original_mask=True,
        both_arms_use_same_clean_profile_post_filter=True))
    print('OUTPUT',out,flush=True)
    banks={}
    for refid in sorted({r['reference_id'] for r in selected}):
        reference=cv2.imread(byid[refid]['source_path'],0);holes,_=mounting_holes(reference)
        det=LocalMaskDetector(reference,holes)
        bank=next(b for b in config['reference_banks'] if b['reference_id']==refid)
        clean=[]
        for ident in bank['clean_images_used']:
            aligned,_,_=det.align(cv2.imread(byid[ident]['source_path'],0));clean.append(aligned)
        det.calibrate(clean)
        if (not np.array_equal(det.normal_template,cv2.imread(str(base/f'clean_median_template_{refid}.png'),0)) or
            not np.array_equal(det.structure_mask,cv2.imread(str(base/f'excluded_stable_structure_{refid}.png'),0)>0)):
            raise RuntimeError('Recreated clean template/mask differs from baseline')
        det.freeze_original_mask();banks[refid]=det
        print('CALIBRATED',refid,len(clean),flush=True)
    records=[];line_rows=[]
    for number,row in enumerate(selected,1):
        ident=row['image_id'];det=banks[row['reference_id']]
        original=cv2.imread(row['source_path'],0)
        old_raw,new_raw,meta=det.detect_local_mask(original,alignment=det.align(original),settings=local_settings)
        expected=json.loads((base/'predictions'/f'{ident}.json').read_text())['detections']
        actual=old_raw['detections']
        if len(expected)!=len(actual) or any(str(a['candidate_id'])!=str(b['candidate_id']) or
            not np.allclose(a['polyline_original'],b['polyline_original'],rtol=0,atol=1e-5)
            for a,b in zip(expected,actual)):
            raise RuntimeError('Reexecuted baseline predictions differ: '+ident)
        for key in ['noise_sigma_original','noise_sigma_normalized']:
            if old_raw[key]!=new_raw[key]:raise RuntimeError('Noise threshold drift: '+ident)
        if np.count_nonzero(meta['opening'])>np.count_nonzero(meta['original_mask'])*.05:
            raise RuntimeError('Opening budget violated')
        if np.any(meta['opening'] & ~meta['original_mask']):raise RuntimeError('Opening outside original mask')
        before,before_profiles=profile_filter(old_raw,det)
        after,after_profiles=profile_filter(new_raw,det)
        orig_eval=evaluate_localization(old_raw,entries[ident],original.shape,12.)
        first=evaluate_localization(before,entries[ident],original.shape,12.)
        second=evaluate_localization(after,entries[ident],original.shape,12.)
        control=json.loads((profile_control/'predictions'/f'{ident}.json').read_text())
        if (len(before['detections'])!=len(control['after']) or
            not np.allclose(first['gt_line_coverages'],control['evaluation_after']['gt_line_coverages'],rtol=0,atol=1e-9)):
            raise RuntimeError('Fixed-mask profile control differs: '+ident)
        if not np.allclose(orig_eval['gt_line_coverages'],json.loads(row['gt_line_coverages']),rtol=0,atol=1e-9):
            raise RuntimeError('Original baseline coverage differs')
        opened=int(np.count_nonzero(meta['opening']));mask_pixels=int(np.count_nonzero(meta['original_mask']))
        record=dict(image_id=ident,filename=row['filename'],label=row['label'],
            original_candidates=len(old_raw['detections']),fixed_mask_candidates=len(before['detections']),local_mask_candidates=len(after['detections']),
            local_raw_candidates=len(new_raw['detections']),gt_polylines=first['gt_polylines'],
            fixed_gt_covered=first['detected_gt_polylines'],local_gt_covered=second['detected_gt_polylines'],
            fixed_matched_fragments=first['matched_predictions'],local_matched_fragments=second['matched_predictions'],
            fixed_unsupported=first['unsupported_predictions'],local_unsupported=second['unsupported_predictions'],
            original_mask_pixels=mask_pixels,opened_pixels=opened,opened_fraction=opened/max(1,mask_pixels),
            admitted_corridors=sum(s['accepted'] for s in meta['seeds']))
        records.append(record)
        for index,line in enumerate(entries[ident]['polylines']):
            points=sample_line(line['points']);mapped=cv2.perspectiveTransform(points[None],old_raw['homography'])[0]
            ix=np.clip(np.rint(mapped[:,0]).astype(int),0,1535);iy=np.clip(np.rint(mapped[:,1]).astype(int),0,1535)
            oldblocked=float(np.mean(meta['original_mask'][iy,ix]));newblocked=float(np.mean(meta['modified_mask'][iy,ix]))
            length=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum())
            line_rows.append(dict(image_id=ident,polyline_index=index+1,length_original_px=length,
                coverage_before=first['gt_line_coverages'][index],coverage_after=second['gt_line_coverages'][index],
                masked_fraction_before=oldblocked,masked_fraction_after=newblocked,
                original_gt_points=line['points']))
        save_image(out/'masks'/f'{ident}_opening.png',meta['opening'].astype(np.uint8)*255)
        save_image(out/'masks'/f'{ident}_remaining.png',meta['modified_mask'].astype(np.uint8)*255)
        save_json(out/'seeds'/f'{ident}.json',meta['seeds'])
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],
            homography=old_raw['homography'].tolist(),registration=old_raw['registration'],before=before['detections'],after=after['detections'],
            original_noise_sigma=old_raw['noise_sigma_original'],modified_noise_sigma=new_raw['noise_sigma_original'],
            evaluation_before=first,evaluation_after=second,profiles_before=before_profiles,profiles_after=after_profiles))
        visualize(before,after,meta,entries[ident],out/'comparisons'/f'{ident}.png')
        print(f'{number}/66 {ident} opening={opened} candidates {record["fixed_mask_candidates"]}->{record["local_mask_candidates"]} GT {record["fixed_gt_covered"]}->{record["local_gt_covered"]}',flush=True)
    for name,data in [('per_image.csv',records),('polyline_comparison.csv',line_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    pos=[r for r in records if r['label']=='SCRATCH'];neg=[r for r in records if r['label']=='NO_SCRATCH']
    summary=dict(images=66,scratch_images=8,no_scratch_images=58,gt_polylines=len(line_rows),
        original_no_scratch_false_candidates=sum(r['original_candidates'] for r in neg),
        fixed_no_scratch_false_candidates=sum(r['fixed_mask_candidates'] for r in neg),
        local_no_scratch_false_candidates=sum(r['local_mask_candidates'] for r in neg),
        fixed_no_scratch_false_images=sum(r['fixed_mask_candidates']>0 for r in neg),
        local_no_scratch_false_images=sum(r['local_mask_candidates']>0 for r in neg),
        gt_covered_before=sum(r['fixed_gt_covered'] for r in pos),gt_covered_after=sum(r['local_gt_covered'] for r in pos),
        supported_fragments_before=sum(r['fixed_matched_fragments'] for r in pos),supported_fragments_after=sum(r['local_matched_fragments'] for r in pos),
        unsupported_positive_fragments_before=sum(r['fixed_unsupported'] for r in pos),unsupported_positive_fragments_after=sum(r['local_unsupported'] for r in pos),
        mean_gt_coverage_before=float(np.mean([r['coverage_before'] for r in line_rows])),
        mean_gt_coverage_after=float(np.mean([r['coverage_after'] for r in line_rows])),
        length_weighted_gt_coverage_before=float(np.average([r['coverage_before'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        length_weighted_gt_coverage_after=float(np.average([r['coverage_after'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        gt_lines_coverage_improved=sum(r['coverage_after']>r['coverage_before']+1e-9 for r in line_rows),
        gt_lines_coverage_decreased=sum(r['coverage_after']<r['coverage_before']-1e-9 for r in line_rows),
        gt_lines_at_least_half_masked_before=sum(r['masked_fraction_before']>=.5 for r in line_rows),
        gt_lines_at_least_half_masked_after=sum(r['masked_fraction_after']>=.5 for r in line_rows),
        gt_lines_mask_occlusion_reduced=sum(r['masked_fraction_after']<r['masked_fraction_before']-1e-9 for r in line_rows),
        median_gt_masked_fraction_before=float(np.median([r['masked_fraction_before'] for r in line_rows])),
        median_gt_masked_fraction_after=float(np.median([r['masked_fraction_after'] for r in line_rows])),
        frames_with_local_opening=sum(r['opened_pixels']>0 for r in records),total_opened_pixels=sum(r['opened_pixels'] for r in records),
        maximum_frame_opening_fraction=max(r['opened_fraction'] for r in records),
        original_and_profile_controls_reproduced=True,noise_support_and_all_baseline_thresholds_unchanged=True,
        excluded_failed_alignment_images=11,annotations_only_used_for_evaluation=True)
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,value in protected.items() if sha(p)!=value]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected input changed')
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
