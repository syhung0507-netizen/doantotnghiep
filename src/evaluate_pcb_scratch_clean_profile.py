"""Paired clean-profile post-filter experiment on the 66 SIFT-aligned frames."""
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

from pcb_scratch_opencv import ScratchConfig, ScratchDetector
from pcb_scratch_clean_profile_experiment import ProfileConfig, compare_clean_profile
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_opencv import (ROOT, DATASET, audit, sha, read_csv, save_json,
                                        save_image, evaluate_localization)

BASELINE = ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'


def result_mask(detections, shape=(1536, 1536)):
    mask = np.zeros(shape, np.uint8)
    for item in detections:
        cv2.polylines(mask, [np.rint(item['polyline_canonical']).astype(np.int32)], False,
                      1, max(1, min(10, round(item['width_px']))))
    return mask


def comparison(aligned, H, entry, before, after, path):
    panels = [cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR) for _ in range(3)]
    for line in entry['polylines']:
        xy=cv2.perspectiveTransform(np.float32(line['points'])[None], H)[0]
        cv2.polylines(panels[0], [np.rint(xy).astype(np.int32)], False, (0,220,0), 3)
    for image, items in zip(panels[1:], [before,after]):
        for item in items:
            cv2.polylines(image,[np.rint(item['polyline_canonical']).astype(np.int32)],False,(0,0,255),3)
    tiles=[]
    for title,panel in zip(['MANUAL GT','BASELINE','AFTER CLEAN PROFILE'],panels):
        tile=np.full((820,768,3),235,np.uint8);tile[52:]=cv2.resize(panel,(768,768),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
        cv2.putText(tile,entry['image_id']+' '+entry['label'],(8,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        tiles.append(tile)
    save_image(path,np.hstack(tiles))


def profile_plot(result, title, path):
    image=np.full((480,780,3),248,np.uint8)
    best=result['best'];x=np.asarray(result['transverse_distances_canonical_px'])
    # Plot raw eight-bit medians; the decision itself uses per-station centered,
    # gain-normalized shape correlation, not these averaged display curves.
    for y,color in [(best['source_profile_median'],(200,70,0)),(best['clean_profile_median'],(0,150,0))]:
        points=np.column_stack((80+(x-x.min())/(x.max()-x.min())*620,400-np.asarray(y)/255*300))
        cv2.polylines(image,[np.rint(points).astype(np.int32)],False,color,2)
        for point in points:cv2.circle(image,tuple(np.rint(point).astype(int)),4,color,-1)
    for i,text in enumerate([title,'source BLUE / clean GREEN (raw medians for display)',
          f"matched {best['matched_fraction']:.3f}; offset {best['normal_offset_canonical_px']:+.1f}; remove={result['remove_as_clean_structure']}",
          'Decision: per-station normalized shape, same polarity, two-sided ridge']):
        cv2.putText(image,text,(12,24+24*i),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
    cv2.line(image,(80,400),(700,400),(80,80,80),1)
    save_image(path,image)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=BASELINE)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    args=parser.parse_args()
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    base=args.baseline.resolve()
    for name in ['pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']:
        if sha(ROOT/'src'/name)!=sha(base/'code_snapshot'/name):
            raise ValueError('Baseline code changed; stop')
    previous=read_csv(base/'per_image.csv')
    rows,entries,protected=audit(args.dataset.resolve())
    byid={r['image_id']:r for r in rows}
    protected.update({p:sha(p) for p in base.rglob('*') if p.is_file()})
    baseline_inputs=json.loads((base/'protected_inputs.json').read_text())
    for name,value in baseline_inputs.items():
        if sha(Path(name))!=value:raise ValueError('Baseline input changed: '+name)
    config_doc=json.loads((base/'config.json').read_text())
    if config_doc['detector']!=ScratchConfig().dictionary():raise ValueError('Baseline config changed')
    selected=[r for r in previous if r['status']=='INSPECTED']
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'NO_SCRATCH':58,'SCRATCH':8}:
        raise ValueError('Evaluation scope differs')
    out=ROOT/'results'/f'scratch_clean_profile_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for name in ['comparisons','predictions','profiles','profile_plots','code_snapshot']:(out/name).mkdir()
    for name in ['pcb_scratch_clean_profile_experiment.py','evaluate_pcb_scratch_clean_profile.py','pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']:
        shutil.copy2(ROOT/'src'/name,out/'code_snapshot'/name)
    save_json(out/'config.json',dict(baseline_path=str(base),scope='66 baseline SIFT success frames only',
        baseline=ScratchConfig().dictionary(),new_profile=ProfileConfig().__dict__,
        source_candidates='frozen accepted baseline candidates; no generation, mask, geometry or dedup changes',
        tolerance_original_px=12,gt_only_used_after_profile_decision=True))
    print('OUTPUT',out,flush=True)
    banks={};records=[];candidate_rows=[];line_rows=[]
    for number,row in enumerate(selected,1):
        ident,refid=row['image_id'],row['reference_id']
        if refid not in banks:
            ref=cv2.imread(byid[refid]['source_path'],0);holes,_=mounting_holes(ref)
            det=ScratchDetector(ref,holes)
            det.normal_template=cv2.imread(str(base/f'clean_median_template_{refid}.png'),0)
            det.structure_mask=cv2.imread(str(base/f'excluded_stable_structure_{refid}.png'),0)>0
            det.board_mask=np.zeros((1536,1536),np.uint8);det.board_mask[60:-60,60:-60]=255
            det.template_noise=det.noise_sigma(det.normal_template)
            banks[refid]=det
        det=banks[refid]
        original=cv2.imread(byid[ident]['source_path'],0)
        aligned,H,registration=det.align(original)
        prior=json.loads((base/'predictions'/f'{ident}.json').read_text())
        before=copy.deepcopy(prior['detections']);after=[];decisions=[]
        noise=det.noise_sigma(aligned)
        for item in before:
            evidence=compare_clean_profile(aligned,det.normal_template,item,noise,det.template_noise)
            decision=dict(candidate_id=item['candidate_id'],**evidence)
            decisions.append(decision)
            if not evidence['remove_as_clean_structure']:after.append(copy.deepcopy(item))
            profile_plot(evidence,ident+' / '+str(item['candidate_id']),out/'profile_plots'/f'{ident}__{item["candidate_id"]}.png')
            candidate_rows.append(dict(image_id=ident,filename=row['filename'],label=row['label'],candidate_id=item['candidate_id'],
                method=item.get('source','morphology_component'),removed=evidence['remove_as_clean_structure'],
                best_clean_match_fraction=evidence['best']['matched_fraction'],best_offset=evidence['best']['normal_offset_canonical_px'],
                median_correlation=evidence['best']['median_shape_correlation'],
                baseline_fraction_near_gt=item.get('fraction_near_manual_annotation'),
                polyline_original=item['polyline_original']))
        before_result=dict(accepted_mask=result_mask(before),homography=H,detections=before)
        after_result=dict(accepted_mask=result_mask(after),homography=H,detections=after)
        first=evaluate_localization(before_result,entries[ident],original.shape,12.)
        second=evaluate_localization(after_result,entries[ident],original.shape,12.)
        expected=json.loads(row['gt_line_coverages'])
        if not np.allclose(first['gt_line_coverages'],expected,rtol=0,atol=1e-9):
            raise RuntimeError('Reconstructed baseline coverage differs; stop '+ident)
        if len(after)>len(before):raise RuntimeError('Post-filter cannot add candidates')
        record=dict(image_id=ident,filename=row['filename'],label=row['label'],
            before_candidates=len(before),after_candidates=len(after),removed=len(before)-len(after),
            gt_polylines=first['gt_polylines'],before_covered=first['detected_gt_polylines'],after_covered=second['detected_gt_polylines'],
            before_matched_fragments=first['matched_predictions'],after_matched_fragments=second['matched_predictions'],
            before_unsupported=first['unsupported_predictions'],after_unsupported=second['unsupported_predictions'])
        records.append(record)
        for index,line in enumerate(entries[ident]['polylines']):
            length=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum())
            a,b=first['gt_line_coverages'][index],second['gt_line_coverages'][index]
            line_rows.append(dict(image_id=ident,polyline_index=index+1,length_original_px=length,before_coverage=a,after_coverage=b,coverage_lost=a-b))
        save_json(out/'profiles'/f'{ident}.json',decisions)
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],before=before,after=after,
            homography_original_to_canonical=H.tolist(),registration=registration,evaluation_before=first,evaluation_after=second))
        comparison(aligned,H,entries[ident],before,after,out/'comparisons'/f'{ident}.png')
        print(f'{number}/66 {ident}: {len(before)} -> {len(after)}; covered {first["detected_gt_polylines"]} -> {second["detected_gt_polylines"]}',flush=True)
    for name,data in [('per_image.csv',records),('candidate_decisions.csv',candidate_rows),('polyline_coverage.csv',line_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    pos=[r for r in records if r['label']=='SCRATCH'];neg=[r for r in records if r['label']=='NO_SCRATCH']
    matched_removed=[r for r in candidate_rows if r['removed'] and r['label']=='SCRATCH' and (r['baseline_fraction_near_gt'] or 0)>=.5]
    summary=dict(images=66,no_scratch_images=58,scratch_images=8,gt_polylines=len(line_rows),
        no_scratch_false_candidates_before=sum(r['before_candidates'] for r in neg),
        no_scratch_false_candidates_after=sum(r['after_candidates'] for r in neg),
        no_scratch_false_images_before=sum(r['before_candidates']>0 for r in neg),
        no_scratch_false_images_after=sum(r['after_candidates']>0 for r in neg),
        gt_lines_covered_before=sum(r['before_covered'] for r in pos),gt_lines_covered_after=sum(r['after_covered'] for r in pos),
        gt_supported_fragments_before=sum(r['before_matched_fragments'] for r in pos),gt_supported_fragments_after=sum(r['after_matched_fragments'] for r in pos),
        gt_supported_fragments_removed=matched_removed,
        gt_lines_losing_any_coverage=sum(r['coverage_lost']>1e-9 for r in line_rows),
        gt_lines_dropping_below_50pct=sum(r['before_coverage']>=.5 and r['after_coverage']<.5 for r in line_rows),
        mean_gt_coverage_before=float(np.mean([r['before_coverage'] for r in line_rows])),
        mean_gt_coverage_after=float(np.mean([r['after_coverage'] for r in line_rows])),
        length_weighted_coverage_before=float(np.average([r['before_coverage'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        length_weighted_coverage_after=float(np.average([r['after_coverage'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        baseline_coverage_reproduced_exactly=True,excluded_alignment_failed_images=11,excluded_gt_polylines=25,
        full_physical_scratch_false_rejection_count_known=False,
        note='Fragment removal and lost GT coverage are proxies; centerline annotations do not prove physical identity of every predicted fragment.')
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,value in protected.items() if sha(p)!=value]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed,old_code_unchanged=True))
    if changed:raise RuntimeError('Protected inputs changed')
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
