"""Frozen-candidate comparison: masked / no structure / object-filtered."""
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

from pcb_scratch_candidate_filter_v2 import CandidateFilterConfig, filter_candidate
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_opencv import (ROOT, DATASET, audit, sha, read_csv, save_json,
    save_image,evaluate_localization)
from evaluate_pcb_scratch_clean_profile import result_mask

SOURCE=ROOT/'results/scratch_no_structure_20261110_224210_640032_79101ebd'


def visualize(aligned,H,entry,arms,path):
    panels=[cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR) for _ in range(4)]
    for line in entry['polylines']:
        xy=cv2.perspectiveTransform(np.float32(line['points'])[None],H)[0]
        cv2.polylines(panels[0],[np.rint(xy).astype(np.int32)],False,(0,220,0),3)
    for panel,items in zip(panels[1:],arms):
        for item in items:cv2.polylines(panel,[np.rint(item['polyline_canonical']).astype(np.int32)],False,(0,0,255),3)
    titles=['MANUAL GT','WITH STRUCTURE MASK','NO STRUCTURE MASK','NO MASK + OBJECT FILTER']
    tiles=[]
    for title,panel in zip(titles,panels):
        tile=np.full((820,768,3),235,np.uint8);tile[52:]=cv2.resize(panel,(768,768),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
        cv2.putText(tile,entry['image_id']+' '+entry['label'],(8,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        tiles.append(tile)
    save_image(path,np.hstack(tiles))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    args=parser.parse_args();cv2.setNumThreads(4)
    source=args.source.resolve()
    metadata=json.loads((source/'config.json').read_text())
    for name in ['pcb_scratch_no_structure_experiment.py','evaluate_pcb_scratch_no_structure.py',
        'pcb_scratch_opencv.py','pcb_scratch_clean_profile_experiment.py']:
        if sha(ROOT/'src'/name)!=sha(source/'code_snapshot'/name):raise ValueError('Candidate source code changed')
    rows,entries,protected=audit(args.dataset.resolve());byid={r['image_id']:r for r in rows}
    protected.update({p:sha(p) for p in source.rglob('*') if p.is_file()})
    base=Path(metadata['baseline'])
    base_rows={r['image_id']:r for r in read_csv(base/'per_image.csv')}
    selected=read_csv(source/'per_image.csv')
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'NO_SCRATCH':58,'SCRATCH':8}:
        raise ValueError('Evaluation scope differs')
    if any(base_rows[r['image_id']]['status']!='INSPECTED' for r in selected):raise ValueError('Alignment failure included')
    out=ROOT/'results'/f'scratch_object_filter_v2_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for folder in ['comparisons','predictions','decisions','code_snapshot']:(out/folder).mkdir()
    for name in ['pcb_scratch_candidate_filter_experiment.py','pcb_scratch_candidate_filter_v2.py','evaluate_pcb_scratch_candidate_filter_v2.py',
        'pcb_scratch_opencv.py','pcb_scratch_clean_profile_experiment.py','evaluate_pcb_scratch_opencv.py','evaluate_pcb_scratch_clean_profile.py']:
        shutil.copy2(ROOT/'src'/name,out/'code_snapshot'/name)
    save_json(out/'config.json',dict(source=str(source),filters=CandidateFilterConfig().__dict__,
        generator_unchanged=True,all_candidates_frozen=True,all_existing_noise_scalars_frozen=True,
        policy='structure_evidence_only; standalone geometry/continuity rejection disabled',
        position_near_or_crossing_copper_not_a_rejection_rule=True,
        no_structure_exclusion_map=True,annotation_only_used_after_decision=True,tolerance_original_px=12.))
    print('OUTPUT',out,flush=True)
    templates={};records=[];line_rows=[];candidate_rows=[]
    for number,row in enumerate(selected,1):
        ident=row['image_id'];data=json.loads((source/'predictions'/f'{ident}.json').read_text())
        original=cv2.imread(row['source_path'],0);H=np.asarray(data['homography'])
        aligned=cv2.warpPerspective(original,H,(1536,1536),borderValue=255)
        refid=base_rows[ident]['reference_id']
        if refid not in templates:templates[refid]=cv2.imread(str(base/f'clean_median_template_{refid}.png'),0)
        clean=templates[refid]
        ring_error=''
        try:
            holes,_=mounting_holes(original)
            holes=cv2.perspectiveTransform(holes[None],H)[0]
        except ValueError as exc:
            # No trusted hole => do not invent a circle-based rejection.
            holes=np.float32([[1e6,1e6]]);ring_error=str(exc)
        with_mask=copy.deepcopy(data['before']);without_mask=copy.deepcopy(data['after']);filtered=[];decisions=[]
        for item in without_mask:
            decision=filter_candidate(aligned,clean,holes,item,
                float(row['no_structure_noise_sigma_original']),float(row['clean_template_noise_sigma']))
            decisions.append(decision)
            if not decision['remove']:filtered.append(copy.deepcopy(item))
            candidate_rows.append(dict(image_id=ident,filename=row['filename'],label=row['label'],
                candidate_id=item['candidate_id'],method=item.get('source','morphology_component'),removed=decision['remove'],
                reasons=';'.join(decision['reasons']),actual_length=decision['actual_centerline_length_canonical_px'],
                actual_width=decision['width_canonical_px'],actual_length_width_ratio=decision['actual_length_width_ratio'],
                ridge_support=decision['ridge_supported_fraction'],ring_geometry=decision['ring']['geometry_matches'],
                ring_support=decision['ring']['image_ring_support'],edge_explained_fraction=decision['clean_edge']['best']['explained_fraction'],
                source_fraction_near_gt=item.get('fraction_near_manual_annotation'),polyline_original=item['polyline_original']))
        arms=[with_mask,without_mask,filtered]
        evaluations=[]
        for items in arms:
            result=dict(homography=H,accepted_mask=result_mask(items),detections=items)
            evaluations.append(evaluate_localization(result,entries[ident],original.shape,12.))
        if not np.allclose(evaluations[0]['gt_line_coverages'],data['evaluation_before']['gt_line_coverages'],rtol=0,atol=1e-9):
            raise RuntimeError('Masked control coverage differs')
        if not np.allclose(evaluations[1]['gt_line_coverages'],data['evaluation_after']['gt_line_coverages'],rtol=0,atol=1e-9):
            raise RuntimeError('No-mask coverage differs')
        for a,b in zip(evaluations[1]['gt_line_coverages'],evaluations[2]['gt_line_coverages']):
            if b>a+1e-9:raise RuntimeError('Subset filter cannot increase GT coverage')
        record=dict(image_id=ident,filename=row['filename'],label=row['label'],gt_polylines=evaluations[0]['gt_polylines'],
            masked_candidates=len(with_mask),no_mask_candidates=len(without_mask),filtered_candidates=len(filtered),
            masked_covered=evaluations[0]['detected_gt_polylines'],no_mask_covered=evaluations[1]['detected_gt_polylines'],filtered_covered=evaluations[2]['detected_gt_polylines'],
            no_mask_supported=evaluations[1]['matched_predictions'],filtered_supported=evaluations[2]['matched_predictions'],
            no_mask_unsupported=evaluations[1]['unsupported_predictions'],filtered_unsupported=evaluations[2]['unsupported_predictions'],ring_detection_error=ring_error)
        records.append(record)
        for i,line in enumerate(entries[ident]['polylines']):
            line_rows.append(dict(image_id=ident,polyline_index=i+1,
                length_original_px=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum()),
                masked_coverage=evaluations[0]['gt_line_coverages'][i],no_mask_coverage=evaluations[1]['gt_line_coverages'][i],
                filtered_coverage=evaluations[2]['gt_line_coverages'][i],original_gt_points=line['points']))
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],homography=H.tolist(),
            masked=with_mask,no_mask=without_mask,filtered=filtered,evaluations=evaluations))
        save_json(out/'decisions'/f'{ident}.json',decisions)
        visualize(aligned,H,entries[ident],arms,out/'comparisons'/f'{ident}.png')
        print(f'{number}/66 {ident}: {len(with_mask)} / {len(without_mask)} / {len(filtered)}; GT {evaluations[2]["detected_gt_polylines"]}',flush=True)
    for name,data in [('per_image.csv',records),('polyline_coverage.csv',line_rows),('candidate_decisions.csv',candidate_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    neg=[r for r in records if r['label']=='NO_SCRATCH'];pos=[r for r in records if r['label']=='SCRATCH']
    summary=dict(images=66,no_scratch_images=58,scratch_images=8,gt_polylines=len(line_rows),arms={})
    for arm in ['masked','no_mask','filtered']:
        summary['arms'][arm]=dict(no_scratch_false_images=sum(r[f'{arm}_candidates']>0 for r in neg),
            no_scratch_false_candidates=sum(r[f'{arm}_candidates'] for r in neg),
            gt_lines_covered=sum(r[f'{arm}_covered'] for r in pos),
            mean_gt_coverage=float(np.mean([r[f'{arm}_coverage'] for r in line_rows])),
            length_weighted_gt_coverage=float(np.average([r[f'{arm}_coverage'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])))
    summary.update(gt_lines_losing_coverage_vs_no_mask=sum(r['filtered_coverage']<r['no_mask_coverage']-1e-9 for r in line_rows),
        gt_lines_dropping_below_50pct=sum(r['no_mask_coverage']>=.5 and r['filtered_coverage']<.5 for r in line_rows),
        supported_fragments_before=sum(r['no_mask_supported'] for r in pos),supported_fragments_after=sum(r['filtered_supported'] for r in pos),
        unsupported_positive_fragments_before=sum(r['no_mask_unsupported'] for r in pos),unsupported_positive_fragments_after=sum(r['filtered_unsupported'] for r in pos),
        reasons_no_scratch=dict(Counter(reason for r in candidate_rows if r['label']=='NO_SCRATCH' for reason in r['reasons'].split(';') if reason)),
        reasons_scratch=dict(Counter(reason for r in candidate_rows if r['label']=='SCRATCH' for reason in r['reasons'].split(';') if reason)),
        source_candidates_total=len(candidate_rows),generator_and_noise_scalars_unchanged=True,
        controls_reproduced=True,excluded_alignment_failures=11,excluded_gt_polylines=25,
        physical_board_independence_verified=False,annotations_only_used_for_scoring=True)
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,value in protected.items() if sha(p)!=value]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected data changed')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
