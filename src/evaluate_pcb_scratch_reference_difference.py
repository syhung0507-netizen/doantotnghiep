"""Standalone clean-image subtraction experiment on 66 SIFT-success frames."""
import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo
import shutil

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchDetector
from pcb_scratch_reference_difference import (DifferenceConfig,spatial_roi,refine_translation,
    prepare_differences,detect_linear_changes)
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_opencv import ROOT,DATASET,audit,sha,read_csv,save_json,save_image,evaluate_localization

BASELINE=ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
PREVIOUS=ROOT/'results/scratch_object_filter_v2_20261110_231941_228697_722a205f'


def visualize(reference,query,H,entry,result,difference,destination):
    panels=[cv2.cvtColor(reference,cv2.COLOR_GRAY2BGR),cv2.cvtColor(query,cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(query,cv2.COLOR_GRAY2BGR),cv2.applyColorMap(np.clip(difference*4,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)]
    for line in entry['polylines']:
        xy=cv2.perspectiveTransform(np.float32(line['points'])[None],H)[0]
        cv2.polylines(panels[1],[np.rint(xy).astype(np.int32)],False,(0,220,0),4)
    for item in result['detections']:
        cv2.polylines(panels[2],[np.rint(item['polyline_canonical']).astype(np.int32)],False,(0,0,255),4)
    tiles=[]
    for title,panel in zip(['CLEAN CAMERA REFERENCE','QUERY + MANUAL GT','DIFFERENCE LINE CANDIDATES','ROBUST DIFFERENCE (display x4)'],panels):
        tile=np.full((820,768,3),235,np.uint8);tile[52:]=cv2.resize(panel,(768,768),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),1)
        cv2.putText(tile,entry['image_id']+' '+entry['label'],(8,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        tiles.append(tile)
    save_image(destination,np.hstack(tiles))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    parser.add_argument('--baseline',type=Path,default=BASELINE)
    parser.add_argument('--previous',type=Path,default=PREVIOUS)
    args=parser.parse_args();cv2.setNumThreads(4);cv2.setRNGSeed(42)
    rows,entries,protected=audit(args.dataset.resolve());byid={r['image_id']:r for r in rows}
    base=args.baseline.resolve();previous=args.previous.resolve()
    for name in ['pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']:
        if sha(ROOT/'src'/name)!=sha(base/'code_snapshot'/name):raise ValueError('Existing code changed')
    for folder in [base,previous]:protected.update({p:sha(p) for p in folder.rglob('*') if p.is_file()})
    for name,value in json.loads((base/'protected_inputs.json').read_text()).items():
        if sha(Path(name))!=value:raise ValueError('Protected baseline input changed')
    selected=[r for r in read_csv(base/'per_image.csv') if r['status']=='INSPECTED']
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'NO_SCRATCH':58,'SCRATCH':8}:
        raise ValueError('Experiment scope changed')
    cfg=DifferenceConfig();size=round(1536*cfg.analysis_scale);S=np.diag([cfg.analysis_scale,cfg.analysis_scale,1.])
    out=ROOT/'results'/f'scratch_reference_difference_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for name in ['references','frames','comparisons','predictions','candidates','code_snapshot']:(out/name).mkdir()
    for name in ['pcb_scratch_reference_difference.py','evaluate_pcb_scratch_reference_difference.py','pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']:
        shutil.copy2(ROOT/'src'/name,out/'code_snapshot'/name)
    save_json(out/'config.json',dict(difference=asdict(cfg),scope_images=66,scope_gt_lines=71,
        reference_selection='Frozen successful SIFT reference IDs from baseline, never selected from GT or detection outcome',
        actual_clean_reference_photos=True,no_dust_detection_or_filter=True,no_structure_mask=True,
        no_previous_object_filters=True,annotations_only_used_after_prediction=True,
        arms=['raw','photometric','robust'],final_arm='robust',tolerance_original_px=12.))
    print('OUTPUT',out,flush=True)
    banks={};reference_records=[]
    for refid in sorted({r['reference_id'] for r in selected}):
        row=byid[refid]
        if row['label']!='NO_SCRATCH':raise ValueError('Reference is not confirmed NO_SCRATCH')
        reference=cv2.imread(row['source_path'],0);holes,_=mounting_holes(reference)
        alignment=ScratchDetector(reference,holes)
        high_reference=cv2.warpPerspective(reference,S@alignment.reference_homography,(size,size),borderValue=255)
        banks[refid]=(alignment,high_reference)
        save_image(out/'references'/f'{refid}.png',high_reference)
        reference_records.append(dict(image_id=refid,source_path=row['source_path'],sha256=row['source_sha256'],label=row['label']))
    save_json(out/'reference_sources.json',reference_records)
    records=[];line_rows=[];all_metrics={name:[] for name in ['raw','photometric','robust']}
    for number,row in enumerate(selected,1):
        ident=row['image_id'];aligner,reference=banks[row['reference_id']]
        original=cv2.imread(row['source_path'],0)
        _,globalH,registration=aligner.align(original)
        H=S@globalH
        initial=cv2.warpPerspective(original,H,(size,size),borderValue=255)
        H,ecc=refine_translation(reference,initial,H,cfg)
        query=cv2.warpPerspective(original,H,(size,size),borderValue=255)
        roi=spatial_roi(query.shape,cfg.analysis_scale)
        maps,matched,photo=prepare_differences(reference,query,roi,cfg)
        results={};evaluations={}
        for arm in ['raw','photometric','robust']:
            result=detect_linear_changes(maps[arm],photo['noise'][arm],H,roi,cfg)
            result['evaluation']=evaluate_localization(result,entries[ident],original.shape,12.)
            results[arm]=result;evaluations[arm]=result['evaluation']
            all_metrics[arm].append(dict(image_id=ident,label=row['label'],candidates=len(result['detections']),
                self_reference=ident==row['reference_id'],**result['evaluation']))
            save_json(out/'candidates'/f'{ident}_{arm}.json',result['candidates'])
            save_image(out/'frames'/f'{ident}_difference_{arm}.png',np.clip(maps[arm],0,255).astype(np.uint8))
        final=results['robust']
        save_image(out/'frames'/f'{ident}_aligned.png',query)
        save_image(out/'frames'/f'{ident}_matched_reference.png',np.clip(matched,0,255).astype(np.uint8))
        save_image(out/'frames'/f'{ident}_binary.png',final['binary']*255)
        record=dict(image_id=ident,filename=row['filename'],label=row['label'],source_path=row['source_path'],
            reference_id=row['reference_id'],self_reference=ident==row['reference_id'],
            raw_candidates=len(results['raw']['detections']),photometric_candidates=len(results['photometric']['detections']),
            robust_candidates=len(final['detections']),gt_polylines=final['evaluation']['gt_polylines'],
            raw_covered=evaluations['raw']['detected_gt_polylines'],photometric_covered=evaluations['photometric']['detected_gt_polylines'],
            robust_covered=evaluations['robust']['detected_gt_polylines'],supported_fragments=evaluations['robust']['matched_predictions'],
            unsupported_fragments=evaluations['robust']['unsupported_predictions'],
            ecc_accepted=ecc['accepted'],ecc_correlation=ecc.get('correlation'),
            gain_median=photo['illumination']['gain_median'],offset_median=photo['illumination']['offset_median'],
            raw_threshold=results['raw']['threshold'],photometric_threshold=results['photometric']['threshold'],robust_threshold=final['threshold'])
        records.append(record)
        for index,line in enumerate(entries[ident]['polylines']):
            line_rows.append(dict(image_id=ident,polyline_index=index+1,
                length_original_px=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum()),
                raw_coverage=evaluations['raw']['gt_line_coverages'][index],
                photometric_coverage=evaluations['photometric']['gt_line_coverages'][index],
                robust_coverage=evaluations['robust']['gt_line_coverages'][index],original_gt_points=line['points']))
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],reference_id=row['reference_id'],
            homography_source_to_analysis=H.tolist(),global_registration=registration,ecc=ecc,photometric=photo,
            threshold_by_arm={a:results[a]['threshold'] for a in results},
            detections={a:results[a]['detections'] for a in results},evaluations=evaluations))
        visualize(reference,query,H,entries[ident],final,maps['robust'],out/'comparisons'/f'{ident}.png')
        print(f'{number}/66 {ident} diff candidates raw/photo/robust={record["raw_candidates"]}/{record["photometric_candidates"]}/{record["robust_candidates"]} GT={record["robust_covered"]}/{record["gt_polylines"]} ECC={ecc["accepted"]}',flush=True)
    for name,data in [('per_image.csv',records),('polyline_coverage.csv',line_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary=dict(images=66,scratch_images=8,no_scratch_images=58,gt_polylines=len(line_rows),arms={},
        previous_versions=json.loads((previous/'summary.json').read_text())['arms'],
        ecc_corrections_accepted=sum(r['ecc_accepted'] for r in records),references=reference_records,
        excluded_alignment_failures=11,excluded_gt_polylines=25,no_dust_filter=True,
        no_structure_mask=True,annotations_used_for_scoring_only=True,physical_pcb_identity_of_reference_pairs_verified=False)
    for arm,items in all_metrics.items():
        neg=[r for r in items if r['label']=='NO_SCRATCH'];pos=[r for r in items if r['label']=='SCRATCH']
        nonself=[r for r in neg if not r['self_reference']]
        summary['arms'][arm]=dict(no_scratch_false_images=sum(r['candidates']>0 for r in neg),
            no_scratch_false_candidates=sum(r['candidates'] for r in neg),gt_lines_covered=sum(r['detected_gt_polylines'] for r in pos),
            mean_gt_coverage=float(np.mean([r[f'{arm}_coverage'] for r in line_rows])),
            length_weighted_gt_coverage=float(np.average([r[f'{arm}_coverage'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
            supported_positive_fragments=sum(r['matched_predictions'] for r in pos),unsupported_positive_fragments=sum(r['unsupported_predictions'] for r in pos),
            nonself_no_scratch_images=len(nonself),nonself_false_images=sum(r['candidates']>0 for r in nonself),
            self_reference_controls=len(neg)-len(nonself))
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,value in protected.items() if sha(p)!=value]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected input changed')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
