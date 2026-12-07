"""Evaluate a single-image, trace-relative normal-profile model versus V2."""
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

from pcb_scratch_trace_reference_multitone import (TraceReferenceConfig,TraceReferenceError,
    analyze_trace_reference,detect_trace_anomaly_lines)
from evaluate_pcb_scratch_opencv import ROOT,DATASET,audit,sha,read_csv,save_json,save_image,evaluate_localization,sample_line

V2=ROOT/'results/scratch_object_filter_v2_20261110_231941_228697_722a205f'


def visualize(query,H,entry,model,result,path):
    regions=cv2.cvtColor(query,cv2.COLOR_GRAY2BGR)
    regions[model['context_geometry']]=(regions[model['context_geometry']]*.75+np.array([90,90,0])*.25).astype(np.uint8)
    regions[model['trace_surfaces']]=(regions[model['trace_surfaces']]*.5+np.array([0,190,0])*.5).astype(np.uint8)
    gt=cv2.cvtColor(query,cv2.COLOR_GRAY2BGR);pred=gt.copy()
    for line in entry['polylines']:
        points=cv2.perspectiveTransform(np.float32(line['points'])[None],H)[0]
        cv2.polylines(gt,[np.rint(points).astype(np.int32)],False,(0,220,0),4)
    for item in result['detections']:
        cv2.polylines(pred,[np.rint(item['polyline_canonical']).astype(np.int32)],False,(0,0,255),4)
    score=cv2.applyColorMap(np.clip(model['score']*4,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
    tiles=[]
    for title,panel in zip(['TRACE HYPOTHESES + NEIGHBOR ROI','QUERY + MANUAL GT','TRACE-RELATIVE ANOMALY LINES','ANOMALY SCORE (display x4)'],[regions,gt,pred,score]):
        tile=np.full((820,768,3),235,np.uint8);tile[52:]=cv2.resize(panel,(768,768),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1)
        cv2.putText(tile,entry['image_id']+' '+entry['label'],(8,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        tiles.append(tile)
    save_image(path,np.hstack(tiles))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    parser.add_argument('--baseline',type=Path,default=V2)
    args=parser.parse_args();cv2.setNumThreads(4)
    rows,entries,protected=audit(args.dataset.resolve());byid={r['image_id']:r for r in rows}
    baseline=args.baseline.resolve();selected=read_csv(baseline/'per_image.csv')
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'NO_SCRATCH':58,'SCRATCH':8}:
        raise ValueError('Expected exactly 66 previously aligned frames')
    protected.update({p:sha(p) for p in baseline.rglob('*') if p.is_file()})
    config=TraceReferenceConfig();size=round(1536*config.analysis_scale);S=np.diag([config.analysis_scale,config.analysis_scale,1.])
    out=ROOT/'results'/f'scratch_trace_reference_multitone_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for folder in ['frames','comparisons','models','predictions','candidates','code_snapshot']:(out/folder).mkdir()
    for name in ['pcb_scratch_trace_reference.py','pcb_scratch_trace_reference_multitone.py','evaluate_pcb_scratch_trace_reference_multitone.py','pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']:
        shutil.copy2(ROOT/'src'/name,out/'code_snapshot'/name)
    save_json(out/'config.json',dict(parameters=asdict(config),baseline=str(baseline),
        image_inputs='one query camera BMP per frame; no clean/reference photo is loaded',
        alignment='reuse verified cached source-to-PCB transform only',
        no_clean_photo_subtraction=True,no_dust_classifier=True,no_direction_based_rejection=True,
        reference_policy='ROI-weighted illumination and separately normalized broad high-tone structures',
        annotations_used_after_prediction_only=True,reference_regions_are_geometric_hypotheses=True,
        tolerance_original_px=12.))
    print('OUTPUT',out,flush=True)
    records=[];line_rows=[]
    for number,base in enumerate(selected,1):
        ident=base['image_id'];row=byid[ident]
        cached=json.loads((baseline/'predictions'/f'{ident}.json').read_text())
        H=S@np.asarray(cached['homography'])
        original=cv2.imread(row['source_path'],0)
        image=cv2.warpPerspective(original,H,(size,size),borderValue=255)
        record=dict(image_id=ident,filename=Path(row['source_path']).name,label=row['label'],source_path=row['source_path'],
            status='UNINSPECTABLE_REFERENCE',error='',v2_candidates=int(base['filtered_candidates']),candidates=0,
            gt_polylines=len(entries[ident]['polylines']),v2_covered=int(base['filtered_covered']),covered=0,
            supported_fragments=0,unsupported_fragments=0,trace_components=0,reference_context_fraction=0.,unmodeled_trace_fraction=1.)
        try:
            model=analyze_trace_reference(image,config)
            board=np.zeros(image.shape,bool);border=round(60*config.analysis_scale);board[border:-border,border:-border]=True
            # The score is zero where no reference is reliable. Geometric
            # extraction may bridge only short gaps; trace pixels aren't banned.
            result=detect_trace_anomaly_lines(model['score'],model['noise'],H,board,config)
            evaluation=evaluate_localization(result,entries[ident],original.shape,12.)
            record.update(status='ANALYZED',candidates=len(result['detections']),covered=evaluation['detected_gt_polylines'],
                supported_fragments=evaluation['matched_predictions'],unsupported_fragments=evaluation['unsupported_predictions'],
                trace_components=sum(c['trace_like_hypothesis'] for c in model['components']),
                reference_context_fraction=model['reference_context_fraction'],unmodeled_trace_fraction=model['unmodeled_trace_fraction'])
            save_image(out/'frames'/f'{ident}_aligned.png',image)
            save_image(out/'frames'/f'{ident}_trace_hypotheses.png',model['trace_surfaces'].astype(np.uint8)*255)
            save_image(out/'frames'/f'{ident}_context_geometry.png',model['context_geometry'].astype(np.uint8)*255)
            save_image(out/'frames'/f'{ident}_context_reliable.png',model['context'].astype(np.uint8)*255)
            save_image(out/'frames'/f'{ident}_normal_profile_model.png',np.clip(model['normal_model'],0,255).astype(np.uint8))
            save_image(out/'frames'/f'{ident}_anomaly_score.png',np.clip(model['score'],0,255).astype(np.uint8))
            save_image(out/'frames'/f'{ident}_binary.png',result['binary']*255)
            save_json(out/'models'/f'{ident}.json',dict(reference_units=model['reference_units'],components=model['components'],
                profile_median=model['profile_median'],profile_sigma=model['profile_sigma'],profile_samples=model['profile_sample_counts'],
                reference_context_fraction=model['reference_context_fraction'],noise=model['noise'],anomaly_threshold=result['threshold'],
                separated_high_material_regions=model['separated_high_material_regions'],upper_material_threshold=model['upper_material_threshold'],
                no_clean_photo_used=True))
            save_json(out/'candidates'/f'{ident}.json',result['candidates'])
            visualize(image,H,entries[ident],model,result,out/'comparisons'/f'{ident}.png')
        except TraceReferenceError as exc:
            record['error']=str(exc)
            evaluation=dict(gt_line_coverages=[0.]*len(entries[ident]['polylines']))
            result=dict(detections=[])
            tile=cv2.resize(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR),(1200,1200))
            cv2.putText(tile,ident+' NO RELIABLE TRACE REFERENCE / NO VERDICT',(15,40),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
            save_image(out/'comparisons'/f'{ident}.png',tile)
        for index,line in enumerate(entries[ident]['polylines']):
            points=sample_line(line['points']);mapped=cv2.perspectiveTransform(points[None],H)[0]
            ix=np.clip(np.rint(mapped[:,0]).astype(int),0,size-1);iy=np.clip(np.rint(mapped[:,1]).astype(int),0,size-1)
            line_rows.append(dict(image_id=ident,polyline_index=index+1,
                length_original_px=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum()),
                v2_coverage=cached['evaluations'][2]['gt_line_coverages'][index],
                trace_reference_coverage=evaluation['gt_line_coverages'][index],
                reliable_reference_fraction=float(np.mean(model['context'][iy,ix])) if record['status']=='ANALYZED' else 0.,
                original_gt_points=line['points']))
        records.append(record)
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],homography=H.tolist(),status=record['status'],
            error=record['error'],detections=result['detections'],evaluation=evaluation,no_clean_photo_used=True))
        print(f'{number}/66 {ident} {record["status"]} traces={record["trace_components"]} candidates={record["candidates"]} GT={record["covered"]}/{record["gt_polylines"]} context={record["reference_context_fraction"]:.2f}',flush=True)
    for name,data in [('per_image.csv',records),('polyline_coverage.csv',line_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    neg=[r for r in records if r['label']=='NO_SCRATCH'];pos=[r for r in records if r['label']=='SCRATCH']
    summary=dict(images=66,scratch_images=8,no_scratch_images=58,gt_polylines=len(line_rows),
        no_scratch_false_images=sum(r['candidates']>0 for r in neg),no_scratch_false_candidates=sum(r['candidates'] for r in neg),
        gt_lines_covered=sum(r['covered'] for r in pos),
        mean_gt_coverage=float(np.mean([r['trace_reference_coverage'] for r in line_rows])),
        length_weighted_gt_coverage=float(np.average([r['trace_reference_coverage'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        supported_positive_fragments=sum(r['supported_fragments'] for r in pos),unsupported_positive_fragments=sum(r['unsupported_fragments'] for r in pos),
        gt_lines_coverage_improved_vs_v2=sum(r['trace_reference_coverage']>r['v2_coverage']+1e-9 for r in line_rows),
        gt_lines_coverage_decreased_vs_v2=sum(r['trace_reference_coverage']<r['v2_coverage']-1e-9 for r in line_rows),
        former_covered_lines_lost=sum(r['v2_coverage']>=.5 and r['trace_reference_coverage']<.5 for r in line_rows),
        gt_lines_with_less_than_half_reliable_context=sum(r['reliable_reference_fraction']<.5 for r in line_rows),
        analyzed_images=sum(r['status']=='ANALYZED' for r in records),
        uninspectable_no_scratch=[r['image_id'] for r in neg if r['status']!='ANALYZED'],
        uninspectable_scratch=[r['image_id'] for r in pos if r['status']!='ANALYZED'],
        no_clean_photo_loaded=True,no_clean_photo_subtraction=True,no_dust_filter=True,
        no_prediction_of_clean_board=True,excluded_alignment_failures=11,excluded_gt_polylines=25,
        previous_v2=json.loads((baseline/'summary.json').read_text())['arms']['filtered'])
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,value in protected.items() if sha(p)!=value]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected input changed')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
