"""66-frame ablation without creating/loading/applying any structure map."""
import argparse
import ast
import copy
import csv
import difflib
import inspect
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
from pcb_scratch_no_structure_experiment import NoStructureMaskDetector
from pcb_scratch_clean_profile_experiment import compare_clean_profile, ProfileConfig
from evaluate_pcb_scratch_opencv import (ROOT, DATASET, audit, sha, read_csv, save_json,
    save_image, evaluate_localization)
from evaluate_pcb_scratch_clean_profile import result_mask, comparison
from build_bridge_v2_candidates import mounting_holes

BASELINE=ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
CONTROL=ROOT/'results/scratch_local_mask_20261110_222402_795876_21018863'


def validate_source_delta():
    old=inspect.getsource(ScratchDetector.detect)
    new=inspect.getsource(NoStructureMaskDetector.detect)
    expected=old.replace('valid = (self.board_mask > 0) & ~self.structure_mask','valid = self.board_mask > 0').replace(
        'structure_mask=self.structure_mask, normalized=normalized,','normalized=normalized,')
    if new!=expected:raise ValueError('Unexpected detect-method change beyond structure removal')
    tree=ast.parse((ROOT/'src/pcb_scratch_no_structure_experiment.py').read_text(encoding='utf-8'))
    if any(isinstance(n,ast.Attribute) and n.attr=='structure_mask' for n in ast.walk(tree)):
        raise ValueError('Experiment still accesses a structure map')
    return ''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
        fromfile='frozen original detect',tofile='no structure detect'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=BASELINE)
    parser.add_argument('--control',type=Path,default=CONTROL)
    parser.add_argument('--dataset',type=Path,default=DATASET)
    args=parser.parse_args()
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    diff=validate_source_delta()
    base=args.baseline.resolve();control=args.control.resolve()
    for name in ['pcb_scratch_opencv.py','evaluate_pcb_scratch_opencv.py']:
        if sha(ROOT/'src'/name)!=sha(base/'code_snapshot'/name):raise ValueError('Original source changed')
    for name in ['pcb_scratch_clean_profile_experiment.py','evaluate_pcb_scratch_clean_profile.py']:
        if sha(ROOT/'src'/name)!=sha(control/'code_snapshot'/name):raise ValueError('Profile source changed')
    rows,entries,protected=audit(args.dataset.resolve());byid={r['image_id']:r for r in rows}
    for name,value in json.loads((base/'protected_inputs.json').read_text()).items():
        if sha(Path(name))!=value:raise ValueError('Baseline input changed: '+name)
    # Hash bytes for preservation only; no old structure PNG is decoded or used.
    for folder in [base,control]:protected.update({p:sha(p) for p in folder.rglob('*') if p.is_file()})
    config=json.loads((base/'config.json').read_text())
    if config['detector']!=ScratchConfig().dictionary():raise ValueError('Baseline configuration changed')
    selected=[r for r in read_csv(base/'per_image.csv') if r['status']=='INSPECTED']
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'NO_SCRATCH':58,'SCRATCH':8}:
        raise ValueError('Expected 66 aligned frames')
    out=ROOT/'results'/f'scratch_no_structure_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for folder in ['comparisons','predictions','candidate_profiles','rejections','code_snapshot']:(out/folder).mkdir()
    for name in ['pcb_scratch_no_structure_experiment.py','evaluate_pcb_scratch_no_structure.py',
        'pcb_scratch_opencv.py','pcb_scratch_clean_profile_experiment.py','evaluate_pcb_scratch_opencv.py','evaluate_pcb_scratch_clean_profile.py']:
        shutil.copy2(ROOT/'src'/name,out/'code_snapshot'/name)
    with (out/'detect_source_delta.diff').open('x',encoding='utf-8') as f:f.write(diff)
    save_json(out/'config.json',dict(baseline=str(base),control=str(control),
        detector=ScratchConfig().dictionary(),profile_post_filter=ProfileConfig().__dict__,
        structure_map_created=False,structure_map_loaded=False,structure_map_applied=False,
        remaining_guards=['spatial board ROI','saturation','unchanged clean-reference and profile filters'],
        noise_estimator='unchanged MAD formula and multiplier; all board ROI pixels, no structural pixel exclusion',
        adaptive_noise_scalars_may_differ=True,annotations_only_used_after_prediction=True))
    print('OUTPUT',out,flush=True)
    banks={}
    for refid in sorted({r['reference_id'] for r in selected}):
        reference=cv2.imread(byid[refid]['source_path'],0);holes,_=mounting_holes(reference)
        det=NoStructureMaskDetector(reference,holes)
        bank=next(b for b in config['reference_banks'] if b['reference_id']==refid)
        aligned_clean=[]
        for ident in bank['clean_images_used']:
            aligned,_,_=det.align(cv2.imread(byid[ident]['source_path'],0));aligned_clean.append(aligned)
        det.calibrate(aligned_clean)
        if not np.array_equal(det.normal_template,cv2.imread(str(base/f'clean_median_template_{refid}.png'),0)):
            raise RuntimeError('Clean median differs from control')
        if hasattr(det,'structure_mask'):raise RuntimeError('Unexpected structure-map attribute')
        banks[refid]=det
        print('CALIBRATED',refid,len(aligned_clean),'NO STRUCTURE MAP',flush=True)
    records=[];line_rows=[]
    for number,row in enumerate(selected,1):
        ident=row['image_id'];det=banks[row['reference_id']]
        original=cv2.imread(row['source_path'],0)
        result=det.detect(original,alignment=det.align(original))
        if hasattr(det,'structure_mask') or 'structure_mask' in result:raise RuntimeError('Structure map found')
        before_doc=json.loads((control/'predictions'/f'{ident}.json').read_text())
        before=copy.deepcopy(before_doc['after'])
        before_result=dict(homography=result['homography'],accepted_mask=result_mask(before),detections=before)
        first=evaluate_localization(before_result,entries[ident],original.shape,12.)
        if not np.allclose(first['gt_line_coverages'],before_doc['evaluation_after']['gt_line_coverages'],rtol=0,atol=1e-9):
            raise RuntimeError('Control GT coverage not reproduced')
        kept=[];profiles=[]
        for item in result['detections']:
            evidence=compare_clean_profile(result['aligned'],det.normal_template,item,
                result['noise_sigma_original'],det.template_noise)
            profiles.append(dict(candidate_id=item['candidate_id'],**evidence))
            if not evidence['remove_as_clean_structure']:kept.append(copy.deepcopy(item))
        after_result={**result,'detections':kept,'accepted_mask':result_mask(kept)}
        second=evaluate_localization(after_result,entries[ident],original.shape,12.)
        record=dict(image_id=ident,filename=row['filename'],label=row['label'],source_path=row['source_path'],
            control_candidates=len(before),no_structure_raw_candidates=len(result['detections']),no_structure_candidates=len(kept),
            control_gt_covered=first['detected_gt_polylines'],no_structure_gt_covered=second['detected_gt_polylines'],
            gt_polylines=first['gt_polylines'],control_supported_fragments=first['matched_predictions'],
            no_structure_supported_fragments=second['matched_predictions'],control_unsupported_fragments=first['unsupported_predictions'],
            no_structure_unsupported_fragments=second['unsupported_predictions'],
            control_noise_sigma_original=before_doc['original_noise_sigma'],
            no_structure_noise_sigma_original=result['noise_sigma_original'],
            no_structure_noise_sigma_normalized=result['noise_sigma_normalized'],
            clean_template_noise_sigma=det.template_noise,structure_map_present=False)
        records.append(record)
        for index,line in enumerate(entries[ident]['polylines']):
            length=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum())
            line_rows.append(dict(image_id=ident,polyline_index=index+1,length_original_px=length,
                coverage_before=first['gt_line_coverages'][index],coverage_after=second['gt_line_coverages'][index],
                original_gt_points=line['points']))
        comparison(result['aligned'],result['homography'],entries[ident],before,kept,out/'comparisons'/f'{ident}.png')
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],
            homography=result['homography'].tolist(),registration=result['registration'],before=before,after=kept,
            evaluation_before=first,evaluation_after=second,structure_map_present=False))
        save_json(out/'candidate_profiles'/f'{ident}.json',profiles)
        save_json(out/'rejections'/f'{ident}.json',result['candidates'])
        print(f'{number}/66 {ident}: candidates {len(before)}->{len(kept)} GT {first["detected_gt_polylines"]}->{second["detected_gt_polylines"]}',flush=True)
    for name,data in [('per_image.csv',records),('polyline_coverage.csv',line_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    neg=[r for r in records if r['label']=='NO_SCRATCH'];pos=[r for r in records if r['label']=='SCRATCH']
    summary=dict(images=66,scratch_images=8,no_scratch_images=58,gt_polylines=len(line_rows),
        false_no_scratch_images_before=sum(r['control_candidates']>0 for r in neg),
        false_no_scratch_images_after=sum(r['no_structure_candidates']>0 for r in neg),
        false_no_scratch_candidates_before=sum(r['control_candidates'] for r in neg),
        false_no_scratch_candidates_after=sum(r['no_structure_candidates'] for r in neg),
        gt_covered_before=sum(r['control_gt_covered'] for r in pos),gt_covered_after=sum(r['no_structure_gt_covered'] for r in pos),
        supported_positive_fragments_before=sum(r['control_supported_fragments'] for r in pos),
        supported_positive_fragments_after=sum(r['no_structure_supported_fragments'] for r in pos),
        unsupported_positive_fragments_before=sum(r['control_unsupported_fragments'] for r in pos),
        unsupported_positive_fragments_after=sum(r['no_structure_unsupported_fragments'] for r in pos),
        mean_gt_coverage_before=float(np.mean([r['coverage_before'] for r in line_rows])),
        mean_gt_coverage_after=float(np.mean([r['coverage_after'] for r in line_rows])),
        length_weighted_coverage_before=float(np.average([r['coverage_before'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        length_weighted_coverage_after=float(np.average([r['coverage_after'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        gt_lines_coverage_improved=sum(r['coverage_after']>r['coverage_before']+1e-9 for r in line_rows),
        gt_lines_coverage_decreased=sum(r['coverage_after']<r['coverage_before']-1e-9 for r in line_rows),
        gt_lines_dropping_below_50pct=sum(r['coverage_before']>=.5 and r['coverage_after']<.5 for r in line_rows),
        original_noise_sigma_increased=sum(r['no_structure_noise_sigma_original']>r['control_noise_sigma_original']+1e-9 for r in records),
        original_noise_sigma_decreased=sum(r['no_structure_noise_sigma_original']<r['control_noise_sigma_original']-1e-9 for r in records),
        structure_maps_created=0,structure_maps_loaded=0,structure_maps_applied=0,
        all_configured_thresholds_unchanged=True,adaptive_noise_values_recomputed_on_whole_board=True,
        excluded_alignment_failed_images=11,excluded_gt_polylines=25,control_coverage_reproduced=True)
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,value in protected.items() if sha(p)!=value]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected input changed')
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
