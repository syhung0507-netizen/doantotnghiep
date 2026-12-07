"""Publish the observed hypothesis failures separately from raw experiment data.

The explicit ID list records visual examination of all six comparison sheets;
it is not an automatic defect label and is not added to any dataset.
"""
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from experiment_independent_43_roi import ROOT,sha,dump,render
from experiment_independent_43_roi_template import ROI_FILE,CONFIG,locate,gradient

BATCH=ROOT/'results/independent_43_roi_template_20261117_185814_430059_f7e014c8'
SIFT_BATCH=ROOT/'results/independent_43_roi_20261117_185537_719069_5f2963e5'
# These have some visible pad-like support, but pad identity/precision is NOT confirmed.
UNCONFIRMED={3,4,8,9,22,26,30,36}


def main():
    raw=json.loads((BATCH/'report.json').read_text(encoding='utf-8'))
    doc=json.loads(ROI_FILE.read_text(encoding='utf-8'))
    reference=cv2.imread(raw['reference_path'],0);query=cv2.imread(raw['source_path'],0)
    cv2.setNumThreads(4)
    result=copy.deepcopy(raw['results'])
    for r in result:
        r['automatic_status']=r['status'];r['automatic_reasons']=r['reasons']
        number=int(r['roi_id'].split('_')[1])
        if number in UNCONFIRMED:
            r['status']='UNCERTAIN'
            r['reasons']=['visible_pad_like_content_but_identity_or_precision_not_confirmed']
        else:
            r['status']='FAIL'
            r['reasons']=['visual_review_of_proposal_does_not_show_required_two_pads_at_nominal_positions']
        r['review_scope']='Hypothesis image only; no user pad ground truth or solder label'
    out=BATCH/'reviewed_proposals';out.mkdir(exist_ok=False)
    render(out,Path(raw['source_path']),reference,query,doc['rois'],result)
    dump(out/'visual_review.json',dict(source_report=str(BATCH/'report.json'),
        counts={'PASS':0,'FAIL':35,'UNCERTAIN':8},results=result,
        important='FAIL rejects this proposed location, not the true ROI or PCB quality. None is confirmed by user pad annotation.'))
    write_review_csv(out,result)
    # Positive and negative controls are mathematical checks, not extra PCB data.
    d=CONFIG['search_downsample'];g=gradient(cv2.resize(reference,None,fx=d,fy=d,interpolation=cv2.INTER_AREA))
    controls=[]
    for index in [2,31]:
        r=locate(doc['rois'][index],reference,reference,g,g)
        controls.append(dict(kind='reference_identity_local_search_only',roi_id=r['roi_id'],status=r['status'],
            center_error_px=float(np.linalg.norm(np.asarray(r['source_center_xy'])-doc['rois'][index]['center_xy'])),
            score=r['context_score'],reverse_error_ref_px=r['reverse_error_ref_px'],reasons=r['reasons']))
    blank=locate(doc['rois'][2],reference,np.full_like(reference,128),np.zeros_like(g),g)
    assert blank['status']=='FAIL'
    controls.append(dict(kind='constant_negative_control',roi_id=blank['roi_id'],status=blank['status'],reasons=blank['reasons']))
    assert controls[0]['status']=='PASS' and controls[0]['center_error_px']<=3
    dump(out/'localizer_controls.json',controls)
    old=json.loads((BATCH/'protected_before.json').read_text(encoding='utf-8'))
    checks={p:sha(p)==v for p,v in old.items()};assert all(checks.values())
    assert len(result)==43 and len({r['roi_id'] for r in result})==43
    assert len(list((out/'comparisons').glob('*.jpg')))==43
    dump(out/'verification.json',dict(protected_files_unchanged=checks,comparison_count=43,
        actual_model_calls=0,camera_used=False,user_annotations_created=False,
        source_scripts_sha256={str(p):sha(p) for p in [ROOT/'src/experiment_independent_43_roi.py',
            ROOT/'src/experiment_independent_43_roi_template.py',Path(__file__)]}))
    preview=ROOT/'.source_preview_b.jpg'
    if preview.exists():preview.rename(out/'source_preview.jpg')
    print('REVIEWED',out)
    print('COUNTS PASS=0 FAIL=35 UNCERTAIN=8')


def write_review_csv(out,results):
    with (out/'visual_review.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['roi_id','status','automatic_status','context_score','peak_gap','reverse_error_ref_px',
                'source_center_xy','source_polygon_xy','reasons','automatic_reasons']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:writer.writerow({k:r.get(k,'') for k in fields})


if __name__=='__main__':main()
