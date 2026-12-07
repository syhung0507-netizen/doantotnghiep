"""Second offline B experiment: independent, masked multiscale context search.

No mounting-hole calls, no global alignment, no camera reports read.
Templates exclude the inspected pair and the four reference corner patches.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from experiment_independent_43_roi import ROOT,ROI_FILE,SOURCE_NAME,COLORS,sha,dump,mapped,render

CONFIG=dict(search_downsample=.20,context_ref_px=100,exclude_pair_margin_px=10,
    source_scales=[.55,.65,.75,.85,.95,1.05,1.15,1.25],angles_deg=[-8,0,8],
    fine_scale_offsets=[-.05,-.025,0,.025,.05],fine_angle_offsets=[-4,-2,0,2,4],
    min_context_score=.50,min_endpoint_score=.35,min_competing_peak_gap=.08,
    competing_location_radius_source_px=50,reverse_tolerance_ref_px=12,
    min_mask_search_pixels=180,corner_exclusion_ref_px=420,
    max_neighbour_disagreement_ref_px=12,seed=42)


def gradient(image):
    gray=cv2.GaussianBlur(image,(3,3),0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))


def scores(image,template,mask):
    if np.count_nonzero(mask)<CONFIG['min_mask_search_pixels'] or np.std(template[mask>0])<1e-6:
        return None
    if image.shape[0]<template.shape[0] or image.shape[1]<template.shape[1]:return None
    result=cv2.matchTemplate(image,template,cv2.TM_CCOEFF_NORMED,mask=mask)
    return np.clip(np.nan_to_num(result,nan=-1.,posinf=-1.,neginf=-1.),-1,1)


def variant(patch,mask,scale,angle):
    h,w=patch.shape;M=cv2.getRotationMatrix2D((0,0),angle,scale*CONFIG['search_downsample'])
    points=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],float)
    bounds=points@M[:,:2].T;lo=np.floor(bounds.min(0));hi=np.ceil(bounds.max(0))
    M[:,2]-=lo
    size=tuple((hi-lo+1).astype(int))
    template=cv2.warpAffine(patch,M,size,flags=cv2.INTER_LINEAR,borderValue=0)
    cm=cv2.warpAffine(mask,M,size,flags=cv2.INTER_NEAREST,borderValue=0)
    return template,cm,M


def correlation(a,b,mask):
    x,y=a[mask>0],b[mask>0]
    if len(x)<100 or min(x.std(),y.std())<1e-6:return -1.
    value=float(np.corrcoef(x,y)[0,1])
    return value if np.isfinite(value) else -1.


def locate(roi,reference,query,qgradient,refgradient):
    c=CONFIG;d=c['search_downsample'];p=np.asarray(roi['polygon_xy'])
    lo=np.maximum(0,np.floor(p.min(0)).astype(int)-c['context_ref_px'])
    hi=np.minimum(reference.shape[::-1],np.ceil(p.max(0)).astype(int)+c['context_ref_px']+1)
    x,y=lo;xx,yy=hi;patch=gradient(reference[y:yy,x:xx]);mask=np.full(patch.shape,255,np.uint8)
    cv2.fillPoly(mask,[np.rint(p-lo).astype(np.int32)],0)
    mask=cv2.erode(mask,np.ones((21,21),np.uint8))
    gy,gx=np.mgrid[y:yy,x:xx];k=c['corner_exclusion_ref_px'];h,w=reference.shape
    mask[((gx<k)|(gx>=w-k))&((gy<k)|(gy>=h-k))]=0
    result=dict(roi_id=roi['id'],status='FAIL',reasons=[],source_polygon_xy=None,H_reference_to_source=None,
        context_mask_pixels=int(np.count_nonzero(mask)),method='independent masked multiscale template; no holes or global H')
    candidates=[]
    def search(scale,angle,area=None,top=1):
        template,cm,M=variant(patch,mask,scale,angle)
        if area is None:origin=np.array([0,0]);image=qgradient
        else:
            ax,ay,bx,by=area;origin=np.array([ax,ay]);image=qgradient[ay:by,ax:bx]
        scoremap=scores(image,template,cm)
        if scoremap is None:return []
        found=[]
        for _ in range(top):
            _,value,_,position=cv2.minMaxLoc(scoremap)
            if value<=-1:break
            position=np.asarray(position)+origin
            H=np.vstack([M,[0,0,1.]])
            H[:2,2]+=position
            H=np.diag([1/d,1/d,1.])@H@np.array([[1,0,-x],[0,1,-y],[0,0,1.]])
            center=mapped([roi['center_xy']],H)[0]
            found.append(dict(score=float(value),scale=scale,angle=angle,H=H,center=center))
            px,py=(position-origin).astype(int);radius=int(np.ceil(c['competing_location_radius_source_px']*d))
            cv2.rectangle(scoremap,(max(0,px-radius),max(0,py-radius)),(min(scoremap.shape[1]-1,px+radius),min(scoremap.shape[0]-1,py+radius)),-1,-1)
        return found
    for scale in c['source_scales']:
        for angle in c['angles_deg']:candidates+=search(scale,angle,top=3)
    if not candidates:
        result['reasons']=['insufficient_visible_template_context'];return result
    candidates.sort(key=lambda a:a['score'],reverse=True);coarse=candidates[0]
    # Refine around the best two spatially distinct hypotheses, not around holes.
    seeds=[coarse]
    alternative=next((a for a in candidates if np.linalg.norm(a['center']-coarse['center'])>c['competing_location_radius_source_px']),None)
    if alternative is not None:seeds.append(alternative)
    for seed in seeds:
        for ds in c['fine_scale_offsets']:
            for da in c['fine_angle_offsets']:
                scale=seed['scale']+ds;angle=seed['angle']+da
                template,cm,M=variant(patch,mask,scale,angle)
                center_offset=M@np.r_[np.asarray(roi['center_xy'])-lo,1.]
                origin=seed['center']*d-center_offset
                left=np.maximum(0,np.floor(origin-16).astype(int))
                right=np.minimum(qgradient.shape[::-1],np.ceil(origin+[template.shape[1]+16,template.shape[0]+16]).astype(int))
                if np.all(right>left):candidates+=search(scale,angle,[*left,*right],top=1)
    candidates.sort(key=lambda a:a['score'],reverse=True);best=candidates[0];H=best['H'];inv=np.linalg.inv(H)
    competing=[a['score'] for a in candidates if np.linalg.norm(a['center']-best['center'])>c['competing_location_radius_source_px']]
    runner=max(competing) if competing else None;gap=best['score']-runner if runner is not None else None
    T=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])
    rectified=cv2.warpPerspective(query,T@inv,(int(xx-x),int(yy-y)),borderValue=255)
    qg=gradient(rectified)
    a,b=np.asarray(roi['pad_centers_xy']);axis=(b-a)/np.linalg.norm(b-a);mid=(a+b)/2
    side=(gx-mid[0])*axis[0]+(gy-mid[1])*axis[1]
    endpoint_scores=[correlation(patch,qg,(mask>0)&condition) for condition in [side<=0,side>0]]
    # Reverse search in the full reference tests the ROI identity, not just likeness.
    reverse_template=cv2.resize(qg,None,fx=d,fy=d,interpolation=cv2.INTER_AREA)
    reverse_mask=cv2.resize(mask,reverse_template.shape[::-1],interpolation=cv2.INTER_NEAREST)
    back=scores(refgradient,reverse_template,reverse_mask)
    if back is None:reverse_error=None;reverse_score=None
    else:
        _,reverse_score,_,position=cv2.minMaxLoc(back)
        reverse_error=float(np.linalg.norm(np.asarray(position)/d-lo))
    polygon=mapped(p,H);qh,qw=query.shape
    reasons=[]
    if best['score']<c['min_context_score']:reasons.append('weak_context_template_score')
    if gap is None or gap<c['min_competing_peak_gap']:reasons.append('competing_locations_not_separated')
    if min(endpoint_scores)<c['min_endpoint_score']:reasons.append('one_or_both_pad_sides_lack_context_support')
    if reverse_error is None or reverse_error>c['reverse_tolerance_ref_px']:reasons.append('reverse_search_does_not_confirm_roi_identity')
    if not np.all((polygon>=[0,0])&(polygon<=[qw-1,qh-1])):reasons.append('candidate_outside_source')
    if best['scale']<=min(c['source_scales'])-.05+1e-6 or best['scale']>=max(c['source_scales'])+.05-1e-6:reasons.append('scale_at_search_boundary')
    if abs(best['angle'])>=12-1e-6:reasons.append('angle_at_search_boundary')
    result.update(status='UNCERTAIN' if reasons else 'PASS',reasons=reasons,
        H_reference_to_source=H.tolist(),source_polygon_xy=polygon.tolist(),context_score=best['score'],
        competing_score=runner,peak_gap=gap,endpoint_context_scores=endpoint_scores,
        reverse_error_ref_px=reverse_error,reverse_score=reverse_score,scale=best['scale'],angle_deg=best['angle'],
        hypotheses_evaluated=len(candidates),source_center_xy=best['center'].tolist())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path);args=parser.parse_args()
    found=[args.source.resolve()] if args.source else list(ROOT.rglob(SOURCE_NAME))
    if len(found)!=1 or found[0].name!=SOURCE_NAME:raise ValueError('Exact source missing/ambiguous')
    source=found[0];doc=json.loads(ROI_FILE.read_text(encoding='utf-8'));refpath=ROOT/doc['source_image']
    protected=[source,refpath,ROI_FILE]+[ROOT/'src'/x for x in ['test_2.py','pcb_bridge_hole_alignment.py',
        'pcb_mobilenet_inspection.py','pcb_bridge_roi_geometry_experiment.py','pcb_scratch_v2_camera_inspection.py']]
    protected+=[ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']
    before={str(p):sha(p) for p in protected}
    if sha(refpath)!=doc['source_sha256']:raise ValueError('Reference hash mismatch')
    out=ROOT/'results'/('independent_43_roi_template_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]);out.mkdir()
    dump(out/'protected_before.json',before);dump(out/'configuration.json',CONFIG)
    reference=cv2.imread(str(refpath),0);query=cv2.imread(str(source),0)
    if reference is None or query is None:raise ValueError('Unreadable source/reference')
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    d=CONFIG['search_downsample'];qg=gradient(cv2.resize(query,None,fx=d,fy=d,interpolation=cv2.INTER_AREA))
    rg=gradient(cv2.resize(reference,None,fx=d,fy=d,interpolation=cv2.INTER_AREA))
    rois=doc['rois'];assert len(rois)==43
    results=[]
    for roi in rois:
        result=locate(roi,reference,query,qg,rg);results.append(result)
        print(roi['id'],result['status'],round(result.get('context_score',0),3),';'.join(result['reasons']),flush=True)
    # No consensus can promote a weak match. Inconsistent strong models are downgraded.
    passed=[r['status']=='PASS' for r in results];centers=np.asarray([r['center_xy'] for r in rois])
    for i,r in enumerate(results):
        if not passed[i]:continue
        neighbours=[j for j in np.argsort(np.linalg.norm(centers-centers[i],axis=1)) if j!=i and passed[j]][:4]
        discrepancies=[]
        inv=np.linalg.inv(r['H_reference_to_source'])
        for j in neighbours:
            p=mapped([centers[i]],np.asarray(results[j]['H_reference_to_source']))
            discrepancies.append(float(np.linalg.norm(mapped(p,inv)[0]-centers[i])))
        r['neighbour_disagreement_ref_px']=discrepancies
        if len(discrepancies)<2:
            r['status']='UNCERTAIN';r['reasons'].append('insufficient_independent_models_for_crosscheck')
        elif np.median(discrepancies)>CONFIG['max_neighbour_disagreement_ref_px']:
            r['status']='UNCERTAIN';r['reasons'].append('independent_local_models_not_consistent')
    render(out,source,reference,query,rois,results)
    counts=dict(Counter(r['status'] for r in results))
    dump(out/'report.json',dict(source_path=str(source),source_sha256=sha(source),
        source_pixel_sha256=hashlib.sha256(query.tobytes()).hexdigest(),reference_path=str(refpath),roi_file=str(ROI_FILE),
        source_size=list(query.shape[::-1]),holes_used=False,global_alignment_used=False,global_sift_gate_used=False,
        model_executed=False,counts=counts,results=results))
    fields=['roi_id','status','context_score','competing_score','peak_gap','scale','angle_deg','reverse_error_ref_px','endpoint_context_scores','source_center_xy','reasons']
    with (out/'roi_results.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in results:w.writerow({k:r.get(k,'') for k in fields})
    unchanged={p:sha(p)==v for p,v in before.items()};dump(out/'preservation_check.json',unchanged)
    if not all(unchanged.values()):raise RuntimeError('Protected file changed')
    print('OUTPUT',out,'COUNTS',counts,flush=True)


if __name__=='__main__':main()
