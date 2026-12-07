"""Four offline PCB estimators, no SIFT, no random-sample robust fitting."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/pcb_l298_alignment_experiment'))
import run_experiment as previous
from boundary import candidates as boundary_candidates, LIMITS as BOUNDARY_LIMITS
from pcb_bridge_hole_alignment import mounting_holes
from evaluate import assets,load,read,image,table,save_json,sha,points,rect,mark
from gradient_verification import verify_fixed_roi_context

OLD=ROOT/'results/pcb_four_hole_reference_experiment/20261207_173708_226143_93f018bb'
METHODS=('A_holes','B_boundary','C_holes_boundary','D_full')
TEXT=(650,980,1580,1285)
POLICY=dict(orientation_margin=.09,candidate_equivalence_reference_px=20.,max_hole_error_reference_px=8.,
            max_boundary_error_reference_px=12.,max_cross_roi_reference_px=20.,
            ecc_min_correlation=.6,ecc_max_update_reference_px=20.,ecc_iterations=200,ecc_eps=1e-6,
            min_trace_matches=12,min_trace_fraction=.65,min_trace_per_quadrant=2,
            max_trace_median_reference_px=12.,max_trace_error_reference_px=20.,
            min_far_trace_matches=8,far_from_text_reference_px=500.,text_ncc=.55,
            reference_outer_ring_margin_px=[-8.,60.])


def reference_boundary(config):
    raw=read(config['source_path']);x,y,x1,y1=config['crop_xyxy_exclusive']
    proposals,diagnostic=boundary_candidates(raw,[[x,y],[x1,y],[x1,y1],[x,y1]])
    holes=np.array(config['hole_centers_bmp']);radii=[]
    for e in config['hole_evidence']:
        evidence=e['confidence']['selected_evidence']
        radii.append(evidence.get('outer',{}).get('radius',evidence['aperture_radius_px']*1.5))
    acceptable=[]
    for p in proposals:
        q=np.array(p['corners']);clearance=[]
        for i,h in enumerate(holes):
            values=[]
            for j in ((i-1)%4,i):
                a=q[j];u=q[(j+1)%4]-a;u/=np.linalg.norm(u);d=h-a
                values.append(float(abs(u[0]*d[1]-u[1]*d[0])))
            clearance.append(values)
        valid=all(radii[i]-8<=d<=radii[i]+60 for i,v in enumerate(clearance) for d in v)
        if valid:acceptable.append(dict(p,ring_to_edge_clearances=clearance))
    if len(acceptable)!=1:
        raise ValueError(f'Reference PCB boundary not uniquely distinguishable from jig: {len(acceptable)}')
    selected=acceptable[0]
    target=points(np.array(config['bmp_to_reference']),selected['corners'])
    return target,dict(selected=selected,diagnostic=diagnostic,
        note='Reference-only ring clearance rejects jig outlines. Camera B estimates use boundary alone.')


def trace_assets(ref,base_mask):
    h,w=ref.shape;x,y,x1,y1=TEXT
    base_mask=base_mask.copy();base_mask[y-20:y1+20,x-20:x1+20]=0
    base_mask[:100]=base_mask[-100:]=0;base_mask[:,:100]=base_mask[:,-100:]=0
    edges=cv2.Canny(ref,30,90);edges[base_mask==0]=0
    segments=cv2.HoughLinesP(edges,1,np.pi/720,65,minLineLength=140,maxLineGap=20)
    segments=[] if segments is None else list(segments[:,0])
    segments.sort(key=lambda z:-np.hypot(z[2]-z[0],z[3]-z[1]))
    chosen=[];grid=Counter()
    for z in segments:
        mid=(np.array(z[:2])+z[2:])/2;cell=tuple(np.clip((mid/[w,h]*3).astype(int),0,2))
        if grid[cell]>=5:continue
        if any(np.linalg.norm(mid-(np.array(s[:2])+s[2:])/2)<45 for s in chosen):continue
        grid[cell]+=1;chosen.append([int(v) for v in z])
    yy,xx=np.indices(ref.shape);training=((xx//367%2)==0)&((yy//367%2)==0)
    fit=cv2.erode(((base_mask>0)&training).astype(np.uint8)*255,np.ones((21,21),np.uint8))
    held=cv2.erode(((base_mask>0)&~training).astype(np.uint8)*255,np.ones((21,21),np.uint8))
    # Fixed held-out large-trace locations, not used to estimate any transform.
    locations=[]
    for z in chosen:
        a,b=np.float64(z[:2]),np.float64(z[2:])
        for t in (.2,.5,.8):
            p=a+t*(b-a);u,v=np.rint(p).astype(int)
            if min(u,v,w-1-u,h-1-v)<60 or held[v-26:v+27,u-26:u+27].mean()<.75*255:continue
            if all(np.linalg.norm(p-np.array(q['center_xy']))>=45 for q in locations):
                locations.append(dict(center_xy=p.tolist(),tangent_xy=((b-a)/np.linalg.norm(b-a)).tolist()))
    return base_mask,fit,held,chosen,locations


def trace_check(ref,aligned,locations):
    a=previous.gradients(ref);b=previous.gradients(aligned);records=[]
    # Full-resolution windows; displacement limits stay in reference pixels.
    for location in locations:
        center=np.array(location['center_xy']);tangent=np.array(location['tangent_xy'])
        normal=np.array([-tangent[1],tangent[0]])
        # A straight trace is ambiguous along its tangent. Measure only the
        # independently identifiable normal displacement, not a fictitious 2D point.
        along=np.linspace(-26,26,27);across=np.arange(-46,47)
        xy=center+along[:,None,None]*tangent+across[None,:,None]*normal
        xx=xy[:,:,0].astype(np.float32);yy=xy[:,:,1].astype(np.float32)
        reference=cv2.remap(a,xx,yy,cv2.INTER_LINEAR).mean(axis=0)
        query=cv2.remap(b,xx,yy,cv2.INTER_LINEAR).mean(axis=0)
        template=reference[20:73]
        if template.std()<13:continue
        scores=[]
        for j in range(41):
            q=query[j:j+53]
            scores.append(float(np.corrcoef(template,q)[0,1]) if q.std()>=13 else -1.)
        scores=np.array(scores);scores[~np.isfinite(scores)]=-1
        u=int(scores.argmax());peak=float(scores[u]);scores[max(0,u-4):u+5]=-1;gap=float(peak-scores.max())
        if peak<.55 or gap<.09 or u in (0,40):continue
        shift=(u-20)*normal;error=float(abs(u-20));far=np.linalg.norm(center-[(TEXT[0]+TEXT[2])/2,(TEXT[1]+TEXT[3])/2])>=500
        records.append(dict(center_xy=center.tolist(),dx=float(shift[0]),dy=float(shift[1]),error_px=error,
                            score=float(peak),gap=gap,far=bool(far),supported=error<=20))
    supported=[r for r in records if r['supported']]
    quadrants=Counter((int(r['center_xy'][0]>=ref.shape[1]/2),int(r['center_xy'][1]>=ref.shape[0]/2)) for r in supported)
    counts=[quadrants[(x,y)] for y in (0,1) for x in (0,1)]
    median=float(np.median([r['error_px'] for r in records])) if records else None
    far=sum(r['far'] for r in supported);fraction=len(supported)/max(1,len(records))
    passed=bool(len(supported)>=12 and fraction>=.65 and min(counts)>=2 and median is not None and median<=12 and far>=8)
    return dict(passed=passed,matches=len(records),supported=len(supported),fraction=fraction,
                median_px=median,max_px=max((r['error_px'] for r in records),default=None),
                quadrants=counts,far_supported=far,records=records)


def weighted_dlt(source,target):
    a,Ta=previous.normalize_xy(source);b,Tb=previous.normalize_xy(target);A=[]
    weights=[1/3]*4+[1/6]*4
    for (x,y),(u,v),weight in zip(a,b,weights):
        A.extend([np.array([-x,-y,-1,0,0,0,u*x,u*y,u])*weight,
                  np.array([0,0,0,-x,-y,-1,v*x,v*y,v])*weight])
    _,_,v=np.linalg.svd(A,full_matrices=False);H=np.linalg.inv(Tb)@v[-1].reshape(3,3)@Ta
    if abs(H[2,2])<1e-12:raise ValueError('Weighted DLT degeneracy')
    return H/H[2,2]


def evaluator(ref,mask):
    size=(550,550);small=cv2.resize(ref,size,interpolation=cv2.INTER_AREA)
    template=previous.gradients(small);use=cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)>0
    a=template[use].astype(np.float64);a-=a.mean();an=np.linalg.norm(a)
    S=np.diag([550/ref.shape[1],550/ref.shape[0],1.])
    def score(raw,H):
        warped=cv2.warpPerspective(raw,S@H,size)
        q=previous.gradients(warped)[use].astype(np.float64);q-=q.mean();qn=np.linalg.norm(q)
        return float(a@q/(an*qn)) if qn>1e-9 else -1.
    return score


def choose(hypotheses,raw,score,centers):
    ranked=[]
    for h in hypotheses:
        try:
            H=np.array(h['H']);s=score(raw,H)
            if np.isfinite(s):ranked.append(dict(h,coarse_score=s))
        except (ValueError,cv2.error,np.linalg.LinAlgError):continue
    ranked.sort(key=lambda h:h['coarse_score'],reverse=True)
    if not ranked:return None,dict(passed=False,reason='No finite alignment hypothesis',candidates=[])
    best=ranked[0];H=np.array(best['H']);runner=None
    for other in ranked[1:]:
        disagreement=np.linalg.norm(points(H@np.linalg.inv(np.array(other['H'])),centers)-centers,axis=1).max()
        if disagreement>20:runner=other;break
    gap=best['coarse_score']-runner['coarse_score'] if runner else None
    return best,dict(passed=gap is None or gap>=.09,reason='' if gap is None or gap>=.09 else 'Ambiguous PCB position/orientation',
                     gap=gap,candidates=[{k:v for k,v in h.items() if k!='source_lines'} for h in ranked[:8]])


def ecc_refine(raw,ref,seed,fit_mask,centers):
    rough=cv2.warpPerspective(raw,seed,ref.shape[::-1])
    def prep(im):return previous.gradients(cv2.resize(im,(1100,1100),interpolation=cv2.INTER_AREA))/180
    template,query=prep(ref),prep(rough)
    mask=cv2.resize(fit_mask,(1100,1100),interpolation=cv2.INTER_NEAREST)
    S=np.diag([1100/ref.shape[1],1100/ref.shape[0],1.]);trials=[];errors=[]
    for dx in (0.,1.):
        W=np.eye(3,dtype=np.float32);W[0,2]=dx
        try:
            cc,W=cv2.findTransformECC(template,query,W,cv2.MOTION_HOMOGRAPHY,
                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,200,1e-6),mask,5)
            H=np.linalg.inv(S)@np.linalg.inv(W)@S@seed
            update=float(np.linalg.norm(points(H@np.linalg.inv(seed),centers)-centers,axis=1).max())
            trials.append(dict(cc=float(cc),H=H.tolist(),update_px=update))
        except (cv2.error,np.linalg.LinAlgError) as exc:errors.append(str(exc).split('\n')[0])
    trials.sort(key=lambda q:q['cc'],reverse=True)
    if len(trials)!=2:return None,dict(passed=False,reason='ECC did not converge from both starts',errors=errors,trials=trials)
    H=np.array(trials[0]['H']);stability=float(np.linalg.norm(points(H@np.linalg.inv(np.array(trials[1]['H'])),centers)-centers,axis=1).max())
    passed=trials[0]['cc']>=.6 and trials[0]['update_px']<=20 and stability<=20
    return H,dict(passed=bool(passed),reason='' if passed else 'ECC correlation/update/stability failed',
                  stability_px=stability,trials=trials)


def text_score(ref,aligned):
    x,y,x1,y1=TEXT;a=previous.gradients(ref[y:y1,x:x1]);b=previous.gradients(aligned[y:y1,x:x1])
    if min(a.std(),b.std())<1e-6:return -1.
    s=float(np.corrcoef(a.ravel(),b.ravel())[0,1]);return s if np.isfinite(s) else -1.


def features(raw):
    t=time.perf_counter();holes=None;hole_error=None
    try:holes,hd=mounting_holes(raw);hole_evidence=hd
    except (ValueError,cv2.error) as exc:hole_error=str(exc);hole_evidence=getattr(exc,'diagnostics',{})
    hole_seconds=time.perf_counter()-t
    t=time.perf_counter();boundaries,bd=boundary_candidates(raw);boundary_seconds=time.perf_counter()-t
    return dict(holes=holes,hole_error=hole_error,hole_evidence=hole_evidence,hole_seconds=hole_seconds,
                boundaries=boundaries,boundary_diagnostics=bd,boundary_seconds=boundary_seconds)


def hypotheses(features,target_holes,target_boundary):
    A=[];B=[]
    if features['holes'] is not None:
        for shift in range(4):
            p=np.roll(features['holes'],shift,axis=0)
            H=cv2.getPerspectiveTransform(np.float32(p),np.float32(target_holes))
            A.append(dict(H=H.tolist(),hole_shift=shift,paired_holes=p.tolist()))
    for i,b in enumerate(features['boundaries']):
        for shift in range(4):
            p=np.roll(np.array(b['corners']),shift,axis=0)
            H=cv2.getPerspectiveTransform(np.float32(p),np.float32(target_boundary))
            B.append(dict(H=H.tolist(),boundary_id=i,boundary_shift=shift,paired_corners=p.tolist(),
                          source_lines=b['lines']))
    return A,B


def combined(features,B,target_holes,target_boundary,centers):
    if features['holes'] is None or B is None:return None,dict(passed=False,reason='Both verified holes and boundary are required')
    Hb=np.array(B['H']);trials=[]
    for shift in range(4):
        holes=np.roll(features['holes'],shift,axis=0);err=np.linalg.norm(points(Hb,holes)-target_holes,axis=1)
        trials.append((float(err.max()),shift,holes))
    error,shift,holes=min(trials,key=lambda x:x[0])
    if error>20:return None,dict(passed=False,reason='Hole/boundary cross-check >20 reference px',cross_error_px=error)
    corners=np.array(B['paired_corners'])
    H=weighted_dlt(np.vstack([holes,corners]),np.vstack([target_holes,target_boundary]))
    eh=np.linalg.norm(points(H,holes)-target_holes,axis=1)
    eb=np.linalg.norm(points(H,corners)-target_boundary,axis=1)
    Hh=cv2.getPerspectiveTransform(np.float32(holes),np.float32(target_holes))
    delta=max(float(np.linalg.norm(points(H@np.linalg.inv(q),centers)-centers,axis=1).max()) for q in (Hh,Hb))
    passed=eh.max()<=8 and eb.max()<=12 and delta<=20
    return dict(H=H.tolist(),paired_holes=holes.tolist(),paired_corners=corners.tolist(),
                hole_shift=shift,boundary_id=B['boundary_id'],boundary_shift=B['boundary_shift']),dict(
                passed=bool(passed),reason='' if passed else 'Combined fit residual or ROI disagreement too large',
                cross_error_px=error,hole_errors_px=eh.tolist(),corner_errors_px=eb.tolist(),roi_disagreement_px=delta)


def overlay(raw,H,ref,rois,fh,target_holes,target_boundary,traces,status,label,candidate=None,trace=None):
    if H is None:
        view=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR);transform=np.eye(3)
    else:
        aligned=cv2.warpPerspective(raw,H,ref.shape[::-1]);view=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR);transform=H
        for r in rois:
            p=np.rint(r['polygon_xy']).astype(np.int32);color=(255,190,0) if r['branch']=='bridge' else (210,0,255)
            cv2.polylines(view,[p],True,color,2)
            cv2.putText(view,r['original_id'].split('_')[-1],tuple(p[0]),0,.5,color,1)
        for t in traces:
            cv2.line(view,tuple(t[:2]),tuple(t[2:]),(30,210,50),2)
        x,y,x1,y1=TEXT;cv2.rectangle(view,(x,y),(x1,y1),(0,240,255),3)
        cv2.polylines(view,[np.rint(target_boundary).astype(np.int32)],True,(160,160,160),2)
    if fh['holes'] is not None:
        p=points(transform,fh['holes'])
        for i,c in enumerate(p):
            pt=tuple(np.rint(c).astype(int));cv2.drawMarker(view,pt,(0,255,255),cv2.MARKER_CROSS,25,2)
            cv2.putText(view,'h'+str(i+1),(pt[0]+8,pt[1]-8),0,.7,(0,255,255),2)
    index=(candidate or {}).get('boundary_id',fh.get('display_boundary_id'))
    selected=([fh['boundaries'][index]] if index is not None else [])
    for b in selected:
        p=points(transform,b['corners']);cv2.polylines(view,[np.rint(p).astype(np.int32)],True,(100,110,180),1)
        for i,c in enumerate(p):
            pt=tuple(np.rint(c).astype(int));cv2.circle(view,pt,8,(0,120,255),2)
            cv2.putText(view,'c'+str(i+1),(pt[0]+10,pt[1]+12),0,.7,(0,120,255),2)
    if H is not None and trace:
        for q in trace['records']:
            a=np.rint(q['center_xy']).astype(int);b=a+np.rint([q['dx'],q['dy']]).astype(int)
            cv2.circle(view,tuple(a),5,(255,230,0),1)
            cv2.arrowedLine(view,tuple(a),tuple(b),(30,230,30) if q['supported'] else (0,120,255),2)
    cv2.rectangle(view,(0,0),(view.shape[1],52),(20,20,20),-1)
    cv2.putText(view,label+' '+status,(12,35),0,1.,(255,255,255),2)
    return view


def process(raw,out,reference,method_name,probe=False):
    ref,target_holes,target_boundary,rois,fitmask,heldmask,traces,locations,score=reference
    centers=np.array([r['center_xy'] for r in rois]);fh=features(raw)
    save_json(out/'feature_detection.json',dict(hole_evidence=fh['hole_evidence'],hole_error=fh['hole_error'],
        boundary=fh['boundary_diagnostics'],hole_seconds=fh['hole_seconds'],boundary_seconds=fh['boundary_seconds']))
    A,B=hypotheses(fh,target_holes,target_boundary)
    t=time.perf_counter();a,ac=choose(A,raw,score,centers);aselect=time.perf_counter()-t
    t=time.perf_counter();b,bc=choose(B,raw,score,centers);bselect=time.perf_counter()-t
    fh['display_boundary_id']=b['boundary_id'] if b else None
    t=time.perf_counter();combined_options=[];coarse_combined=[];combined_rejections=Counter()
    for bh in B:
        trial,check=combined(fh,bh,target_holes,target_boundary,centers)
        if trial is not None:
            try:
                previous.geometry(raw,ref,np.array(trial['H']),rois)
                coarse_combined.append(dict(trial,fit_validation=check))
            except (ValueError,cv2.error,np.linalg.LinAlgError):pass
            if check['passed']:combined_options.append(dict(trial,fit_validation=check))
        if trial is None or not check['passed']:combined_rejections[check['reason']]+=1
    c,cc=choose(combined_options,raw,score,centers)
    cc['crosscheck_rejections']=dict(combined_rejections)
    cfit=time.perf_counter()-t
    d=None;dc=dict(passed=False,reason='Combined initialization unavailable')
    t=time.perf_counter()
    seed,seed_check=choose(coarse_combined,raw,score,centers)
    if seed is not None and seed_check['passed']:
        H,dc=ecc_refine(raw,ref,np.array(seed['H']),fitmask,centers)
        dc['initialization']=seed_check
        if H is not None:d=dict(seed,H=H.tolist())
    else:dc['initialization']=seed_check
    decc=time.perf_counter()-t
    timings={'A_holes':fh['hole_seconds']+aselect,
             'B_boundary':fh['boundary_seconds']+bselect,
             'C_holes_boundary':fh['hole_seconds']+fh['boundary_seconds']+cfit,
             'D_full':fh['hole_seconds']+fh['boundary_seconds']+cfit+decc}
    estimators={'A_holes':(a,ac),'B_boundary':(b,bc),'C_holes_boundary':(c,cc),'D_full':(d,dc)}
    results=[];panels=[]
    for method in METHODS:
        t=time.perf_counter();candidate,estimation=estimators[method];H=np.array(candidate['H']) if candidate else None
        row=dict(image=method_name,method=method,status='FAIL',reason='',orientation_verified=False,
            roi_count=0,context_median_px=None,trace_median_px=None,trace_max_px=None,far_trace_support=0,
            text_ncc=None,hole_error_max_px=None,boundary_error_max_px=None,seconds=None)
        context=trace=None;projected=None
        try:
            if candidate is None:raise ValueError(estimation.get('reason') or fh['hole_error'] or 'Required features absent')
            if not estimation['passed']:raise ValueError(estimation['reason'])
            projected=previous.geometry(raw,ref,H,rois)
            aligned=cv2.warpPerspective(raw,H,ref.shape[::-1])
            context=verify_fixed_roi_context(ref,aligned,heldmask,rois)
            trace=trace_check(ref,aligned,locations);letter=text_score(ref,aligned)
            row.update(roi_count=len(projected),context_median_px=context['median_residual_px'],
                trace_median_px=trace['median_px'],trace_max_px=trace['max_px'],far_trace_support=trace['far_supported'],text_ncc=letter)
            # Independent direction evidence: a unique distributed match OR unambiguous text/whole-PCB correlation.
            direction_gap=(estimation.get('initialization',{}).get('gap') if method=='D_full' else estimation.get('gap'))
            orientation=bool((context['distributed_pass'] and trace['passed']) or
                             (letter>=.55 and (direction_gap or 0)>=.09))
            row['orientation_verified']=orientation
            if not orientation:raise ValueError('Orientation/content not established independently')
            anchors_ok=True
            if candidate.get('paired_holes'):
                errors=np.linalg.norm(points(H,candidate['paired_holes'])-target_holes,axis=1)
                row['hole_error_max_px']=float(errors.max());anchors_ok &= errors.max()<=8
            if candidate.get('paired_corners'):
                errors=np.linalg.norm(points(H,candidate['paired_corners'])-target_boundary,axis=1)
                row['boundary_error_max_px']=float(errors.max());anchors_ok &= errors.max()<=12
            if not anchors_ok:raise ValueError('Measured anchors disagree after alignment/refinement')
            if context['passed'] and trace['passed'] and (method!='D_full' or letter>=.55):
                row.update(status='PASS',reason='Distributed held-out context, far traces and ROI support confirmed')
            else:row.update(status='UNCERTAIN',reason='Known orientation but insufficient ROI/held-out trace/text confirmation')
        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:row['reason']=str(exc)
        row['seconds']=timings[method]+time.perf_counter()-t
        folder=out/method;folder.mkdir()
        save_json(folder/'report.json',dict(summary=row,H=H.tolist() if H is not None else None,
            estimation=estimation,context=context,trace=trace,projected_rois=projected,
            candidate=candidate,fit_residual_not_ground_truth=True))
        if trace and trace['records']:
            table(folder/'trace_measurements.csv',[dict(center_x=q['center_xy'][0],center_y=q['center_xy'][1],
                dx=q['dx'],dy=q['dy'],error_px=q['error_px'],far=q['far'],supported=q['supported'],score=q['score'])
                for q in trace['records']])
        try:view=overlay(raw,H,ref,rois,fh,target_holes,target_boundary,traces,row['status'],method,candidate,trace)
        except (ValueError,cv2.error,np.linalg.LinAlgError):view=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
        image(folder/'overlay.jpg',view)
        panels.append(cv2.resize(view,(700,700)))
        results.append(dict(row,H=H.tolist() if H is not None else None))
    image(out/'four_methods.jpg',np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    return results


def rotate_probe(raw,angle):
    if angle in (0,90,180,270):return previous.rotate(raw,angle)
    h,w=raw.shape;m=cv2.getRotationMatrix2D((w/2,h/2),-angle,1.)
    q=np.c_[rect(raw),np.ones(4)]@m.T;lo=np.floor(q.min(axis=0));hi=np.ceil(q.max(axis=0));m[:,2]-=lo
    return cv2.warpAffine(raw,m,tuple((hi-lo+1).astype(int)),borderValue=255),np.vstack([m,[0,0,1.]])


def run():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--limit',type=int)
    parser.add_argument('--skip-rotation-probe',action='store_true');args=parser.parse_args()
    cv2.setNumThreads(4);forbidden=[]
    def blocked(*a,**kw):forbidden.append('SIFT/robust homography call');raise RuntimeError(forbidden[-1])
    cv2.SIFT_create=blocked;cv2.findHomography=blocked
    config,ref,holes,rois,mask=assets();audit=load(OLD/'audit.json')
    assert rois==load(OLD/'reference_rois.json')['rois']
    out=ROOT/'results/pcb_hybrid_alignment_experiment'/(
        datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True);print(out,flush=True)
    boundary,ref_diagnostic=reference_boundary(config)
    base,fit,held,traces,locations=trace_assets(ref,mask)
    image(out/'ecc_fit_mask.png',fit);image(out/'held_out_mask.png',held)
    save_json(out/'reference.json',dict(boundary_corners=boundary.tolist(),boundary_evidence=ref_diagnostic,
        holes=holes.tolist(),traces=traces,trace_controls=locations,rois=rois,text_xyxy=TEXT,
        note='Reference source BMP retains full boundary. ROI coordinates are frozen; no new template geometry fit.'))
    print('Reference boundary verified; trace controls',len(locations),flush=True)
    score=evaluator(ref,fit);reference=(ref,holes,boundary,rois,fit,held,traces,locations,score)
    protected=dict(audit['protected_sha256']);protected[config['source_path']]=sha(config['source_path'])
    save_json(out/'config.json',dict(policy=POLICY,boundary_limits=BOUNDARY_LIMITS,protected_sha256=protected,
        boundary_candidates='Up to 3 coherent edge lines per side; PCB/jig hypotheses ranked by held-out context',
        orientation='All four cyclic correspondences; continuous line/hole coordinates preserve arbitrary angles',
        timing='Per method includes required shared detection and estimator time + validation; excludes file output',
        ecc_training='9 even/even cells of 6x6 grid; remaining 27 held out, guard bands; excludes text/solder/holes',
        reference_ring_margin_used_only_for_reference_boundary=True))
    inputs=audit['input_images'][:args.limit] if args.limit else audit['input_images'];rows=[];roi_rows=[]
    for i,item in enumerate(inputs,1):
        source=Path(item['source_path']);assert sha(source)==item['sha256']
        raw=read(source);assert __import__('hashlib').sha256(raw.tobytes()).hexdigest()==item['pixel_sha256']
        folder=out/source.stem;folder.mkdir();result=process(raw,folder,reference,source.name)
        gui=load(source.parent/'report.json');gui=gui.get('bridge',gui)
        old=load(OLD/source.stem/'report.json')['summary']
        for r in result:
            H=r.pop('H');r.update(sift_gui_success=bool(gui.get('success')),old_holes_status=old['status'])
            r['roi_delta_median_vs_old_holes_camera_px']=None;r['roi_delta_max_vs_old_holes_camera_px']=None
            previous_report=load(OLD/source.stem/'report.json')
            old_candidate=next((c for c in previous_report['orientation_candidates'] if c['quad_pass'] and c['shift']==old['orientation_shift']),None)
            if H is not None and old_candidate:
                centers=np.array([rr['center_xy'] for rr in rois]);p=points(np.linalg.inv(np.array(H)),centers)
                d=np.linalg.norm(p-points(np.linalg.inv(np.array(old_candidate['H'])),centers),axis=1)
                r.update(roi_delta_median_vs_old_holes_camera_px=float(np.median(d)),roi_delta_max_vs_old_holes_camera_px=float(d.max()))
                roi_rows.extend(dict(image=source.name,method=r['method'],status=r['status'],roi_id=rr['id'],delta_camera_px=float(e)) for rr,e in zip(rois,d))
            rows.append(r)
        print(f'{i}/{len(inputs)} '+source.name+' '+str([(r['method'],r['status']) for r in result]),flush=True)
    table(out/'per_image.csv',rows);table(out/'per_roi.csv',roi_rows)
    probe_rows=[]
    if not args.skip_rotation_probe:
        item=next(r for r in audit['input_images'] if r['image']=='PCB_20261207_151305_233580.bmp')
        original=read(item['source_path']);probe_root=out/'rotation_probe';probe_root.mkdir();zero={}
        for angle in (0,90,180,270,23):
            raw,R=rotate_probe(original,angle);folder=probe_root/f'angle_{angle:03}';folder.mkdir()
            results=process(raw,folder,reference,f'rotation_{angle}')
            for r in results:
                H=r.pop('H');r.update(angle_clockwise=angle,roi_cycle_max_reference_px=None)
                if angle==0:zero[r['method']]=H
                if H is not None and zero.get(r['method']) is not None:
                    centers=np.array([rr['center_xy'] for rr in rois])
                    delta=np.linalg.norm(points(np.array(H)@R@np.linalg.inv(np.array(zero[r['method']])),centers)-centers,axis=1)
                    r['roi_cycle_max_reference_px']=float(delta.max())
                probe_rows.append(r)
            print('Rotation probe',angle,[(r['method'],r['status']) for r in results],flush=True)
        table(out/'rotation_probe.csv',probe_rows)
    assert not forbidden
    assert all(sha(p)==h for p,h in protected.items())
    assert all(sha(r['source_path'])==r['sha256'] for r in inputs)
    save_json(out/'audit.json',dict(protected_sha256=protected,inputs=inputs,forbidden_calls=forbidden))
    from report_results import report
    report(out)
    from visual_review import create
    create(out)
    print('DONE '+str(out),flush=True)


if __name__=='__main__':run()
