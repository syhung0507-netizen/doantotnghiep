"""Independent, non-RANSAC printed-L298 alignment experiments on fixed captures."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/pcb_four_hole_reference_experiment'))
from evaluate import assets, load, read, image, table, save_json, sha, points, rect, mark
from gradient_verification import verify_fixed_roi_context

HOLES=ROOT/'results/pcb_four_hole_reference_experiment/20261207_173708_226143_93f018bb'
TEXT=(650,980,1365,1270)  # Visually inspected L298 only; N is not the target.
METHODS=('template','orb','ecc','text_plus_holes')
LIMITS=dict(text_ncc=.55,peak_gap=.09,orb_ratio=.75,orb_max_hamming=64,orb_min_matches=16,
            local_median_reference_px=4.,local_p90_reference_px=6.,held_max_reference_px=8.,
            max_roi_stability_reference_px=20.,ecc_correlation=.6,ecc_iterations=200,ecc_eps=1e-6,
            min_search_gradient_std=13.)


def translate(x,y):
    return np.array([[1.,0,x],[0,1.,y],[0,0,1.]])


def gradients(im):
    im=cv2.GaussianBlur(im,(5,5),1.2)
    return np.clip(cv2.magnitude(cv2.Sobel(im,cv2.CV_32F,1,0),cv2.Sobel(im,cv2.CV_32F,0,1)),0,180)


def rotate(im,angle):
    h,w=im.shape
    if angle==0:return im,np.eye(3)
    code,m={90:(cv2.ROTATE_90_CLOCKWISE,[[0,-1,h-1],[1,0,0],[0,0,1]]),
            180:(cv2.ROTATE_180,[[-1,0,w-1],[0,-1,h-1],[0,0,1]]),
            270:(cv2.ROTATE_90_COUNTERCLOCKWISE,[[0,1,0],[-1,0,w-1],[0,0,1]])}[angle]
    return cv2.rotate(im,code),np.float64(m)


def template_search(raw,ref):
    x,y,x1,y1=TEXT;patch=ref[y:y1,x:x1]
    scale=1100/max(raw.shape)
    small=cv2.resize(raw,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    S=np.diag([small.shape[1]/raw.shape[1],small.shape[0]/raw.shape[0],1.])
    all_candidates=[]
    views={a:rotate(gradients(small),a) for a in (0,90,180,270)}
    integrals={a:cv2.integral2(v[0],sdepth=cv2.CV_64F,sqdepth=cv2.CV_64F) for a,v in views.items()}
    def attempt(cardinal,angle,factor):
        query,R=views[cardinal]
        m=cv2.getRotationMatrix2D((patch.shape[1]/2,patch.shape[0]/2),angle,scale*factor)
        q=np.c_[rect(patch),np.ones(4)] @ m.T
        lo=np.floor(q.min(axis=0));hi=np.ceil(q.max(axis=0));m[:,2]-=lo
        size=tuple((hi-lo+1).astype(int))
        # Compute gradients AFTER resampling, at the same spatial resolution as query.
        template=gradients(cv2.warpAffine(patch,m,size,flags=cv2.INTER_LINEAR))
        if min(size)<15 or size[0]>=query.shape[1] or size[1]>=query.shape[0]:return
        scores=cv2.matchTemplate(query,template,cv2.TM_CCOEFF_NORMED)
        # OpenCV's normalized correlation can report 1 on nearly constant windows
        # due to floating-point cancellation. Such windows provide no text evidence.
        I,J=integrals[cardinal];w,h=size
        sums=I[h:,w:]-I[:-h,w:]-I[h:,:-w]+I[:-h,:-w]
        squares=J[h:,w:]-J[:-h,w:]-J[h:,:-w]+J[:-h,:-w]
        variance=squares/(w*h)-(sums/(w*h))**2
        scores[variance<LIMITS['min_search_gradient_std']**2]=-1
        _,score,_,(u,v)=cv2.minMaxLoc(scores)
        scores[max(0,v-size[1]//2):v+size[1]//2+1,max(0,u-size[0]//2):u+size[0]//2+1]=-1
        second=float(scores.max())
        M=translate(u,v) @ np.vstack([m,[0,0,1.]]) @ translate(-x,-y)
        H=np.linalg.inv(M) @ R @ S
        all_candidates.append(dict(score=float(score),second=second,cardinal=cardinal,angle=angle,
                                   scale_factor=factor,H=H.tolist()))
    for a in views:
        for angle in (-10.,0.,10.):
            for factor in (.8,1.,1.2):attempt(a,angle,factor)
    if not all_candidates:return None,dict(found=False,reason='No valid template size')
    first=max(all_candidates,key=lambda c:c['score'])
    for angle in np.linspace(first['angle']-5,first['angle']+5,5):
        for factor in (first['scale_factor']-.1,first['scale_factor'],first['scale_factor']+.1):
            attempt(first['cardinal'],float(angle),float(factor))
    best=max(all_candidates,key=lambda c:c['score'])
    # Spatial second peak and alternatives in other cardinal orientations.
    runner=max([best['second']]+[c['score'] for c in all_candidates if c['cardinal']!=best['cardinal']])
    gap=best['score']-runner
    return np.array(best['H']),dict(best,found=best['score']>=LIMITS['text_ncc'] and gap>=LIMITS['peak_gap'],
                                   peak_gap=gap,estimator='similarity proposal, not free projective fit')


def normalize_xy(p):
    p=np.float64(p);c=p.mean(axis=0);s=np.sqrt(2)/np.linalg.norm(p-c,axis=1).mean()
    T=np.array([[s,0,-s*c[0]],[0,s,-s*c[1]],[0,0,1.]])
    return points(T,p),T


def dlt(a,b):
    if len(a)<4:raise ValueError('At least 4 correspondences required')
    a,Ta=normalize_xy(a);b,Tb=normalize_xy(b)
    A=[]
    for (x,y),(u,v) in zip(a,b):
        A.extend([[-x,-y,-1,0,0,0,u*x,u*y,u],[0,0,0,-x,-y,-1,v*x,v*y,v]])
    _,sv,v=np.linalg.svd(A,full_matrices=True)
    if sv[-2]<1e-8:raise ValueError('Degenerate correspondence configuration')
    H=np.linalg.inv(Tb) @ v[-1].reshape(3,3) @ Ta
    if not np.isfinite(H).all() or abs(H[2,2])<1e-12:raise ValueError('Unstable DLT normalization')
    return H/H[2,2]


def orb_fit(raw,ref,folder):
    mask=np.zeros(ref.shape,np.uint8);x,y,x1,y1=TEXT;mask[y:y1,x:x1]=255
    detector=cv2.ORB_create(nfeatures=18000,edgeThreshold=15,fastThreshold=10)
    clahe=cv2.createCLAHE(2.,(8,8))
    rk,rd=detector.detectAndCompute(clahe.apply(ref),mask)
    scale=2000/max(raw.shape);small=cv2.resize(raw,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    qk,qd=detector.detectAndCompute(clahe.apply(small),None)
    result=dict(found=False,reference_keypoints=len(rk),query_keypoints=len(qk),matches=0,
                estimator='normalized DLT, deterministic held-out points; no outlier-fit loop')
    if rd is None or qd is None:return None,result,[]
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    def filt(a,b):
        return [m for pair in bf.knnMatch(a,b,k=2) if len(pair)==2 for m,n in [pair]
                if m.distance<LIMITS['orb_ratio']*n.distance and m.distance<=LIMITS['orb_max_hamming']]
    rev={m.queryIdx:m.trainIdx for m in filt(rd,qd)}
    ms=sorted([m for m in filt(qd,rd) if rev.get(m.trainIdx)==m.queryIdx],key=lambda m:(m.trainIdx,m.queryIdx))
    result['matches']=len(ms)
    a=np.float64([qk[m.queryIdx].pt for m in ms]).reshape(-1,2)/np.array([small.shape[1]/raw.shape[1],small.shape[0]/raw.shape[0]])
    b=np.float64([rk[m.trainIdx].pt for m in ms]).reshape(-1,2)
    entries=[dict(index=i,source_xy=p.tolist(),reference_xy=q.tolist(),held_out=i%4==0,
                  hamming=float(m.distance),reprojection_reference_px=None) for i,(p,q,m) in enumerate(zip(a,b,ms))]
    preview=cv2.drawMatches(ref,rk,small,qk,[cv2.DMatch(m.trainIdx,m.queryIdx,m.distance) for m in ms],None,
                            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    image(folder/'orb_correspondences.jpg',cv2.resize(preview,(1800,round(preview.shape[0]*1800/preview.shape[1]))))
    if len(ms)<LIMITS['orb_min_matches']:
        return None,dict(result,reason='Fewer than 16 mutual non-ambiguous letter matches'),entries
    held=np.arange(len(ms))%4==0
    try:
        H=dlt(a[~held],b[~held]);errors=np.linalg.norm(points(H,a)-b,axis=1)
        uv=(b-[x,y])/[x1-x,y1-y]
        spans=np.ptp(uv,axis=0);cells=np.clip((uv*[4,2]).astype(int),[0,0],[3,1])
        occupied=len(set(map(tuple,cells)))
        median,p90,maximum=float(np.median(errors)),float(np.percentile(errors,90)),float(errors[held].max())
        spread=[]
        centers=np.array([[150,150],[2050,150],[2050,2050],[150,2050],[1100,1100]],np.float64)
        for quarter in range(4):
            use=(np.clip((uv[:,0]*4).astype(int),0,3)!=quarter) & ~held
            if use.sum()<8:continue
            trial=dlt(a[use],b[use])
            spread.append(float(np.linalg.norm(points(H @ np.linalg.inv(trial),centers)-centers,axis=1).max()))
        stability=max(spread) if len(spread)==4 else None
        found=bool(median<=4 and p90<=6 and maximum<=8 and spans[0]>=.65 and spans[1]>=.6
                   and occupied>=6 and stability is not None and stability<=20)
        result.update(found=found,median_reference_px=median,p90_reference_px=p90,
            held_max_reference_px=maximum,span_xy=spans.tolist(),occupied_cells=occupied,
            extrapolation_stability_px=stability,reason='' if found else 'Local errors, letter spread or extrapolation stability insufficient')
        for e,err in zip(entries,errors):e['reprojection_reference_px']=float(err)
        return H,result,entries
    except (ValueError,np.linalg.LinAlgError) as exc:return None,dict(result,reason=str(exc)),entries


def ecc_fit(raw,ref,seed,seed_metrics,centers):
    if seed is None:return None,dict(found=False,reason='No letter-localization hypothesis for ECC initialization')
    x,y,x1,y1=TEXT
    rough=cv2.warpPerspective(raw,seed,ref.shape[::-1])
    clahe=cv2.createCLAHE(2.,(8,8))
    template=clahe.apply(ref[y:y1,x:x1]).astype(np.float32)/255
    query=clahe.apply(rough[y:y1,x:x1]).astype(np.float32)/255
    trials=[];failures=[]
    for dx in (0.,1.,-1.):
        W=np.eye(3,dtype=np.float32);W[0,2]=dx
        try:
            score,W=cv2.findTransformECC(template,query,W,cv2.MOTION_HOMOGRAPHY,
                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,LIMITS['ecc_iterations'],LIMITS['ecc_eps']),None,5)
            H=translate(x,y) @ np.linalg.inv(W) @ translate(-x,-y) @ seed
            trials.append((float(score),H))
        except (cv2.error,np.linalg.LinAlgError) as exc:failures.append(str(exc).split('\n')[0])
    if not trials:return None,dict(found=False,reason='ECC did not converge',errors=failures)
    trials.sort(key=lambda t:t[0],reverse=True)
    cc,H=trials[0];displacements=[]
    for _,trial in trials[1:]:
        displacements.append(float(np.linalg.norm(points(H @ np.linalg.inv(trial),centers)-centers,axis=1).max()))
    stability=max(displacements) if displacements else None
    found=bool(cc>=.6 and stability is not None and stability<=20)
    return H,dict(found=found,ecc_correlation=cc,converged_seeds=len(trials),roi_stability_reference_px=stability,
        reason='' if found else 'ECC score or far-ROI stability insufficient',
        estimator='local dense photometric homography; no point correspondence/inlier claim')


def geometry(raw,ref,H,rois):
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:raise ValueError('Nonfinite or singular H')
    inv=np.linalg.inv(H);poly=points(inv,rect(ref)).astype(np.float32)
    if not np.isfinite(poly).all() or not cv2.isContourConvex(poly):raise ValueError('Invalid PCB quadrilateral')
    area=cv2.contourArea(poly,oriented=True)
    if not .02<=area/raw.size<=.9:raise ValueError('Invalid PCB area or reflection')
    inside,_=cv2.intersectConvexConvex(poly,rect(raw));edges=np.linalg.norm(np.roll(poly,-1,axis=0)-poly,axis=1)
    if inside/area<.96 or edges.max()/edges.min()>1.75:raise ValueError('PCB outside frame or distorted')
    projected=[]
    for r in rois:
        p=np.array(r['polygon_xy']);den=np.c_[p,np.ones(4)] @ inv[2]
        if abs(den).min()<1e-9 or den.min()*den.max()<=0:raise ValueError('Projective fold at '+r['id'])
        q=points(inv,p)
        if (not np.isfinite(q).all() or q.min()<0 or np.any(q>=np.array(raw.shape[::-1]))
                or not cv2.isContourConvex(q.astype(np.float32)) or cv2.contourArea(q.astype(np.float32))<10):
            raise ValueError('Invalid ROI '+r['id'])
        projected.append(dict(r,polygon_xy=q.tolist()))
    return projected


def text_score(ref,aligned):
    x,y,x1,y1=TEXT
    a,b=gradients(ref[y:y1,x:x1]),gradients(aligned[y:y1,x:x1])
    if min(float(a.std()),float(b.std()))<1e-6:return -1.
    value=float(np.corrcoef(a.ravel(),b.ravel())[0,1])
    return value if np.isfinite(value) else -1.


def hybrid(raw,ref,target,record):
    evidence=record.get('hole_evidence')
    if not isinstance(evidence,list) or len(evidence)!=4 or not all(d.get('center_validated') for d in evidence):
        return None,dict(found=False,reason='Four verified mounting centers unavailable; no inferred holes')
    holes=np.float32([d['refined_center_xy'] for d in evidence]);trials=[]
    for shift in range(4):
        H=cv2.getPerspectiveTransform(np.roll(holes,shift,axis=0),target)
        aligned=cv2.warpPerspective(raw,H,ref.shape[::-1])
        trials.append((text_score(ref,aligned),shift,H))
    trials.sort(key=lambda t:t[0],reverse=True);score,shift,H=trials[0];gap=score-trials[1][0]
    return H,dict(found=bool(score>=.55 and gap>=.09),score=score,peak_gap=gap,corner_shift=shift,
                  reason='' if score>=.55 and gap>=.09 else 'L298 does not uniquely validate four-hole correspondence',
                  estimator='four verified anchors define H; text validates orientation independently')


def run():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--limit',type=int)
    args=parser.parse_args();cv2.setNumThreads(4)
    forbidden=[]
    def blocked(*a,**kw):
        forbidden.append('Forbidden SIFT/robust fit API');raise RuntimeError(forbidden[-1])
    cv2.SIFT_create=blocked;cv2.findHomography=blocked
    config,ref,target,rois,mask=assets()
    x,y,x1,y1=TEXT
    # Explicitly exclude text and its fit region from the independent validator.
    mask[max(0,y-20):y1+20,max(0,x-20):x1+20]=0
    out=ROOT/'results/pcb_l298_alignment_experiment'/(
        datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True);print(out,flush=True)
    image(out/'L298_template.png',ref[y:y1,x:x1])
    preview=cv2.cvtColor(ref,cv2.COLOR_GRAY2BGR);cv2.rectangle(preview,(x,y),(x1,y1),(0,255,255),4)
    image(out/'reference_text_region.jpg',preview)
    audit=load(HOLES/'audit.json');protected=dict(audit['protected_sha256'])
    protected[str(HOLES/'reference_rois.json')]=sha(HOLES/'reference_rois.json')
    # Freeze exactly the existing 25+34 coordinates; assert against prior experiment.
    frozen=load(HOLES/'reference_rois.json')['rois']
    assert frozen==rois
    inputs=audit['input_images'][:args.limit] if args.limit else audit['input_images']
    save_json(out/'config.json',dict(reference=config['file'],text_xyxy=TEXT,limits=LIMITS,
        input_count=len(inputs),roi_file=str(HOLES/'reference_rois.json'),roi_count=59,
        note='No model inference. PASS requires independent distributed PCB context outside text and solder regions.',
        no_threshold_tuning=True,protected_sha256=protected))
    rows,point_rows,roi_rows=[],[],[]
    centers=np.array([r['center_xy'] for r in rois])
    for n,item in enumerate(inputs,1):
        source=Path(item['source_path']);assert sha(source)==item['sha256']
        raw=read(source);assert __import__('hashlib').sha256(raw.tobytes()).hexdigest()==item['pixel_sha256']
        folder=out/source.stem;folder.mkdir()
        hole_record=load(HOLES/source.stem/'report.json')
        recorded_gui=load(source.parent/'report.json')
        recorded_bridge=recorded_gui.get('bridge',recorded_gui)
        tm,tm_metrics=template_search(raw,ref)
        orb,orb_metrics,pairs=orb_fit(raw,ref,folder)
        point_rows.extend(dict(image=source.name,**p) for p in pairs)
        ecc,ecc_metrics=ecc_fit(raw,ref,tm,tm_metrics,centers)
        combined,combined_metrics=hybrid(raw,ref,target,hole_record)
        candidates={'template':(tm,tm_metrics),'orb':(orb,orb_metrics),'ecc':(ecc,ecc_metrics),
                    'text_plus_holes':(combined,combined_metrics)}
        panels=[]
        for method,(H,metrics) in candidates.items():
            dest=folder/method;dest.mkdir()
            row=dict(image=source.name,method=method,status='FAIL',text_found=bool(metrics.get('found')),
                saved_sift_gui_success=bool(recorded_bridge.get('success')),
                saved_four_holes_status=hole_record['summary']['status'],
                quad_pass=False,context_pass=False,bridge_count=0,joint_count=0,reason=metrics.get('reason',''),
                text_score=None,median_context_reference_px=None,roi_delta_max_vs_holes_camera_px=None)
            context=None;aligned=None;projected=None
            if H is not None:
                try:
                    projected=geometry(raw,ref,H,rois);row['quad_pass']=True
                    aligned=cv2.warpPerspective(raw,H,ref.shape[::-1]);score=text_score(ref,aligned)
                    row['text_score']=score
                    context=verify_fixed_roi_context(ref,aligned,mask,rois)
                    row.update(context_pass=context['passed'],bridge_count=25,joint_count=34,
                               median_context_reference_px=context['median_residual_px'])
                    if metrics.get('found') and score>=.55 and context['passed']:
                        row.update(status='PASS',reason='Local text and independent distributed 25+34 ROI checks passed')
                    elif not row['reason']:
                        row['reason']='Letter fit or independent PCB validation insufficient'
                    hole_best=next((c for c in hole_record['orientation_candidates']
                        if c['quad_pass'] and c['shift']==hole_record['summary']['orientation_shift']),None)
                    delta=None
                    if hole_best:
                        delta=np.linalg.norm(points(np.linalg.inv(H),centers)-points(np.linalg.inv(np.array(hole_best['H'])),centers),axis=1)
                        row['roi_delta_max_vs_holes_camera_px']=float(delta.max())
                    for i,r in enumerate(projected):
                        roi_rows.append(dict(image=source.name,method=method,roi_id=r['id'],status=row['status'],
                            source_polygon=json.dumps(r['polygon_xy']),
                            delta_vs_holes_camera_px=float(delta[i]) if delta is not None else None))
                    image(dest/'aligned.jpg',aligned)
                    image(dest/'roi_overlay.jpg',mark(aligned,target,rois,method.upper()+': '+row['status']))
                    source_view=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
                    text_polygon=points(np.linalg.inv(H),[[x,y],[x1,y],[x1,y1],[x,y1]])
                    cv2.polylines(source_view,[np.rint(text_polygon).astype(np.int32)],True,(0,255,255),5)
                    image(dest/'localized_text.jpg',cv2.resize(source_view,(1368,912)))
                except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
                    row['reason']=str(exc)
            save_json(dest/'report.json',dict(summary=row,local_metrics=metrics,independent_context=context,
                H=H.tolist() if H is not None else None,
                localization_only_is_not_pass=True))
            if aligned is None:
                view=cv2.cvtColor(cv2.resize(raw,(650,650)),cv2.COLOR_GRAY2BGR)
            else:view=cv2.resize(mark(aligned,target,rois,''),(650,650))
            cv2.rectangle(view,(0,0),(650,42),(20,20,20),-1)
            cv2.putText(view,method+': '+row['status'],(10,28),0,.75,(0,230,30) if row['status']=='PASS' else (0,140,255),2)
            panels.append(view);rows.append(row)
        image(folder/'methods_comparison.jpg',np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
        print(f'{n}/{len(inputs)} '+source.name+' '+str([(r['method'],r['status']) for r in rows[-4:]]),flush=True)
    assert not forbidden
    assert all(sha(p)==h for p,h in protected.items())
    assert all(sha(r['source_path'])==r['sha256'] for r in inputs)
    table(out/'per_image.csv',rows);table(out/'orb_correspondences.csv',point_rows);table(out/'per_roi.csv',roi_rows)
    save_json(out/'audit.json',dict(forbidden_calls=forbidden,protected_sha256=protected,inputs=inputs))
    summarize(out,rows,inputs)
    from analyze_results import analyze
    analyze(out)


def summarize(out,rows,inputs):
    lines=['# Căn chỉnh PCB bằng chữ L298 — thử nghiệm offline','',
        f'{len(inputs)} ảnh camera gốc, cùng tập thử nghiệm bốn lỗ vít. Không gọi SIFT/RANSAC, '
        'không dùng kết quả SIFT để fit hoặc khởi tạo. Không chạy model phân loại.', '',
        '| Phương pháp | Tìm chữ đạt | H có hình học hợp lệ | PASS toàn PCB | FAIL |',
        '|---|---:|---:|---:|---:|']
    for method in METHODS:
        g=[r for r in rows if r['method']==method]
        lines.append(f'| {method} | {sum(r["text_found"] for r in g)} | {sum(r["quad_pass"] for r in g)} | '
                     f'{sum(r["status"]=="PASS" for r in g)} | {sum(r["status"]!="PASS" for r in g)} |')
    lines+=['','## Phương pháp và điều kiện kiểm chứng','',
        '- Template Matching: gradient đa tỷ lệ, bốn hướng và góc nhỏ; đưa ra giả thuyết similarity. '
        'Không coi bốn góc của hộp chữ là bốn điểm tương ứng độc lập để fit projective H.',
        '- ORB: descriptor chỉ lấy trong L298 trên reference, Lowe/mutual Hamming; '
        'DLT chuẩn hóa không RANSAC, giữ riêng mỗi điểm thứ tư để kiểm chứng. '
        'Kiểm tra phủ các phần chữ và độ ổn định khi bỏ từng phần chữ trước khi ngoại suy ra PCB.',
        '- ECC: homography photometric cục bộ, khởi tạo từ Template Matching. '
        'Ba khởi tạo lân cận kiểm tra ổn định tại tất cả ROI; không dùng inlier hoặc tự tạo điểm tương ứng.',
        '- Kết hợp: đúng bốn tâm đã xác nhận quyết định H, L298 xác minh thứ tự quay. '
        'Không suy đoán tâm thiếu, không sửa tâm từ kết quả chữ.',
        '- Mọi phương án đều phải đạt tứ giác PCB, phủ đủ 25+34 ROI và gradient độc lập phân bố trên PCB. '
        'Mask kiểm chứng loại vùng chữ dùng để fit, vùng chân hàn và vòng lỗ. '
        'Tìm được chữ hoặc ECC score cao không tự tạo PASS.',
        '', 'Các ngưỡng thử nghiệm được ghi trước khi chạy đầy đủ trong config.json, không nới theo kết quả. '
        'Lowe 0,75 và margin peak 0,09 kế thừa tiêu chí tương ứng hiện có. '
        'Reprojection 4/6 px ở hệ reference gốc tương ứng median/P90 2/3 px ở lưới 1100 px. '
        'Đây là ngưỡng sàng lọc thử nghiệm, chưa hiệu chuẩn bằng ground truth.',
        '', '25 ROI và 34 ROI cũ lấy nguyên trạng từ reference_rois.json của lần thử bốn lỗ. '
        'GUI hiện có bộ thiếu thiếc 32 ROI khác; không sửa hoặc thay thế bộ nào. '
        'Sai lệch với H bốn lỗ chỉ là bất đồng giữa phương pháp, không phải sai số tuyệt đối so với pad thật.',
        '', '## Nguyên nhân FAIL','']
    for method in METHODS:
        lines+=['',f'### {method}','']
        lines += [f'- {count} ảnh: {reason}' for reason,count in Counter(r['reason'] for r in rows if r['method']==method and r['status']=='FAIL').items()]
    original=[r for r in rows if r['method']=='template']
    lines+=['','## Đối chiếu với các pipeline đã lưu','',
        f'- SIFT GUI thực tế: {sum(r["saved_sift_gui_success"] for r in original)}/{len(inputs)} thành công; '
        'gồm các lần bật và tắt Auto Rotation theo log chụp.',
        f'- Bốn lỗ trước đây: {sum(r["saved_four_holes_status"]=="PASS" for r in original)} PASS, '
        f'{sum(r["saved_four_holes_status"]=="FAIL" for r in original)} FAIL, '
        f'{sum(r["saved_four_holes_status"]=="UNCERTAIN" for r in original)} UNCERTAIN.',
        '- Chỉ đọc kết quả SIFT để so sánh; không dùng chúng khởi tạo hoặc quyết định kết quả nhánh L298. '
        'Bộ xác minh mới loại thêm vùng chữ khỏi gradient đối chiếu độc lập; vì thế số PASS không phải '
        'so sánh độ đúng với ground truth dưới mọi điều kiện giống hệt nhau.', '']
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        gain=sum(r['status']=='PASS' and r['saved_four_holes_status']!='PASS' for r in group)
        lost=sum(r['status']!='PASS' and r['saved_four_holes_status']=='PASS' for r in group)
        lines.append(f'- {method}: thêm {gain} PASS so với bốn lỗ, không PASS {lost} ảnh bốn lỗ từng PASS.')
    lines+=['','## Kết luận','',
        'Không đủ cơ sở thay SIFT chỉ vì chữ khớp tốt. Chữ nằm trong vùng hẹp nên H projective '
        'có thể khớp tại chữ nhưng sai lớn ở mép PCB. Chỉ các ca PASS kiểm chứng độc lập mới là ứng viên để duyệt tiếp. '
        'Thiếu bằng chứng phải FAIL, không kết luận PCB sạch.', '',
        '[CSV từng ảnh](per_image.csv) · [Điểm ORB](orb_correspondences.csv) · [ROI](per_roi.csv) · [Cấu hình](config.json)','']
    (out/'BAO_CAO.md').write_text('\n'.join(lines),encoding='utf-8')
    print('DONE '+str(out),flush=True)


if __name__=='__main__':run()
