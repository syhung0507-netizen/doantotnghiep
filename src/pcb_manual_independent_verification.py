"""Independent non-solder PCB checks. Never optimises the supplied homography."""
import csv
import json

import cv2
import numpy as np

from pcb_manual_correspondence import solve,fingerprint,project,dump,sha

CONFIG=dict(grid_rows=3,grid_columns=3,feature_max_side=1800,sift_features=10000,
    descriptor_support_size_factor=3.,lowe_ratio=.75,search_ref_px=64,
    min_matches=6,min_inliers=6,min_inlier_fraction=.70,min_span_fraction=.20,
    max_local_fit_p95_ref_px=3.,max_local_scale_error=.10,max_local_rotation_deg=5.,
    min_local_appearance_correlation=.35,max_pass_median_ref_px=5.,max_pass_error_ref_px=10.,
    min_global_pass_regions=6,min_global_hull_fraction=.45,roi_support_radius_ref_px=350.,
    min_roi_support_points=3,min_feature_uncertainty_ref_px=1.,seed=42)
CONFIG.update(corner_max_points=350,corner_patch_radius=24,corner_small_radius=16,
    min_corner_patch_ncc=.75,min_corner_small_ncc=.70,min_corner_peak_gap=.05,max_corner_reverse_error_ref_px=2.)


def is_confirmed_hole(pair,side):
    evidence=pair.get(side+'_selection',{})
    fit=evidence.get('fit',{})
    return bool(evidence.get('mode')=='verified_local_hole' and fit.get('operator_confirmed')
        and fit.get('fitted_center_verified') and not fit.get('raw_hough_fallback',True)
        and pair.get(side) is not None and np.allclose(pair[side],fit['center_xy'],atol=1e-6,rtol=0))


def solve_four_holes(store):
    indices=[i for i,p in enumerate(store.points) if all(is_confirmed_hole(p,s) for s in ['reference','target'])]
    if len(indices)!=4:raise ValueError('Cần đúng 4 cặp tâm lỗ đã xác nhận. Điểm thủ công bổ sung không dùng để fit H.')
    result=solve([store.points[i] for i in indices],store.manifest['sizes']['reference'],
        store.manifest['sizes']['target'],store.document['rois'])
    for row,i in zip(result['points'],indices):row['id']=i+1
    result.update(point_set_sha256=fingerprint(store.points),fit_pair_indices=indices,
                  fit_uses_only_four_confirmed_holes=True,total_saved_pairs=len(store.points))
    return result


def excluded_mask(image,document,hole_points,pad_extra_margin=0):
    h,w=image.shape;bad=np.zeros((h,w),np.uint8)
    # Fixed reference-coordinate exclusions for printed text and entire corners.
    # Applied to both warped views; source-specific bright structures add masks.
    rectangles=[(0,0,.17,.17),(.83,0,1,.17),(0,.83,.17,1),(.83,.83,1,1),
        (.29,.45,.74,.59),(.02,.54,.095,.79),(.90,.52,.985,.79),(.48,.90,.90,1.)]
    for x,y,xx,yy in rectangles:
        cv2.rectangle(bad,(int(x*w),int(y*h)),(int(xx*w),int(yy*h)),255,-1)
    bad[:35]=bad[-35:]=255;bad[:,:35]=bad[:,-35:]=255
    for pad in document['pads']+document.get('isolated_features_without_pair',[]):
        cv2.circle(bad,tuple(np.rint(pad['center_xy']).astype(int)),int(pad.get('radius_px',75))+35+int(pad_extra_margin),255,-1)
    for point,radius in hole_points:
        cv2.circle(bad,tuple(np.rint(point).astype(int)),int(radius)+65,255,-1)
    bright=(image>=190).astype(np.uint8)*255
    # Fill boxes of large bright structures so ink INSIDE a white sticker is
    # excluded too. All bright texture is conservatively unavailable evidence.
    joined=cv2.morphologyEx(bright,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(joined)
    for k in range(1,count):
        x,y,ww,hh,area=stats[k]
        # The white background can surround the WHOLE board. Filling its bbox
        # would erase all PCB evidence; only interior compact components qualify.
        if area>=1000 and x>0 and y>0 and x+ww<w and y+hh<h and ww<.6*w and hh<.6*h:
            cv2.rectangle(bright,(max(0,x-12),max(0,y-12)),(min(w-1,x+ww+12),min(h-1,y+hh+12)),255,-1)
    bright=cv2.dilate(bright,np.ones((15,15),np.uint8))
    return cv2.bitwise_or(bad,bright)


def features(image,bad):
    scale=min(1.,CONFIG['feature_max_side']/max(image.shape))
    small=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    small=cv2.createCLAHE(2,(8,8)).apply(small)
    allowed=cv2.resize(255-bad,small.shape[::-1],interpolation=cv2.INTER_NEAREST)
    keys,descriptors=cv2.SIFT_create(nfeatures=CONFIG['sift_features']).detectAndCompute(small,allowed)
    if descriptors is None:return np.empty((0,2)),np.empty((0,128),np.float32)
    integral=cv2.integral((bad>0).astype(np.uint8));selected=[];points=[];h,w=image.shape
    for i,key in enumerate(keys):
        p=np.asarray(key.pt)/scale
        radius=max(8.,CONFIG['descriptor_support_size_factor']*key.size/scale)
        x,y=np.floor(p-radius).astype(int);xx,yy=np.ceil(p+radius+1).astype(int)
        if x<0 or y<0 or xx>w or yy>h:continue
        if integral[yy,xx]-integral[y,xx]-integral[yy,x]+integral[y,x]:continue
        selected.append(i);points.append(p)
    return np.asarray(points,float).reshape(-1,2),descriptors[selected]


def gradient(image):
    image=cv2.GaussianBlur(image,(3,3),0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(image,cv2.CV_32F,1,0),cv2.Sobel(image,cv2.CV_32F,0,1))


def corner_patch_matches(ref,query,bad_ref,bad_query):
    """Bounded, reciprocal patch matches of unmasked structural corners only."""
    c=CONFIG;r=c['corner_patch_radius'];s=c['search_ref_px'];h,w=ref.shape
    allowed=cv2.erode(255-bad_ref,np.ones((2*r+3,2*r+3),np.uint8))
    corners=cv2.goodFeaturesToTrack(ref,maxCorners=c['corner_max_points'],qualityLevel=.02,minDistance=16,mask=allowed,blockSize=7)
    if corners is None:return [],0
    integral=cv2.integral((bad_query>0).astype(np.float32))
    matches=[]
    for point in corners[:,0,:]:
        x,y=np.rint(point).astype(int)
        if x-r-s<0 or y-r-s<0 or x+r+s+1>w or y+r+s+1>h:continue
        template=ref[y-r:y+r+1,x-r:x+r+1]
        if template.std()<5:continue
        sx,sy=x-r-s,y-r-s;ex,ey=x+r+s+1,y+r+s+1
        values=cv2.matchTemplate(query[sy:ey,sx:ex],template,cv2.TM_CCOEFF_NORMED)
        n=2*r+1
        sums=integral[sy+n:ey+1,sx+n:ex+1]-integral[sy:ey-n+1,sx+n:ex+1]-integral[sy+n:ey+1,sx:ex-n+1]+integral[sy:ey-n+1,sx:ex-n+1]
        values[sums>0]=-1
        _,score,_,pos=cv2.minMaxLoc(values)
        if score<c['min_corner_patch_ncc']:continue
        px,py=pos
        if px in (0,values.shape[1]-1) or py in (0,values.shape[0]-1):continue
        other=values.copy();cv2.rectangle(other,(max(0,px-5),max(0,py-5)),(min(other.shape[1]-1,px+5),min(other.shape[0]-1,py+5)),-1,-1)
        if score-float(other.max())<c['min_corner_peak_gap']:continue
        bx,by=px+sx+r,py+sy+r
        small=c['corner_small_radius'];a=ref[y-small:y+small+1,x-small:x+small+1]
        b=query[by-small:by+small+1,bx-small:bx+small+1]
        if min(a.std(),b.std())<5 or float(np.corrcoef(a.ravel(),b.ravel())[0,1])<c['min_corner_small_ncc']:continue
        backward_template=query[by-r:by+r+1,bx-r:bx+r+1]
        back=cv2.matchTemplate(ref[sy:ey,sx:ex],backward_template,cv2.TM_CCOEFF_NORMED)
        _,backscore,_,backpos=cv2.minMaxLoc(back)
        error=np.linalg.norm(np.asarray(backpos)+[sx+r,sy+r]-[x,y])
        if backscore<c['min_corner_patch_ncc'] or error>c['max_corner_reverse_error_ref_px']:continue
        matches.append((np.array([x,y],float),np.array([bx,by],float)))
    return matches,len(corners)


def region_check(box,refpoints,refdesc,qpoints,qdesc,ref,aligned,bad_ref,bad_query,H,extra_pairs=None):
    x,y,xx,yy=box;c=CONFIG;s=c['search_ref_px']
    refids=np.flatnonzero(np.all((refpoints>=[x,y])&(refpoints<[xx,yy]),axis=1))
    qids=np.flatnonzero(np.all((qpoints>=[x-s,y-s])&(qpoints<[xx+s,yy+s]),axis=1))
    out=dict(box_reference_xyxy=box,status='UNCERTAIN',failure_kind='INSUFFICIENT_EVIDENCE',reasons=[],
        reference_features=len(refids),query_features=len(qids),median_ref_px=None,max_ref_px=None,
        median_target_px=None,max_target_px=None,reference_points_xy=[],aligned_points_xy=[])
    local_extra=[(a,b) for a,b in (extra_pairs or []) if x<=a[0]<xx and y<=a[1]<yy]
    if (len(refids)<c['min_matches'] or len(qids)<c['min_matches']) and not local_extra:
        out['reasons']=['too_few_unmasked_structural_features'];return out
    good=[]
    if len(refids)>=2 and len(qids)>=2:
        matcher=cv2.BFMatcher();pairs=matcher.knnMatch(refdesc[refids],qdesc[qids],k=2)
        reverse=matcher.match(qdesc[qids],refdesc[refids]);back={i:m.trainIdx for i,m in enumerate(reverse)}
        good=[m for m,n in pairs if m.distance<c['lowe_ratio']*n.distance and back[m.trainIdx]==m.queryIdx]
    # Deduplicate SIFT orientations at the same physical location.
    chosen=[];useda=set();usedb=set()
    for m in sorted(good,key=lambda m:m.distance):
        a=refpoints[refids[m.queryIdx]];b=qpoints[qids[m.trainIdx]]
        ka=tuple(np.rint(a/3).astype(int));kb=tuple(np.rint(b/3).astype(int))
        if np.linalg.norm(a-b)>s or ka in useda or kb in usedb:continue
        chosen.append((a,b));useda.add(ka);usedb.add(kb)
    out['sift_unique_matches']=len(chosen)
    for a,b in local_extra:
        ka=tuple(np.rint(a/3).astype(int));kb=tuple(np.rint(b/3).astype(int))
        if ka in useda or kb in usedb:continue
        chosen.append((a,b));useda.add(ka);usedb.add(kb)
    out['reciprocal_corner_matches']=len(chosen)-out['sift_unique_matches']
    out['matches']=len(chosen)
    out['candidate_reference_points_xy']=[a.tolist() for a,b in chosen]
    out['candidate_aligned_points_xy']=[b.tolist() for a,b in chosen]
    candidate_errors=[float(np.linalg.norm(a-b)) for a,b in chosen]
    out['unverified_candidate_median_ref_px']=float(np.median(candidate_errors)) if candidate_errors else None
    out['unverified_candidate_max_ref_px']=max(candidate_errors) if candidate_errors else None
    if len(chosen)<c['min_matches']:
        out.update(failure_kind='MATCH_LOCALISATION_UNCERTAIN',reasons=['too_few_unique_reciprocal_matches']);return out
    a,b=np.array(chosen).transpose(1,0,2)
    a=np.ascontiguousarray(a,np.float64);b=np.ascontiguousarray(b,np.float64)
    cv2.setRNGSeed(c['seed'])
    A,inlier=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=5000,confidence=.999)
    if A is None:
        out.update(failure_kind='MATCH_LOCALISATION_UNCERTAIN',reasons=['no_consistent_local_measurement']);return out
    good=inlier.ravel()>0;nin=int(good.sum());fraction=float(good.mean())
    out.update(inliers=nin,inlier_fraction=fraction)
    if nin<c['min_inliers'] or fraction<c['min_inlier_fraction']:
        out.update(failure_kind='MATCH_LOCALISATION_UNCERTAIN',reasons=['not_enough_consistent_correspondences']);return out
    fit=np.linalg.norm(a[good]@A[:,:2].T+A[:,2]-b[good],axis=1)
    span=np.ptp(a[good],axis=0)/[xx-x,yy-y]
    scale=float(np.linalg.norm(A[0,:2]));angle=float(np.degrees(np.arctan2(A[1,0],A[0,0])))
    if min(span)<c['min_span_fraction'] or abs(scale-1)>c['max_local_scale_error'] or abs(angle)>c['max_local_rotation_deg'] or np.percentile(fit,95)>c['max_local_fit_p95_ref_px']:
        out.update(failure_kind='MATCH_LOCALISATION_UNCERTAIN',reasons=['local_measurement_is_degenerate_or_unstable']);return out
    # A is ONLY an identity cross-check for the matched content; NEVER correct H.
    local=np.vstack([A,[0,0,1.]])
    T=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])
    q=cv2.warpPerspective(aligned,T@np.linalg.inv(local),(xx-x,yy-y),borderValue=255)
    qbad=cv2.warpPerspective(bad_query,T@np.linalg.inv(local),(xx-x,yy-y),flags=cv2.INTER_NEAREST,borderValue=255)
    allowed=(bad_ref[y:yy,x:xx]==0)&(qbad==0)
    aa,bb=gradient(ref[y:yy,x:xx])[allowed],gradient(q)[allowed]
    correlation=float(np.corrcoef(aa,bb)[0,1]) if len(aa)>256 and min(aa.std(),bb.std())>1e-6 else -1.
    if not np.isfinite(correlation):correlation=-1.
    out['appearance_after_measurement_correlation']=correlation
    if correlation<c['min_local_appearance_correlation']:
        out.update(failure_kind='MATCH_LOCALISATION_UNCERTAIN',reasons=['matched_structure_identity_not_corroborated']);return out
    # Crucial: evaluate displacement BEFORE any local compensation.
    error=np.linalg.norm(b[good]-a[good],axis=1)
    source_error=np.linalg.norm(project(b[good],H)-project(a[good],H),axis=1)
    status='PASS' if np.median(error)<=c['max_pass_median_ref_px'] and max(error)<=c['max_pass_error_ref_px'] else 'FAIL'
    out.update(status=status,failure_kind='NONE' if status=='PASS' else 'ALIGNMENT_ERROR_EVIDENCE',
        reasons=[] if status=='PASS' else ['independent_structure_displacement_exceeds_limits'],
        median_ref_px=float(np.median(error)),max_ref_px=float(max(error)),
        median_target_px=float(np.median(source_error)),max_target_px=float(max(source_error)),
        local_measurement_fit_p95_ref_px=float(np.percentile(fit,95)),
        reference_points_xy=a[good].tolist(),aligned_points_xy=b[good].tolist(),
        errors_reference_px=error.tolist(),errors_target_px=source_error.tolist(),
        local_measurement_affine=A.tolist(),reference_span_fraction=span.tolist())
    return out


def validate(reference,target,H,document,points):
    H=np.array(H,float,copy=True);original_H=H.copy();h,w=reference.shape
    aligned=cv2.warpPerspective(target,np.linalg.inv(H),(w,h),borderValue=255)
    valid=cv2.warpPerspective(np.full(target.shape,255,np.uint8),np.linalg.inv(H),(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
    holes=[]
    for p in points:
        if p.get('reference_selection',{}).get('mode')=='verified_local_hole':
            f=p['reference_selection']['fit'];holes.append((p['reference'],max(f['radius_axes_xy'])))
    br=excluded_mask(reference,document,holes)
    # The sought residual may move a solder joint outside its nominal disk.
    # Exclude that whole search uncertainty in the query, not only its center.
    bq=excluded_mask(aligned,document,holes,pad_extra_margin=CONFIG['search_ref_px']);bq[valid!=255]=255
    rp,rd=features(reference,br);qp,qd=features(aligned,bq)
    extra,corner_candidates=corner_patch_matches(reference,aligned,br,bq)
    regions=[]
    for row in range(CONFIG['grid_rows']):
        for col in range(CONFIG['grid_columns']):
            box=[int(col*w/3),int(row*h/3),int((col+1)*w/3),int((row+1)*h/3)]
            result=region_check(box,rp,rd,qp,qd,reference,aligned,br,bq,H,extra)
            result.update(id=f'V{row*3+col+1:02}',row=row+1,column=col+1)
            result['allowed_reference_fraction']=float(np.mean(br[box[1]:box[3],box[0]:box[2]]==0))
            result['allowed_query_fraction']=float(np.mean(bq[box[1]:box[3],box[0]:box[2]]==0))
            regions.append(result)
    measured=[r for r in regions if r['status'] in ('PASS','FAIL')]
    errors=[v for r in measured for v in r['errors_reference_px']]
    source_errors=[v for r in measured for v in r['errors_target_px']]
    passed=[r for r in regions if r['status']=='PASS']
    evidence=[(a,b,r['local_measurement_fit_p95_ref_px']) for r in passed for a,b in zip(r['reference_points_xy'],r['aligned_points_xy'])]
    hull_fraction=0.;quadrants=set()
    if evidence:
        allpts=np.array([e[0] for e in evidence]);hull_fraction=float(cv2.contourArea(cv2.convexHull(allpts.astype(np.float32)))/(w*h))
        quadrants=set((allpts[:,0]>w/2).astype(int)+2*(allpts[:,1]>h/2).astype(int))
    global_evidence=bool(len(passed)>=CONFIG['min_global_pass_regions'] and not any(r['status']=='FAIL' for r in regions)
                         and hull_fraction>=CONFIG['min_global_hull_fraction'] and len(quadrants)==4)
    roi_checks=[]
    for roi in document['rois']:
        checks=[]
        for point in roi['pad_centers_xy']:
            near=[e for e in evidence if np.linalg.norm(np.asarray(e[0])-point)<=CONFIG['roi_support_radius_ref_px']]
            check=dict(nearby_pass_features=len(near),supported=False,max_observed_error_bound_ref_px=None)
            if len(near)>=CONFIG['min_roi_support_points']:
                p=np.array([e[0] for e in near]);hull=cv2.convexHull(p.astype(np.float32))
                bound=max(np.linalg.norm(np.asarray(b)-a)+max(CONFIG['min_feature_uncertainty_ref_px'],fit) for a,b,fit in near)
                check.update(max_observed_error_bound_ref_px=float(bound),
                    inside_evidence_hull=bool(cv2.pointPolygonTest(hull,tuple(point),False)>=0),
                    supported=bool(cv2.pointPolygonTest(hull,tuple(point),False)>=0 and bound<=min(5.,roi['context_margin_px'])))
            checks.append(check)
        q=project(roi['polygon_xy'],H);th,tw=target.shape
        inside=bool(np.all(q>=[0,0]) and np.all(q<=[tw-1,th-1]))
        roi_checks.append(dict(roi_id=roi['id'],pad_checks=checks,inside_target=inside,
            independently_supported=bool(inside and all(c['supported'] for c in checks)),nominal_margin_px=roi['context_margin_px']))
    all43=bool(global_evidence and len(roi_checks)==43 and all(r['independently_supported'] for r in roi_checks))
    assert np.array_equal(original_H,H)
    report=dict(configuration=CONFIG,regions=regions,counts={s:sum(r['status']==s for r in regions) for s in ['PASS','FAIL','UNCERTAIN']},
        median_error_reference_px=float(np.median(errors)) if errors else None,max_error_reference_px=float(max(errors)) if errors else None,
        median_error_target_px=float(np.median(source_errors)) if source_errors else None,max_error_target_px=float(max(source_errors)) if source_errors else None,
        verified_feature_errors_count=len(errors),allowed_reference_keypoints=len(rp),allowed_query_keypoints=len(qp),
        structural_corner_candidates=corner_candidates,reciprocal_corner_matches=len(extra),
        pass_feature_hull_fraction=hull_fraction,pass_feature_quadrants=len(quadrants),global_evidence_sufficient=global_evidence,
        roi_checks=roi_checks,all_43_independently_confirmed=all43,H_reference_to_target=H.tolist(),homography_unchanged=True,
        anchor_fit_error_used_as_evidence=False,manual_extra_points_used_as_evidence=False,
        scope='Independent structural geometry only, not solder-defect classification or production permission')
    return report,dict(reference=reference,aligned=aligned,target=target,reference_excluded=br,query_excluded=bq)


def check_store(store,result):
    reference=cv2.imread(store.manifest['reference_path'],0);target=cv2.imread(store.manifest['target_path'],0)
    if reference is None or target is None:raise ValueError('Unreadable original images')
    fit_points=[store.points[i] for i in result.get('fit_pair_indices',range(len(store.points)))]
    report,assets=validate(reference,target,result['H_reference_to_target'],store.document,fit_points)
    report['point_set_sha256']=fingerprint(store.points)
    report['reference_sha256']=sha(store.manifest['reference_path']);report['target_sha256']=sha(store.manifest['target_path'])
    return report,assets


def attach(result,report):
    if result['point_set_sha256']!=report['point_set_sha256'] or not np.allclose(result['H_reference_to_target'],report['H_reference_to_target'],rtol=0,atol=0):
        raise ValueError('Independent evidence belongs to another point set or homography')
    if any(r['status']=='REJECTED_GEOMETRY' for r in result['rois']):
        report['all_43_independently_confirmed']=False
        report['confirmation_blocker']='Original projected ROI geometry was rejected'
    result['independent_verification']=report
    # Four-hole fit residuals are never used to promote ROI statuses.
    for r in result['rois']:
        if report['all_43_independently_confirmed'] and r['status']!='REJECTED_GEOMETRY':
            r['status']='INDEPENDENT_GEOMETRY_CONFIRMED';r['automatic_roi_confirmation']=True
        elif r['status']!='REJECTED_GEOMETRY':r['status']='UNCONFIRMED';r['automatic_roi_confirmation']=False


def export_verification(folder,report,assets):
    out=folder/'independent_verification';out.mkdir(exist_ok=False)
    dump(out/'verification.json',report)
    cv2.imwrite(str(out/'reference_exclusion_mask.png'),assets['reference_excluded'])
    cv2.imwrite(str(out/'aligned_target_exclusion_mask.png'),assets['query_excluded'])
    aligned=cv2.cvtColor(assets['aligned'],cv2.COLOR_GRAY2BGR)
    target=cv2.cvtColor(assets['target'],cv2.COLOR_GRAY2BGR);H=np.asarray(report['H_reference_to_target'])
    colors={'PASS':(0,190,0),'FAIL':(0,0,230),'UNCERTAIN':(0,165,255)}
    cards=[]
    for r in report['regions']:
        x,y,xx,yy=r['box_reference_xyxy'];color=colors[r['status']]
        cv2.rectangle(aligned,(x,y),(xx-1,yy-1),color,3)
        cv2.putText(aligned,r['id']+' '+r['status'],(x+15,y+35),cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)
        poly=project([[x,y],[xx-1,y],[xx-1,yy-1],[x,yy-1]],H)
        cv2.polylines(target,[np.rint(poly).astype(np.int32)],True,color,4)
        cv2.putText(target,r['id']+' '+r['status'],tuple(np.rint(poly.mean(0)).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.85,color,2)
        apts=r['reference_points_xy'] if r['status']!='UNCERTAIN' else r.get('candidate_reference_points_xy',[])
        bpts=r['aligned_points_xy'] if r['status']!='UNCERTAIN' else r.get('candidate_aligned_points_xy',[])
        for a,b in zip(apts,bpts):
            cv2.arrowedLine(aligned,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),color if r['status']!='UNCERTAIN' else (200,170,100),2,tipLength=.2)
        ref=cv2.cvtColor(assets['reference'][y:yy,x:xx],cv2.COLOR_GRAY2BGR)
        query=cv2.cvtColor(assets['aligned'][y:yy,x:xx],cv2.COLOR_GRAY2BGR)
        ref[assets['reference_excluded'][y:yy,x:xx]>0]//=3;query[assets['query_excluded'][y:yy,x:xx]>0]//=3
        card=cv2.hconcat([cv2.resize(ref,(400,400)),cv2.resize(query,(400,400))])
        header=np.full((55,800,3),25,np.uint8)
        text=f"{r['id']} {r['status']} | median={r['median_ref_px']} max={r['max_ref_px']} ref px"
        cv2.putText(header,text[:98],(10,30),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1)
        card=cv2.vconcat([header,card]);cv2.imwrite(str(out/(r['id']+'_comparison.jpg')),card);cards.append(card)
    cv2.imwrite(str(out/'regions_aligned.jpg'),cv2.resize(aligned,(1500,1500)))
    cv2.imwrite(str(out/'regions_on_original.jpg'),cv2.resize(target,(1800,1200)))
    cv2.imwrite(str(out/'region_contact_sheet.jpg'),cv2.vconcat(cards))
    fields=['id','status','failure_kind','reference_features','query_features','matches','inliers','inlier_fraction',
            'median_ref_px','max_ref_px','median_target_px','max_target_px','unverified_candidate_median_ref_px',
            'unverified_candidate_max_ref_px','appearance_after_measurement_correlation','reasons']
    with (out/'region_errors.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in report['regions']:w.writerow({k:';'.join(r['reasons']) if k=='reasons' else r.get(k,'') for k in fields})
    with (out/'roi_independent_support.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['roi_id','nominal_margin_px','inside_target','independently_supported','pad_checks']);w.writeheader();w.writerows(report['roi_checks'])
    fmt=lambda v:'N/A (chưa có bằng chứng đủ tin cậy)' if v is None else f'{v:.3f}'
    lines=['# Kiểm chứng cấu trúc độc lập sau H từ bốn tâm lỗ','',
        f"Vùng: {report['counts']}",
        f"Median / max: {fmt(report['median_error_reference_px'])} / {fmt(report['max_error_reference_px'])} px reference.",
        f"Median / max: {fmt(report['median_error_target_px'])} / {fmt(report['max_error_target_px'])} px ảnh camera.",
        f"Số matching được xác nhận để thống kê: {report['verified_feature_errors_count']}.",
        f"Đủ bằng chứng toàn PCB: {report['global_evidence_sufficient']}; xác nhận đủ 43 ROI: {report['all_43_independently_confirmed']}.",
        'Sai số thống kê chỉ lấy vùng có matching đã kiểm chứng (PASS hoặc FAIL); UNCERTAIN để trống, không gán 0.', '',
        'Các cột unverified_candidate_* và mũi tên nhạt chỉ là vị trí matching đề xuất, không được dùng kết luận H sai/đúng. Không trộn chúng vào median/max đã kiểm chứng.', '',
        '## Phân biệt trạng thái',
        '- PASS: cấu trúc tương ứng đủ bằng chứng và dịch chuyển trước hiệu chỉnh cục bộ nằm trong giới hạn.',
        '- FAIL / ALIGNMENT_ERROR_EVIDENCE: có matching cấu trúc nhất quán và hình ảnh đối chiếu hỗ trợ nhưng vị trí lệch vượt guard.',
        '- UNCERTAIN / INSUFFICIENT_EVIDENCE: thiếu đặc trưng được phép dùng.',
        '- UNCERTAIN / MATCH_LOCALISATION_UNCERTAIN: có đặc trưng nhưng chưa xác định chắc cặp tương ứng. Không kết luận H sai hoặc PCB lỗi.', '',
        '## Độc lập với các tâm lỗ',
        'Bốn tâm chỉ fit H và tạo vùng loại trừ. Không dùng sai số fit 0 px làm bằng chứng. Không tối ưu lại H bằng các đặc trưng kiểm chứng. Local affine chỉ giúp kiểm tra danh tính cấu trúc, sau đó sai lệch vẫn được đo từ H gốc TRƯỚC bù cục bộ.',
        'Mask loại các pad +35 px, toàn bộ góc chứa vòng lỗ, chữ in, vùng sáng/tem lớn và phản sáng. Descriptor bị loại nếu vùng hỗ trợ chạm mask. Không chỉ loại tâm keypoint.',
        'Trên ảnh camera đã warp, mask pad được mở rộng thêm đúng ngân sách tìm 64 px để tránh dùng pad bị dịch ra ngoài vùng danh nghĩa làm bằng chứng.',
        'Chín vùng 3×3; tối thiểu sáu inlier cục bộ, phân bố hai chiều, kiểm chứng gradient ngữ cảnh. Ngưỡng cố định trong configuration; không điều chỉnh theo kết quả lần chạy.',
        'Bổ sung góc Shi–Tomasi với patch 49×49/33×33, tìm có giới hạn ±64 px reference, loại peak cạnh tranh và kiểm tra ngược về reference <=2 px. Cả cửa sổ patch phải tránh mask.',
        'Để xác nhận cả 43 ROI cần >=6 vùng PASS, không có FAIL, bằng chứng ở cả bốn phần PCB, hull phủ >=45% reference và đủ bằng chứng gần cả hai pad của mọi ROI. Bound gần pad phải nhỏ hơn margin gốc, gồm margin 2 px. Đây là guard thử nghiệm, chưa phải chứng nhận đo lường.',
        'Không có annotation pad thật để tính accuracy. Các mask loại chữ/tem là bảo thủ và cần xem hình; vùng không được phép dùng được làm tối trong ảnh đối chiếu. Nếu cấu trúc còn bị che hoặc mask quá rộng, giữ UNCERTAIN.', '',
        '## Tệp',
        'regions_on_original.jpg: vùng kiểm chứng trên ảnh camera. regions_aligned.jpg: dịch chuyển matching trên hệ reference.',
        'region_errors.csv, roi_independent_support.csv, verification.json: số liệu. V01…V09_comparison.jpg và contact sheet: trái reference, phải ảnh camera warp bằng H cố định.',
        'Không phân loại cầu hàn, không sửa H, ROI, dữ liệu huấn luyện hay GUI chính.']
    (out/'BAO_CAO_KIEM_CHUNG.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return out
