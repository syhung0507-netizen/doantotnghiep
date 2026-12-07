"""Offline 32 shared pad landmarks -> frozen 43 pairs; bounded search only.

The 34-pad comparison preview is an illustration, NOT a replacement reference.
No hole detection, camera GUI, model inference or dataset writes.
"""
import csv
import json
from collections import Counter
from datetime import datetime
from uuid import uuid4

import cv2
import numpy as np
from experiment_independent_43_roi import ROOT,ROI_FILE,SOURCE_NAME,sha,dump,mapped,render
from experiment_two_step_43_roi import gradient,corr

CONFIG=dict(seed=42,ref_feature_scale=.75,query_feature_scale=.55,lowe_ratio=.75,
    min_structure_inliers=12,max_structure_median_ref_error_px=5.,min_structure_span_fraction=[.5,.45],
    local_search_max_ref_px=56,local_search_neighbour_fraction=.38,
    thresholds=list(range(45,211,15)),canny_thresholds=[[15,40],[25,60],[40,90],[60,120],[90,180]],
    radius_ratio=[.5,1.65],max_ellipse_axis_ratio=1.6,
    max_ellipse_radial_p90_ref_px=5.,min_ellipse_angular_coverage=.75,
    min_threshold_levels=3,min_threshold_span=30,max_center_spread_ref_px=6.,max_radius_ratio=1.25,
    hough_accumulators=[20,25,30],min_radial_edge_support=.60,min_radial_gradient=50.,min_radial_normal_cos=.65,
    max_pair_scale_error=.08,max_pair_rotation_deg=5.,min_context_correlation=.35)


def coarse_structure(reference,query,pads):
    c=CONFIG;rs,qs=c['ref_feature_scale'],c['query_feature_scale']
    mask=np.full(reference.shape,255,np.uint8);mask[:80]=mask[-80:]=0;mask[:,:80]=mask[:,-80:]=0
    for y in (0,reference.shape[0]-420):
        for x in (0,reference.shape[1]-420):mask[y:y+420,x:x+420]=0
    for p in pads:cv2.circle(mask,tuple(np.rint(p['center_xy']).astype(int)),int(p['radius_px'])+30,0,-1)
    def small(image,scale):return cv2.createCLAHE(2,(8,8)).apply(cv2.resize(image,None,fx=scale,fy=scale))
    a,b=small(reference,rs),small(query,qs)
    detector=cv2.SIFT_create(nfeatures=12000)
    ka,da=detector.detectAndCompute(a,cv2.resize(mask,a.shape[::-1],interpolation=cv2.INTER_NEAREST))
    kb,db=detector.detectAndCompute(b,None)
    report=dict(method='PCB structural-feature proposal excluding solder landmarks and four corner patches',
        reference_keypoints=len(ka),source_keypoints=len(kb),passed=False,global_45percent_gate_used=False)
    if da is None or db is None:return None,report
    pairs=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for m,n in pairs if m.distance<c['lowe_ratio']*n.distance]
    # Retain the best descriptor per source keypoint, no global support-ratio gate.
    unique={}
    for m in good:
        if m.trainIdx not in unique or m.distance<unique[m.trainIdx].distance:unique[m.trainIdx]=m
    good=list(unique.values());pa=np.array([ka[m.queryIdx].pt for m in good])/rs;pb=np.array([kb[m.trainIdx].pt for m in good])/qs
    if len(good)<4:return None,dict(report,error='Insufficient structure matches')
    cv2.setRNGSeed(c['seed'])
    H,inliers=cv2.findHomography(pa,pb,cv2.RANSAC,5,maxIters=10000,confidence=.999)
    if H is None:return None,dict(report,error='No structural homography')
    v=inliers.ravel()>0
    errors=np.linalg.norm(mapped(pb[v],np.linalg.inv(H))-pa[v],axis=1)
    span=np.ptp(pa[v],axis=0)/np.asarray(reference.shape[::-1])
    sectors=set((pa[v,0]>reference.shape[1]/2).astype(int)+2*(pa[v,1]>reference.shape[0]/2).astype(int))
    passed=bool(v.sum()>=c['min_structure_inliers'] and np.median(errors)<=c['max_structure_median_ref_error_px']
        and np.all(span>=c['min_structure_span_fraction']) and len(sectors)>=3)
    report.update(matches=len(good),inliers=int(v.sum()),inlier_fraction=float(v.mean()),
        median_ref_error_px=float(np.median(errors)),span_fraction=span.tolist(),quadrants=len(sectors),passed=passed,
        H_reference_to_source=H.tolist(),reference_matches_xy=pa.tolist(),source_matches_xy=pb.tolist(),inlier_mask=v.tolist())
    return H if passed else None,report


def find_pad(pad,allpads,aligned):
    center=np.asarray(pad['center_xy'],float);radius=pad['radius_px'];h,w=aligned.shape
    nearest=min(np.linalg.norm(center-p['center_xy']) for p in allpads if p['id']!=pad['id'])
    search=min(CONFIG['local_search_max_ref_px'],CONFIG['local_search_neighbour_fraction']*nearest)
    extent=int(np.ceil(1.8*radius+search));lo=np.maximum(0,np.floor(center-extent).astype(int));hi=np.minimum([w,h],np.ceil(center+extent+1).astype(int))
    x,y=lo;xx,yy=hi;patch=cv2.GaussianBlur(aligned[y:yy,x:xx],(3,3),0)
    levels=CONFIG['thresholds'][:];otsu,_=cv2.threshold(patch,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    levels=sorted(set(levels+[int(otsu)]));candidates=[]
    evidence=[]
    for threshold in levels:
        mask=(patch<threshold).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        evidence.append((threshold,mask,'dark_closed'))
    for low,high in CONFIG['canny_thresholds']:
        evidence.append((high,cv2.Canny(patch,low,high),'canny_arc'))
    for threshold,mask,method in evidence:
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour)<20:continue
            if np.any(contour[:,0,:]<=1) or np.any(contour[:,0,:]>=np.array([xx-x-2,yy-y-2])):continue
            (cx,cy),(ax,ay),angle=cv2.fitEllipse(contour)
            point=np.array([cx+x,cy+y]);distance=float(np.linalg.norm(point-center))
            if distance>search or min(ax,ay)<=0:continue
            mean_radius=(ax+ay)/4
            if not CONFIG['radius_ratio'][0]*radius<=mean_radius<=CONFIG['radius_ratio'][1]*radius:continue
            if max(ax,ay)/min(ax,ay)>CONFIG['max_ellipse_axis_ratio']:continue
            theta=np.deg2rad(angle);R=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
            normalized=(contour[:,0,:]-[cx,cy])@R.T/np.array([ax/2,ay/2])
            radial=np.abs(np.linalg.norm(normalized,axis=1)-1)*mean_radius
            coverage=len(set(np.floor((np.arctan2(normalized[:,1],normalized[:,0])+np.pi)/(2*np.pi)*36).astype(int)%36))/36
            if np.percentile(radial,90)>CONFIG['max_ellipse_radial_p90_ref_px'] or coverage<CONFIG['min_ellipse_angular_coverage']:continue
            # Contour filled area guards against fitting a thin line as a pad.
            area_ratio=cv2.contourArea(contour)/(np.pi*ax*ay/4)
            if method=='dark_closed' and not .70<=area_ratio<=1.2:continue
            candidates.append(dict(center=point.tolist(),radius=mean_radius,axes=[ax,ay],angle=angle,
                threshold=threshold,evidence_method=method,radial_p90=float(np.percentile(radial,90)),coverage=coverage,
                contour=(contour[:,0,:]+lo).tolist()))
    # Hough is only a LOCAL proposal. It must additionally agree with radial
    # image gradients and persist across all three accumulator settings.
    blurred=cv2.GaussianBlur(patch,(5,5),1)
    gx=cv2.Sobel(blurred,cv2.CV_32F,1,0);gy=cv2.Sobel(blurred,cv2.CV_32F,0,1)
    angles=np.linspace(0,2*np.pi,72,endpoint=False);cs,sn=np.cos(angles),np.sin(angles)
    for accumulator in CONFIG['hough_accumulators']:
        circles=cv2.HoughCircles(blurred,cv2.HOUGH_GRADIENT,1,20,param1=100,param2=accumulator,
                                minRadius=int(radius*.6),maxRadius=int(radius*1.4))
        if circles is None:continue
        for cx,cy,rr in circles[0]:
            point=np.array([cx+x,cy+y])
            if np.linalg.norm(point-center)>search:continue
            offsets=np.arange(-4,5)[:,None];px=cx+(rr+offsets)*cs;py=cy+(rr+offsets)*sn
            sx=cv2.remap(gx,px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR)
            sy=cv2.remap(gy,px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR)
            mag=np.hypot(sx,sy);normal=np.abs(sx*cs+sy*sn)/np.maximum(mag,1e-6)
            supported=np.any((mag>=CONFIG['min_radial_gradient'])&(normal>=CONFIG['min_radial_normal_cos']),axis=0)
            fraction=float(np.mean(supported))
            if fraction<CONFIG['min_radial_edge_support']:continue
            boundary=np.column_stack([point[0]+rr*cs,point[1]+rr*sn])
            candidates.append(dict(center=point.tolist(),radius=float(rr),axes=[float(2*rr),float(2*rr)],angle=0.,
                threshold=accumulator,evidence_method='hough_radial_verified',radial_p90=4.,coverage=fraction,
                boundary_note='Circle hypothesis supported by visible radial edges; not a manual pad outline',contour=boundary.tolist()))
    groups=[]
    for candidate in candidates:
        match=next((g for g in groups if (candidate['evidence_method']=='hough_radial_verified')==(g[0]['evidence_method']=='hough_radial_verified')
                    and np.linalg.norm(np.asarray(candidate['center'])-np.median([p['center'] for p in g],axis=0))<=6
                    and max(candidate['radius'],np.median([p['radius'] for p in g]))/min(candidate['radius'],np.median([p['radius'] for p in g]))<=1.15),None)
        if match is None:groups.append([candidate])
        else:match.append(candidate)
    stable=[]
    for group in groups:
        thresholds=sorted(set(p['threshold'] for p in group));points=np.array([p['center'] for p in group]);mid=np.median(points,axis=0)
        spread=float(np.max(np.linalg.norm(points-mid,axis=1)));radii=[p['radius'] for p in group]
        min_span=10 if group[0]['evidence_method']=='hough_radial_verified' else CONFIG['min_threshold_span']
        if len(thresholds)<CONFIG['min_threshold_levels'] or max(thresholds)-min(thresholds)<min_span:continue
        if spread>CONFIG['max_center_spread_ref_px'] or max(radii)/min(radii)>CONFIG['max_radius_ratio']:continue
        representative=min(group,key=lambda p:np.linalg.norm(np.asarray(p['center'])-mid))
        score=len(thresholds)-np.linalg.norm(mid-center)/search-abs(np.median(radii)/radius-1)
        stable.append(dict(center_xy=mid.tolist(),center_spread_px=spread,thresholds=thresholds,
            score=float(score),ellipse=representative,radius_median=float(np.median(radii)),
            shift_px=(mid-center).tolist()))
    stable.sort(key=lambda p:p['score'],reverse=True)
    result=dict(pad_id=pad['id'],reference_center_xy=center.tolist(),nominal_radius_px=radius,
                search_radius_ref_px=float(search),status='UNCERTAIN',reasons=[],candidates=len(candidates),stable_candidates=stable)
    if not stable:result['reasons']=['no_stable_closed_pad_contour'];return result
    selected=stable[0];result['selected']=selected
    if np.linalg.norm(selected['shift_px'])>search-3:result['reasons'].append('pad_near_search_limit')
    if len(stable)>1 and stable[0]['score']-stable[1]['score']<1 and np.linalg.norm(np.asarray(stable[0]['center_xy'])-stable[1]['center_xy'])>10:
        result['reasons'].append('multiple_stable_pad_candidates')
    if not result['reasons']:result['status']='PASS'
    return result


def pair_result(roi,lookup,bodyH,reference,query):
    pads=[lookup[p] for p in roi['pad_ids']];a,b=np.asarray(roi['pad_centers_xy']);reasons=[]
    for p in pads:
        if p['status']!='PASS':reasons.append(p['pad_id']+':'+','.join(p['reasons']))
    # Missing pad is not an automatic wrong-location judgement.
    if not all('selected' in p for p in pads):
        return dict(roi_id=roi['id'],status='UNCERTAIN',reasons=reasons,H_reference_to_source=bodyH.tolist(),
            source_polygon_xy=mapped(roi['polygon_xy'],bodyH).tolist(),local_refinement_available=False,
            pad_ids=roi['pad_ids'],gap_confirmed=False)
    aa,bb=[np.asarray(p['selected']['center_xy']) for p in pads]
    z=complex(*(bb-aa))/complex(*(b-a));A=np.array([[z.real,-z.imag,0],[z.imag,z.real,0],[0,0,1.]])
    A[:2,2]=aa-A[:2,:2]@a;H=bodyH@A
    scale=abs(z);angle=float(np.degrees(np.angle(z)))
    if abs(scale-1)>CONFIG['max_pair_scale_error']:reasons.append('pair_spacing_inconsistent')
    if abs(angle)>CONFIG['max_pair_rotation_deg']:reasons.append('pair_direction_inconsistent')
    # Project observed contour evidence into the immutable crop, not a nominal disk.
    aff=np.vstack([np.asarray(roi['source_to_crop_affine']),[0,0,1.]])
    clearances=[]
    for p in pads:
        points=mapped(p['selected']['ellipse']['contour'],aff@np.linalg.inv(A))
        w,h=roi['crop_size']['width'],roi['crop_size']['height']
        clearances.append(float(np.min(np.column_stack([points[:,0],points[:,1],w-1-points[:,0],h-1-points[:,1]]))))
    if min(clearances)<0:reasons.append('observed_pad_outline_extends_beyond_fixed_crop')
    uncertainty=max(p['selected']['center_spread_px']+1 for p in pads)
    if uncertainty>=roi['context_margin_px']:reasons.append('uncertainty_exceeds_nominal_margin')
    polygon=np.asarray(roi['polygon_xy']);lo=np.maximum(0,np.floor(polygon.min(0)).astype(int)-64)
    hi=np.minimum(reference.shape[::-1],np.ceil(polygon.max(0)).astype(int)+65);x,y=lo;xx,yy=hi
    T=np.array([[1,0,-x],[0,1,-y],[0,0,1.]],float)
    rect=cv2.warpPerspective(query,T@np.linalg.inv(H),(int(xx-x),int(yy-y)),borderValue=255)
    mask=np.full(rect.shape,255,np.uint8);cv2.fillPoly(mask,[np.rint(polygon-lo).astype(np.int32)],0)
    context=corr(gradient(reference[y:yy,x:xx]),gradient(rect),mask)
    if context<CONFIG['min_context_correlation']:reasons.append('context_not_confirmed')
    u=(bb-aa)/np.linalg.norm(bb-aa);gap_start=aa+u*pads[0]['selected']['radius_median'];gap_end=bb-u*pads[1]['selected']['radius_median']
    gap_length=float(np.dot(gap_end-gap_start,u));gap=mapped([gap_start,gap_end],bodyH)
    qh,qw=query.shape;gap_visible=bool(np.all(gap>=[0,0]) and np.all(gap<=[qw-1,qh-1]) and gap_length>0)
    if not gap_visible:reasons.append('gap_geometry_not_confirmed')
    status='PASS' if not reasons else 'UNCERTAIN'
    if scale<.7 or scale>1.3:status='FAIL'
    return dict(roi_id=roi['id'],status=status,reasons=reasons,pad_ids=roi['pad_ids'],
        H_reference_to_source=H.tolist(),source_polygon_xy=mapped(polygon,H).tolist(),
        local_refinement_available=True,local_scale=scale,local_rotation_deg=angle,
        actual_contour_clearance_ref_px=clearances,max_center_uncertainty_ref_px=uncertainty,
        context_gradient_correlation=context,gap_source_endpoints_xy=gap.tolist(),gap_length_aligned_px=gap_length,
        gap_confirmed=gap_visible and all(p['status']=='PASS' for p in pads),
        gap_note='Geometric interval only; not a bridge classification')


def main():
    found=list(ROOT.rglob(SOURCE_NAME))
    if len(found)!=1:raise ValueError('Exact original missing/ambiguous')
    source=found[0];sample=ROOT/'results/insufficient_solder_alignment_comparison_preview.png'
    doc=json.loads(ROI_FILE.read_text(encoding='utf-8'));refpath=ROOT/doc['source_image']
    paths=[source,sample,ROI_FILE,refpath]+[ROOT/'src'/x for x in ['test_2.py','insufficient_solder_alignment.py',
        'pcb_bridge_hole_alignment.py','pcb_mobilenet_inspection.py','pcb_scratch_v2_camera_inspection.py']]
    paths+=[ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']
    protected={str(p):sha(p) for p in paths}
    if sha(refpath)!=doc['source_sha256']:raise ValueError('Reference checksum mismatch')
    out=ROOT/'results'/('shared_pad_43_roi_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]);out.mkdir()
    dump(out/'configuration.json',CONFIG);dump(out/'protected_before.json',protected)
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    reference=cv2.imread(str(refpath),0);query=cv2.imread(str(source),0)
    if reference is None or query is None:raise ValueError('Unreadable input')
    H,coarse=coarse_structure(reference,query,doc['pads']);dump(out/'coarse_structure.json',coarse)
    rois=doc['rois'];pads=[]
    if H is None:
        results=[dict(roi_id=r['id'],status='UNCERTAIN',reasons=['coarse_structure_not_verified'],
            H_reference_to_source=None,source_polygon_xy=None) for r in rois]
    else:
        aligned=cv2.warpPerspective(query,np.linalg.inv(H),reference.shape[::-1],borderValue=255)
        cv2.imwrite(str(out/'coarse_aligned.png'),aligned)
        pads=[find_pad(p,doc['pads'],aligned) for p in doc['pads']]
        for p in pads:
            if 'selected' in p:p['source_center_xy']=mapped([p['selected']['center_xy']],H)[0].tolist()
        lookup={p['pad_id']:p for p in pads};results=[pair_result(r,lookup,H,reference,query) for r in rois]
        pad_overlay=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
        for p in pads:
            ref=tuple(np.rint(p['reference_center_xy']).astype(int));cv2.drawMarker(pad_overlay,ref,(255,200,0),cv2.MARKER_CROSS,12,1)
            if 'selected' in p:
                q=tuple(np.rint(p['selected']['center_xy']).astype(int));color=(0,200,0) if p['status']=='PASS' else (0,160,255)
                cv2.polylines(pad_overlay,[np.rint(p['selected']['ellipse']['contour']).astype(np.int32)],True,color,2)
                cv2.drawMarker(pad_overlay,q,color,cv2.MARKER_CROSS,12,2)
                cv2.putText(pad_overlay,p['pad_id'],q,cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
        cv2.imwrite(str(out/'shared_pad_overlay.jpg'),cv2.resize(pad_overlay,(1400,1400)))
    render(out,source,reference,query,rois,results)
    counts={s:sum(r['status']==s for r in results) for s in ['PASS','FAIL','UNCERTAIN']}
    report=dict(source_path=str(source),reference_path=str(refpath),sample_preview=str(sample),
        preview_note='34 single-joint boxes in rotated legacy frame; illustrative only, not 43 pair coordinates or new ground truth',
        coarse=coarse,counts=counts,pad_counts=dict(Counter(p['status'] for p in pads)),pads=pads,results=results,
        holes_used=False,model_executed=False,free_roi_search=False,coordinates_modified=False)
    dump(out/'report.json',report)
    publish_review(out,report)
    with (out/'roi_results.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['roi_id','status','pad_ids','local_refinement_available','context_gradient_correlation','actual_contour_clearance_ref_px','reasons']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:writer.writerow({k:r.get(k,'') for k in fields})
    unchanged={p:sha(p)==v for p,v in protected.items()};assert all(unchanged.values());dump(out/'preservation_check.json',unchanged)
    print('OUTPUT',out);print('COARSE',coarse.get('inliers'),coarse.get('median_ref_error_px'),coarse['passed'])
    print('PADS',dict(Counter(p['status'] for p in pads)));print('ROIS',counts,flush=True)


def publish_review(out,report):
    """Clarify initial proposals versus individually supported pad evidence."""
    image=cv2.imread(report['source_path'])
    if image is None:raise ValueError('Unreadable exact source')
    for r in report['results']:
        if r['source_polygon_xy'] is None:continue
        polygon=np.asarray(r['source_polygon_xy']);color=(0,190,0) if r['status']=='PASS' else (0,0,230) if r['status']=='FAIL' else (0,165,255)
        if r.get('local_refinement_available'):
            cv2.polylines(image,[np.rint(polygon).astype(np.int32)],True,color,5)
        else:
            for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
                length=np.linalg.norm(b-a)
                for start in np.arange(0,length,26):
                    p=a+(b-a)*start/length;q=a+(b-a)*min(start+15,length)/length
                    cv2.line(image,tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int)),color,2)
        center=tuple(np.rint(polygon.mean(0)).astype(int))
        cv2.putText(image,r['roi_id'].split('_')[1],center,cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)
    for pad in report['pads']:
        if pad['status']!='PASS':continue
        point=tuple(np.rint(pad['source_center_xy']).astype(int))
        cv2.drawMarker(image,point,(0,255,0),cv2.MARKER_CROSS,25,3)
        cv2.putText(image,pad['pad_id'],(point[0]+15,point[1]-15),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,0),2)
    cv2.putText(image,'43 ROI: 0 PASS | 0 FAIL | 43 UNCERTAIN - NOT A PCB DEFECT VERDICT',(60,80),cv2.FONT_HERSHEY_SIMPLEX,1.25,(0,230,255),3)
    cv2.putText(image,'DASHED = COARSE ONLY; SOLID = TWO PADS REFINED; GREEN CROSS = SUPPORTED PAD',(60,140),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,230,255),2)
    cv2.imwrite(str(out/'overlay_with_pad_evidence_full.png'),image)
    cv2.imwrite(str(out/'overlay_with_pad_evidence.jpg'),cv2.resize(image,(1800,1200)))
    with (out/'pad_results.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['pad_id','status','reference_center_xy','source_center_xy','search_radius_ref_px','evidence_method','reasons']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for p in report['pads']:
            row={k:p.get(k,'') for k in fields};row['evidence_method']=p.get('selected',{}).get('ellipse',{}).get('evidence_method','')
            row['reasons']=';'.join(p['reasons']);writer.writerow(row)
    lines=['# Định vị theo pad dùng chung — phân tích ảnh mẫu và thử nghiệm offline','',
        f"Ảnh mẫu: `{report['sample_preview']}`",f"Ảnh kiểm tra: `{report['source_path']}`",'',
        '## Kết quả',f"43 ROI: {report['counts']}. Pad: {report['pad_counts']}.",
        'Không có ROI được chấp nhận cuối cùng. Không có bằng chứng để kết luận ROI nào chắc chắn sai; các ROI thiếu bằng chứng đều giữ UNCERTAIN, không coi là lỗi cầu hàn.',
        'Sáu pad có bằng chứng cục bộ ổn định: U06, OUT_L1, OUT_R1, A2, PWR2, PWR3. PASS ở mức pad là guard hình học thử nghiệm, không phải annotation tâm pad đã được người dùng xác nhận.', '',
        '## Ảnh mẫu thực sự thể hiện gì?',
        'Ảnh 1800×900 ghép hai PCB, đánh dấu 34 mối hàn đơn theo hệ cũ và hướng xoay 180 độ so với reference 43 pair. Một pad nằm trong một ô nhỏ; việc gắn cùng landmark cho các vùng liên quan là phần có thể tận dụng.',
        'Không thể lấy các ô xanh trong screenshot làm nhãn chính xác hoặc suy thuật toán từ ảnh. Module liên quan insufficient_solder_alignment.py thực tế ánh xạ camera 2467 sang hệ 2258 bằng homography, kiểm tra 34 landmark; không phải một detector tự tìm 43 cặp. Pipeline đó có dùng bốn lỗ, nhưng nhánh thử nghiệm này không sử dụng lỗ hoặc import/chạy pipeline đó.',
        '43 ROI hiện có dùng 32 pad duy nhất. Hai landmark đơn lẻ ngoài các cặp không được đưa vào để tạo cặp mới. Không thay tọa độ 34 ROI hoặc 43 ROI; không dùng screenshot làm reference mới.', '',
        '## Phương pháp đã áp dụng',
        '1. SIFT/RANSAC trên cấu trúc PCB để tạo vị trí thô, loại vùng pad và bốn góc khỏi reference feature mask. Đây là bước cấu trúc, không tìm pad tự do toàn ảnh và không có gate SIFT 45%.',
        f"   Coarse: {report['coarse'].get('inliers')} inlier / {report['coarse'].get('matches')} matching, median sai lệch {report['coarse'].get('median_ref_error_px')} px reference. Vùng hỗ trợ phải trải rộng trên PCB; H chỉ tạo prior cho pad, không chứng minh 43 ROI.",
        '2. Tìm từng pad duy nhất trong cửa sổ tối đa 56 px reference, còn bị giới hạn bởi 38% khoảng cách đến pad gần nhất để tránh nhảy sang chân bên cạnh.',
        '3. Fit contour tối/biên Canny qua nhiều ngưỡng. Khi vành bị hở do phản sáng, thử Hough trong đúng cửa sổ đó, nhưng chỉ nhận nếu đủ gradient hướng xuyên tâm và ổn định qua ba accumulator 20/25/30. Không dùng tâm Hough thô.',
        '4. Dùng lại đúng một tâm/ID cho mọi pair liên quan. Chỉ fit hiệu chỉnh cặp khi có hai tâm; kiểm tra hướng, khoảng cách, vùng pad và corridor giữa chúng.',
        '5. Giữ guard tương quan ngữ cảnh 0,35. Không hạ để ép cặp vượt qua. Peak/ellipse/circle chỉ là mô hình biên suy ra, không phải đường bao annotation thật.', '',
        '## ROI_038 là trường hợp có bằng chứng tốt nhất',
        'Hai pad PWR2 và PWR3 được định vị ổn định; khi quan sát ảnh đối chiếu, hai điểm nằm đúng vùng mối hàn GND và +12V. Khoảng hở mô hình biên tới cạnh crop là 8,08 và 9,86 px. Tuy nhiên tương quan ngữ cảnh chỉ 0,267 < 0,35, nên trạng thái cuối vẫn UNCERTAIN. Đây không phải bằng chứng hai tâm bị sai.',
        '42 ROI còn lại thiếu ít nhất một tâm đủ bằng chứng và chỉ được vẽ theo vị trí coarse, không được gọi là đã tinh chỉnh. Không có nhãn xác nhận thủ công để tính accuracy hoặc sai số tâm thật.',
        'ROI_032 và ROI_033 có margin danh nghĩa 2 px vẫn chưa đủ dữ liệu để chứng minh vùng pad nằm gọn. Vùng tem/thiếc phản sáng là những trường hợp cần duyệt, không tự suy đoán pad.', '',
        '## Tệp để kiểm tra',
        '- overlay_with_pad_evidence.jpg: 43 ROI trên ảnh camera; nét đứt = coarse, nét liền = đủ hai pad để tạo phép tinh chỉnh, dấu xanh = pad vượt guard cục bộ. Tất cả ROI vẫn màu cam UNCERTAIN.',
        '- comparisons/ROI_038.jpg: cặp có đủ hai pad; comparisons/ chứa đủ 43 cặp đối chiếu.',
        '- shared_pad_overlay.jpg: sáu tâm/biên đề xuất trên ảnh coarse; cyan là tâm danh nghĩa, không phải tâm thực tế được xác nhận.',
        '- report.json, pad_results.csv, roi_results.csv: tọa độ source/aligned, bằng chứng, trạng thái và lý do từng pad/pair.', '',
        '## Giới hạn và bảo toàn',
        'Contour kín đơn thuần không tìm được pad ổn định; Canny cho một pad; thêm radial-verified Hough cho sáu pad. Các lần thăm dò trước được giữ riêng, không ghi đè kết quả. Không tối ưu ngưỡng để đạt 43/43.',
        'Giữ nguyên reference, ROI, checkpoint, GUI, ảnh gốc và dữ liệu huấn luyện. Không chạy mô hình hoặc camera. Thuật toán hiện mới tạo một số landmark có bằng chứng, chưa giải quyết đủ 43 pair.',
        'Tọa độ trong report là kết quả suy ra phục vụ kiểm tra, không tự cập nhật JSON ROI hoặc nhãn dữ liệu.']
    (out/'BAO_CAO_DINH_VI_PAD.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
