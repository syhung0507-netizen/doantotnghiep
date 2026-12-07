"""Offline body-edge localisation then independent two-pad refinement. No holes/model.

python src/experiment_two_step_43_roi.py
"""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from experiment_independent_43_roi import ROOT, ROI_FILE, SOURCE_NAME, sha, dump, mapped, render

CONFIG=dict(body_max_width=1200,body_dark_thresholds=[70,90,110,130,150,170,190],
    body_area_fraction=[.06,.40],max_body_side_ratio=1.25,min_persistent_thresholds=2,
    max_body_corner_disagreement_fraction=.02,local_search_ref_px=48,
    min_pad_annulus_score=.40,min_peak_gap=.04,peak_exclusion_ref_px=8,
    max_pair_rotation_deg=4.,max_pair_scale_error=.05,min_context_correlation=.35,
    min_valid_fraction=.999,body_outline_uncertainty_note='Initial proposal only, not proof of ROI alignment',seed=42)


def gradient(image):
    a=cv2.GaussianBlur(image,(3,3),0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1))


def ordered(points):
    p=np.asarray(points,float);s=p.sum(1);d=p[:,0]-p[:,1]
    return np.asarray([p[np.argmin(s)],p[np.argmax(d)],p[np.argmax(s)],p[np.argmin(d)]])


def locate_body(image,reference_corners):
    scale=CONFIG['body_max_width']/image.shape[1]
    small=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    candidates=[]
    for threshold in CONFIG['body_dark_thresholds']:
        mask=(small<threshold).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area=cv2.contourArea(contour)/small.size
            if not CONFIG['body_area_fraction'][0]<area<CONFIG['body_area_fraction'][1]:continue
            poly=cv2.approxPolyDP(contour,.02*cv2.arcLength(contour,True),True)
            if len(poly)!=4 or not cv2.isContourConvex(poly):continue
            points=ordered(poly[:,0,:]/scale)
            lengths=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)
            if max(lengths)/min(lengths)>CONFIG['max_body_side_ratio']:continue
            if np.min(points[:,0])<15 or np.min(points[:,1])<15:continue
            if np.max(points[:,0])>image.shape[1]-16 or np.max(points[:,1])>image.shape[0]-16:continue
            candidates.append(dict(threshold=threshold,corners=points.tolist(),area_fraction=area))
    clusters=[]
    for i,candidate in enumerate(candidates):
        points=np.asarray(candidate['corners']);width=np.mean(np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1))
        group=[j for j,c in enumerate(candidates) if np.max(np.linalg.norm(np.asarray(c['corners'])-points,axis=1))<=CONFIG['max_body_corner_disagreement_fraction']*width]
        if len({candidates[j]['threshold'] for j in group})>=CONFIG['min_persistent_thresholds']:
            key=tuple(group)
            if key not in clusters:clusters.append(key)
    report=dict(candidates=candidates,persistent_clusters=[list(g) for g in clusters],body_verified=False,
                method='persistent dark-body quadrilateral over thresholds; no screw holes or SIFT')
    if len(clusters)!=1:
        report['error']='No unique stable body quadrilateral';return None,report
    points=np.median([candidates[j]['corners'] for j in clusters[0]],axis=0)
    H=cv2.getPerspectiveTransform(np.float32(reference_corners),points.astype(np.float32))
    report.update(body_verified=True,source_corners_xy=points.tolist(),reference_corners_xy=reference_corners,
        H_reference_to_source=H.tolist(),corner_spread_source_px=float(np.max(np.linalg.norm(
            np.asarray([candidates[j]['corners'] for j in clusters[0]])-points,axis=2))))
    return H,report


def corr(a,b,mask):
    aa,bb=a[mask>0],b[mask>0]
    if len(aa)<100 or min(aa.std(),bb.std())<1e-6:return -1.
    value=float(np.corrcoef(aa,bb)[0,1]);return value if np.isfinite(value) else -1.


def match_pad(center,radius,partner,refgradient,querygradient,valid):
    x,y=np.asarray(center);extent=int(np.ceil(radius*1.4));s=CONFIG['local_search_ref_px'];h,w=refgradient.shape
    x0,y0=np.maximum(0,np.floor([x-extent,y-extent]).astype(int));x1,y1=np.minimum([w,h],np.ceil([x+extent+1,y+extent+1]).astype(int))
    yy,xx=np.mgrid[y0:y1,x0:x1];dx=xx-x;dy=yy-y;distance=np.hypot(dx,dy)
    direction=np.asarray(partner)-center;direction=direction/np.linalg.norm(direction)
    facing=(dx*direction[0]+dy*direction[1])/np.maximum(distance,1)
    # Outer pad appearance; omit the wedge facing the inspected gap so a bridge
    # cannot be used to drag the geometry fit towards itself.
    mask=((distance>=.60*radius)&(distance<=1.3*radius)&(facing<.866)).astype(np.uint8)*255
    template=refgradient[y0:y1,x0:x1]
    sx,sy=np.maximum(0,[x0-s,y0-s]);ex,ey=np.minimum([w,h],[x1+s,y1+s])
    search=querygradient[sy:ey,sx:ex]
    scores=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED,mask=mask)
    scores=np.clip(np.nan_to_num(scores,nan=-1,posinf=-1,neginf=-1),-1,1)
    _,score,_,position=cv2.minMaxLoc(scores);px,py=position
    shift=np.asarray([px+sx-x0,py+sy-y0],float)
    second=scores.copy();rr=CONFIG['peak_exclusion_ref_px']
    cv2.rectangle(second,(max(0,px-rr),max(0,py-rr)),(min(second.shape[1]-1,px+rr),min(second.shape[0]-1,py+rr)),-1,-1)
    competitor=float(np.max(second));gap=float(score-competitor)
    # Width of the connected high-score peak is an uncertainty indicator, not GT.
    plateau=(scores>=score-.03).astype(np.uint8)
    _,labels=cv2.connectedComponents(plateau)
    ys,xs=np.where(labels==labels[py,px])
    uncertainty=float(max(.5,np.percentile(np.hypot(xs-px,ys-py),95)))
    on_boundary=px in (0,scores.shape[1]-1) or py in (0,scores.shape[0]-1)
    target=np.asarray(center)+shift
    roi_valid=valid[py+sy:py+sy+template.shape[0],px+sx:px+sx+template.shape[1]]
    coverage=float(np.mean(roi_valid[mask>0]==255))
    reasons=[]
    if score<CONFIG['min_pad_annulus_score']:reasons.append('weak_pad_outline_similarity')
    if gap<CONFIG['min_peak_gap']:reasons.append('pad_peak_ambiguous')
    if on_boundary:reasons.append('pad_search_boundary_hit')
    if coverage<CONFIG['min_valid_fraction']:reasons.append('pad_missing_source_pixels')
    return dict(reference_center_xy=list(center),found_center_aligned_xy=target.tolist(),shift_ref_px=shift.tolist(),
        score=float(score),competing_score=competitor,peak_gap=gap,peak_uncertainty_ref_px=uncertainty,
        valid_fraction=coverage,passed=not reasons,reasons=reasons)


def check_roi(roi,reference,aligned,refg,qg,valid,bodyH,query):
    a,b=np.asarray(roi['pad_centers_xy'],float);radii=roi['pad_envelope_radii_px']
    pads=[match_pad(a,radii[0],b,refg,qg,valid),match_pad(b,radii[1],a,refg,qg,valid)]
    aa,bb=[np.asarray(p['found_center_aligned_xy']) for p in pads]
    v=b-a;u=bb-aa;z=complex(*u)/complex(*v)
    scale=abs(z);angle=float(np.degrees(np.angle(z)))
    C=np.array([[z.real,-z.imag,0],[z.imag,z.real,0],[0,0,1.]])
    C[:2,2]=aa-C[:2,:2]@a
    H=bodyH@C
    reasons=[f'pad_{i+1}:{reason}' for i,p in enumerate(pads) for reason in p['reasons']]
    if abs(scale-1)>CONFIG['max_pair_scale_error']:reasons.append('pair_spacing_inconsistent')
    if abs(angle)>CONFIG['max_pair_rotation_deg']:reasons.append('pair_direction_inconsistent')
    polygon=np.asarray(roi['polygon_xy']);lo=np.maximum(0,np.floor(polygon.min(0)).astype(int)-64)
    hi=np.minimum(reference.shape[::-1],np.ceil(polygon.max(0)).astype(int)+65)
    x,y=lo;xx,yy=hi
    T=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])
    rect=cv2.warpPerspective(query,T@np.linalg.inv(H),(int(xx-x),int(yy-y)),borderValue=255)
    mask=np.full(rect.shape,255,np.uint8);cv2.fillPoly(mask,[np.rint(polygon-lo).astype(np.int32)],0)
    mask=cv2.erode(mask,np.ones((21,21),np.uint8))
    context=corr(gradient(reference[y:yy,x:xx]),gradient(rect),mask)
    if context<CONFIG['min_context_correlation']:reasons.append('surrounding_structure_not_confirmed')
    # The gap is a measured corridor, NOT required to look clean/empty: solder
    # bridging must not itself make geometric localisation fail.
    unit=(b-a)/np.linalg.norm(b-a);gap_start=a+unit*radii[0];gap_end=b-unit*radii[1]
    gap_length=float(np.dot(gap_end-gap_start,unit));normal=np.array([-unit[1],unit[0]])*3
    gap_polygon=np.array([gap_start-normal,gap_end-normal,gap_end+normal,gap_start+normal])
    source_gap=mapped(gap_polygon,H);qh,qw=query.shape
    gap_inside=bool(np.all(source_gap>=[0,0]) and np.all(source_gap<=[qw-1,qh-1]))
    gap_mask=np.zeros(rect.shape,np.uint8);cv2.fillPoly(gap_mask,[np.rint(gap_polygon-lo).astype(np.int32)],255)
    gap_pixels=rect[gap_mask>0]
    if gap_length<=0 or not gap_inside or len(gap_pixels)==0:reasons.append('gap_geometry_not_available')
    # A small nominal margin cannot be certified by a broad localisation peak.
    uncertainty=max(p['peak_uncertainty_ref_px'] for p in pads)
    if uncertainty>=roi['context_margin_px']:reasons.append('pad_location_uncertainty_exceeds_nominal_margin')
    source_polygon=mapped(polygon,H)
    source_inside=bool(np.all(source_polygon>=[0,0]) and np.all(source_polygon<=[qw-1,qh-1]))
    if not source_inside:reasons.append('roi_outside_source')
    status='PASS' if not reasons else 'UNCERTAIN'
    if not source_inside or scale<.7 or scale>1.3:status='FAIL'
    for p in pads:p['found_center_source_xy']=mapped([p['found_center_aligned_xy']],bodyH)[0].tolist()
    return dict(roi_id=roi['id'],status=status,reasons=reasons,pads=pads,H_reference_to_source=H.tolist(),
        source_polygon_xy=source_polygon.tolist(),local_scale=scale,local_rotation_deg=angle,
        context_gradient_correlation=context,nominal_margin_px=roi['context_margin_px'],
        max_peak_uncertainty_ref_px=uncertainty,gap_length_ref_px=gap_length,gap_source_polygon_xy=source_gap.tolist(),
        gap_inside_source=gap_inside,gap_mean_gray=float(gap_pixels.mean()) if len(gap_pixels) else None,
        gap_note='Position/visibility only; no decision about bridge or solder quantity')


def main():
    found=list(ROOT.rglob(SOURCE_NAME))
    if len(found)!=1:raise ValueError('Exact original BMP missing/ambiguous: '+str(found))
    source=found[0];doc=json.loads(ROI_FILE.read_text(encoding='utf-8'));refpath=ROOT/doc['source_image']
    geompath=refpath.parent/'board_geometry.json';geometry=json.loads(geompath.read_text(encoding='utf-8'))
    protected=[source,ROI_FILE,refpath,geompath,ROOT/'src/test_2.py',ROOT/'src/pcb_mobilenet_inspection.py',
        ROOT/'src/pcb_bridge_hole_alignment.py',ROOT/'src/pcb_scratch_v2_camera_inspection.py',
        ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']
    before={str(p):sha(p) for p in protected}
    if sha(refpath)!=doc['source_sha256']:raise ValueError('Reference hash mismatch')
    out=ROOT/'results'/('two_step_43_roi_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]);out.mkdir()
    dump(out/'configuration.json',CONFIG);dump(out/'protected_before.json',before)
    reference=cv2.imread(str(refpath),0);query=cv2.imread(str(source),0)
    if reference is None or query is None:raise ValueError('Unreadable source/reference')
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    H,body=locate_body(query,geometry['corners_square']);dump(out/'body_localisation.json',body)
    outline=cv2.cvtColor(query,cv2.COLOR_GRAY2BGR)
    if H is not None:
        cv2.polylines(outline,[np.rint(body['source_corners_xy']).astype(np.int32)],True,(255,200,0),5)
    cv2.imwrite(str(out/'body_outline.jpg'),cv2.resize(outline,(1800,1200)))
    rois=doc['rois'];assert len(rois)==43
    if H is None:
        results=[dict(roi_id=r['id'],status='UNCERTAIN',reasons=['body_not_reliably_localised'],
                      H_reference_to_source=None,source_polygon_xy=None) for r in rois]
    else:
        aligned=cv2.warpPerspective(query,np.linalg.inv(H),reference.shape[::-1],borderValue=255)
        valid=cv2.warpPerspective(np.full(query.shape,255,np.uint8),np.linalg.inv(H),reference.shape[::-1],flags=cv2.INTER_NEAREST,borderValue=0)
        cv2.imwrite(str(out/'body_aligned.png'),aligned)
        refg,qg=gradient(reference),gradient(aligned)
        results=[check_roi(r,reference,aligned,refg,qg,valid,H,query) for r in rois]
    render(out,source,reference,query,rois,results)
    counts={s:sum(r['status']==s for r in results) for s in ['PASS','FAIL','UNCERTAIN']}
    report=dict(source_path=str(source),source_size=list(query.shape[::-1]),reference_path=str(refpath),roi_file=str(ROI_FILE),
        holes_used=False,global_sift_gate_used=False,model_executed=False,body=body,counts=counts,results=results,
        status_scope='Experimental geometry only; PASS is not human-confirmed pad annotation or OK solder classification')
    dump(out/'report.json',report)
    fields=['roi_id','status','pad1_score','pad2_score','pad1_shift_ref_px','pad2_shift_ref_px','local_scale','local_rotation_deg',
            'context_gradient_correlation','nominal_margin_px','max_peak_uncertainty_ref_px','gap_length_ref_px','gap_inside_source','reasons']
    with (out/'roi_results.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:
            row={k:r.get(k,'') for k in fields};row['reasons']=';'.join(r['reasons'])
            for i,p in enumerate(r.get('pads',[]),1):row[f'pad{i}_score']=p['score'];row[f'pad{i}_shift_ref_px']=p['shift_ref_px']
            writer.writerow(row)
    unchanged={p:sha(p)==v for p,v in before.items()};dump(out/'preservation_check.json',unchanged)
    assert all(unchanged.values())
    write_report(out,report)
    print('OUTPUT',out,flush=True);print('COUNTS',counts,flush=True)


def write_report(out,report):
    lines=['# Căn chỉnh hai bước — offline', '',f"Ảnh: `{report['source_path']}`",f"Kết quả: {report['counts']}",
        'PASS/FAIL/UNCERTAIN chỉ áp dụng cho giả thuyết hình học, không phải kết luận lỗi cầu hàn. Thiếu bằng chứng giữ UNCERTAIN.', '',
        '## Bước 1: thân PCB',
        'Tìm tứ giác thân tối gần vuông qua nhiều ngưỡng ảnh, kiểm tra tính ổn định của bốn góc thân. Không phát hiện hay sử dụng lỗ vít; không dùng SIFT 45%. Góc reference đọc nguyên từ board_geometry.json hiện có.',
        'Biên thân có thể lẫn bóng hoặc gờ jig: chỉ là định vị thô, không bảo đảm vị trí nội bộ. Xem body_outline.jpg và body_localisation.json.', '',
        '## Bước 2: từng ROI',
        'Warp thô về reference; tìm riêng hai pad trong cửa sổ ±48 px reference. Dùng gradient vành ngoài pad, bỏ hướng về gap để cầu hàn không kéo phép fit. Hai tâm đề xuất xác định hiệu chỉnh similarity riêng từng ROI.',
        'Kiểm tra hai score/peak cạnh tranh, biên tìm kiếm, hướng/khoảng cách hai pad, ngữ cảnh quanh ROI, độ không chắc của peak và khả năng quan sát corridor giữa pad. Không yêu cầu gap tối hay sạch, không phân loại BRIDGE.',
        'Các ngưỡng là guard thử nghiệm cố định trong configuration.json, chưa được hiệu chuẩn bằng pad do người dùng đánh dấu. Không nới để đạt 43/43. Pad hình vuông hoặc thay đổi hình dạng thiếc có thể khiến annulus matcher từ chối đúng vùng.',
        'Độ rộng peak chỉ là chỉ báo mơ hồ, không phải confidence interval đo lường. Không thể chứng minh margin 2 px nếu độ không chắc >= margin.', '',
        '|ROI|Trạng thái|Pad 1 score|Pad 2 score|Tương quan ngữ cảnh|Lý do|','|---|---|---:|---:|---:|---|']
    for r in report['results']:
        pads=r.get('pads',[]);scores=[f"{p['score']:.3f}" for p in pads]+['','']
        lines.append(f"|{r['roi_id']}|{r['status']}|{scores[0]}|{scores[1]}|{r.get('context_gradient_correlation','')}|{'; '.join(r['reasons'])}|")
    lines+=['', '## Tệp kết quả',
        '- overlay_source.jpg và overlay_source_full.png: cả 43 đề xuất, xanh PASS, đỏ FAIL, cam UNCERTAIN.',
        '- comparisons/ROI_001.jpg … ROI_043.jpg và contact_sheet_01…06.jpg: đối chiếu reference/ảnh mới.',
        '- report.json: hai tâm pad trên aligned/source, polygon ROI và corridor gap của từng cặp; roi_results.csv: thống kê.',
        '- preservation_check.json: kiểm tra SHA-256 chín tệp bảo vệ.', '',
        'Không tải MobileNet, không kết nối camera, không sửa GUI hoặc bất kỳ dữ liệu cũ nào. Dừng sau khi xuất kết quả để người dùng kiểm tra.']
    (out/'BAO_CAO_HAI_BUOC.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
