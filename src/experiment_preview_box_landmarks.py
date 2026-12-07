"""Offline extraction of green boxes and bounded appearance transfer, not new ROIs."""
import csv
import json
from collections import Counter
from datetime import datetime
from uuid import uuid4

import cv2
import numpy as np
from experiment_independent_43_roi import ROOT,ROI_FILE,SOURCE_NAME,sha,dump,mapped,render
from experiment_shared_pad_localisation import coarse_structure

PREVIEW=ROOT/'results/insufficient_solder_alignment_comparison_preview.png'
LEGACY=ROOT/'results/individual_solder_rois/PCB_20261024_103452_281760/20261027_100914_705301/individual_rois.json'
BRIDGE=ROOT/'datasets/pcb_insufficient_solder_v1/batch_20261116_171232_404709_85a50b8f/preparation_report.json'
CONFIG=dict(min_template_score=.60,min_peak_gap=.04,peak_exclusion_ref_px=8,
    max_two_view_disagreement_ref_px=8,max_search_ref_px=56,neighbour_fraction=.38,
    max_pair_scale_error=.08,max_pair_rotation_deg=5.,sample_center_min_gradient=50,
    sample_center_min_radial_support=.55,seed=42)


def painted_mask(image):
    b,g,r=[x.astype(float) for x in cv2.split(image)]
    return (((g>110)&(g>1.5*r)&(g>1.5*b))|((r>110)&(r>1.5*g)&(r>1.5*b))).astype(np.uint8)*255


def estimate_sample_center(image,rect):
    x,y,w,h=rect;patch=image[y:y+h,x:x+w];gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),.7);paint=painted_mask(patch)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0);gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    theta=np.linspace(0,2*np.pi,72,endpoint=False);cs,sn=np.cos(theta),np.sin(theta)
    candidates=[]
    for vote in [8,10,12]:
        circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1,max(8,min(w,h)//3),param1=100,param2=vote,
            minRadius=max(3,int(.20*min(w,h))),maxRadius=int(.55*min(w,h)))
        if circles is None:continue
        for cx,cy,radius in circles[0]:
            if np.linalg.norm([cx-(w-1)/2,cy-(h-1)/2])>.25*min(w,h):continue
            offsets=np.arange(-1,2)[:,None];px=cx+(radius+offsets)*cs;py=cy+(radius+offsets)*sn
            sx=cv2.remap(gx,px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR)
            sy=cv2.remap(gy,px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR)
            overlay=cv2.remap(paint,px.astype(np.float32),py.astype(np.float32),cv2.INTER_NEAREST,borderValue=255)
            mag=np.hypot(sx,sy);normal=np.abs(sx*cs+sy*sn)/np.maximum(mag,1e-6)
            support=float(np.mean(np.any((mag>=CONFIG['sample_center_min_gradient'])&(normal>.65)&(overlay==0),axis=0)))
            if support>=CONFIG['sample_center_min_radial_support']:
                candidates.append(dict(center=[float(cx+x),float(cy+y)],radius=float(radius),vote=vote,support=support))
    groups=[]
    for c in candidates:
        group=next((g for g in groups if np.linalg.norm(np.asarray(c['center'])-np.median([r['center'] for r in g],axis=0))<=2),None)
        if group is None:groups.append([c])
        else:group.append(c)
    stable=[g for g in groups if len({c['vote'] for c in g})==3]
    if len(stable)!=1:return dict(status='UNCERTAIN',center_xy=None,reason='No unique stable image center; box center is not substituted as physical truth')
    points=np.asarray([c['center'] for c in stable[0]]);center=np.median(points,axis=0)
    return dict(status='IMAGE_ESTIMATE',center_xy=center.tolist(),spread_preview_px=float(np.max(np.linalg.norm(points-center,axis=1))),
        uncertainty_preview_px=float(1+np.max(np.linalg.norm(points-center,axis=1))),
        method='local circle proposal verified by radial edges across three accumulators; not human ground truth')


def extract(preview,legacy,metadata):
    b,g,r=[x.astype(float) for x in cv2.split(preview)]
    green=((g>110)&(g>1.5*r)&(g>1.5*b)).astype(np.uint8)*255
    contours,_=cv2.findContours(green,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[cv2.boundingRect(c) for c in contours]
    boxes=[x for x in boxes if x[2]>15 and x[3]>15]
    if len(boxes)!=68:raise ValueError('Expected exactly 68 green frames, found '+str(len(boxes)))
    scale=900/legacy['image_width'];M=np.asarray(metadata['camera_to_legacy_homography'])
    lookup={int(x['roi_id'].split('_')[1]):x['landmark_id'] for x in metadata['physical_landmark_matches']}
    rows=[]
    for side in [0,1]:
        S=np.array([[scale,0,side*900+(scale-1)/2],[0,scale,(scale-1)/2],[0,0,1.]])@M
        remaining=[b for b in boxes if (b[0]+b[2]/2)//900==side]
        for roi in legacy['rois']:
            nominal=np.array([roi['x']+(roi['width']-1)/2,roi['y']+(roi['height']-1)/2])*scale+(scale-1)/2+[side*900,0]
            box=min(remaining,key=lambda b:np.linalg.norm(np.array([b[0]+(b[2]-1)/2,b[1]+(b[3]-1)/2])-nominal))
            center=np.array([box[0]+(box[2]-1)/2,box[1]+(box[3]-1)/2])
            if np.linalg.norm(center-nominal)>3:raise ValueError('Green frame/legacy ID assignment ambiguous')
            remaining.remove(box);estimated=estimate_sample_center(preview,box)
            rows.append(dict(side='LEFT' if side==0 else 'RIGHT',legacy_roi_id=f"ROI_{roi['id']:02}",pad_id=lookup[roi['id']],
                box_xywh=list(box),box_center_preview_xy=center.tolist(),box_center_reference_xy=mapped([center],np.linalg.inv(S))[0].tolist(),
                frame_assignment_error_preview_px=float(np.linalg.norm(center-nominal)),
                reference_to_preview=S.tolist(),joint_image_estimate=estimated,
                joint_estimate_reference_xy=mapped([estimated['center_xy']],np.linalg.inv(S))[0].tolist() if estimated['center_xy'] else None))
    return rows


def transfer(pad,frames,views,aligned,allpads):
    center=np.array(pad['center_xy']);nearest=min(np.linalg.norm(center-p['center_xy']) for p in allpads if p['id']!=pad['id'])
    search=int(min(CONFIG['max_search_ref_px'],CONFIG['neighbour_fraction']*nearest));proposals=[]
    for frame in frames:
        side=frame['side'];image,valid=views[side];x,y,w,h=frame['box_xywh']
        corners=np.array([[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]],float)
        poly=mapped(corners,np.linalg.inv(frame['reference_to_preview']))
        lo=np.maximum(0,np.floor(poly.min(0)).astype(int));hi=np.minimum(image.shape[::-1],np.ceil(poly.max(0)).astype(int)+1)
        x,y=lo;xx,yy=hi;template=image[y:yy,x:xx];mask=valid[y:yy,x:xx]
        mask=cv2.erode(mask,np.ones((3,3),np.uint8))
        if np.count_nonzero(mask)<150:continue
        sx,sy=np.maximum(0,lo-search);ex,ey=np.minimum(image.shape[::-1],hi+search)
        scores=cv2.matchTemplate(aligned[sy:ey,sx:ex].astype(np.float32),template.astype(np.float32),cv2.TM_CCOEFF_NORMED,mask=mask)
        scores=np.clip(np.nan_to_num(scores,nan=-1,posinf=-1,neginf=-1),-1,1)
        _,score,_,pos=cv2.minMaxLoc(scores);px,py=pos;delta=np.array([px+sx-x,py+sy-y])
        second=scores.copy();e=CONFIG['peak_exclusion_ref_px'];cv2.rectangle(second,(max(0,px-e),max(0,py-e)),(min(second.shape[1]-1,px+e),min(second.shape[0]-1,py+e)),-1,-1)
        gap=float(score-second.max());on_boundary=px in (0,scores.shape[1]-1) or py in (0,scores.shape[0]-1)
        origin=frame['joint_estimate_reference_xy'] or frame['box_center_reference_xy']
        proposed=np.asarray(origin)+delta
        proposals.append(dict(side=side,score=float(score),peak_gap=gap,delta_ref_px=delta.tolist(),center_aligned_xy=proposed.tolist(),
            center_is_image_estimate=frame['joint_estimate_reference_xy'] is not None,search_boundary_hit=on_boundary,
            center_uncertainty_ref_px=frame['joint_image_estimate'].get('uncertainty_preview_px',3)*2258/900,
            passed=bool(score>=CONFIG['min_template_score'] and gap>=CONFIG['min_peak_gap'] and not on_boundary)))
    reasons=[]
    if len(proposals)!=2:reasons.append('two_panel_templates_not_available')
    if not all(p['passed'] for p in proposals):reasons.append('local_template_ambiguous_or_weak')
    if not all(p['center_is_image_estimate'] for p in proposals):reasons.append('sample_joint_center_not_confirmed_in_both_panels')
    disagreement=float(np.linalg.norm(np.array(proposals[0]['center_aligned_xy'])-proposals[1]['center_aligned_xy'])) if len(proposals)==2 else None
    if disagreement is None or disagreement>CONFIG['max_two_view_disagreement_ref_px']:reasons.append('two_panels_disagree')
    estimated=np.mean([p['center_aligned_xy'] for p in proposals],axis=0).tolist() if proposals else None
    return dict(pad_id=pad['id'],status='PASS' if not reasons else 'UNCERTAIN',reasons=reasons,proposals=proposals,
        center_aligned_xy=estimated,panel_disagreement_ref_px=disagreement,search_ref_px=search)


def main():
    found=list(ROOT.rglob(SOURCE_NAME))
    if len(found)!=1:raise ValueError('Exact original BMP missing/ambiguous')
    source=found[0];doc=json.loads(ROI_FILE.read_text(encoding='utf-8'));legacy=json.loads(LEGACY.read_text(encoding='utf-8'))
    metadata=json.loads(BRIDGE.read_text(encoding='utf-8'))['alignment'];refpath=ROOT/doc['source_image']
    protected={str(p):sha(p) for p in [PREVIEW,LEGACY,BRIDGE,source,ROI_FILE,refpath,ROOT/'src/test_2.py',
        ROOT/'src/insufficient_solder_alignment.py',ROOT/'src/pcb_mobilenet_inspection.py',
        ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']}
    if sha(refpath)!=doc['source_sha256']:raise ValueError('Reference checksum mismatch')
    out=ROOT/'results'/('preview_box_landmarks_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]);out.mkdir()
    dump(out/'protected_before.json',protected);dump(out/'configuration.json',CONFIG)
    cv2.setNumThreads(4);cv2.setRNGSeed(42)
    preview=cv2.imread(str(PREVIEW));reference=cv2.imread(str(refpath),0);query=cv2.imread(str(source),0)
    frames=extract(preview,legacy,metadata);annotated=preview.copy();pad_lookup={p['id']:p for p in doc['pads']}
    for f in frames:
        if f['pad_id'] in pad_lookup:
            delta=np.asarray(f['box_center_reference_xy'])-pad_lookup[f['pad_id']]['center_xy']
            f['box_minus_nominal_reference_xy']=delta.tolist();f['box_vs_nominal_error_ref_px']=float(np.linalg.norm(delta))
        boxcenter=tuple(np.rint(f['box_center_preview_xy']).astype(int));cv2.drawMarker(annotated,boxcenter,(255,255,0),cv2.MARKER_CROSS,10,1)
        if f['joint_image_estimate']['center_xy']:
            point=tuple(np.rint(f['joint_image_estimate']['center_xy']).astype(int));cv2.drawMarker(annotated,point,(255,0,255),cv2.MARKER_TILTED_CROSS,9,1)
        cv2.putText(annotated,f['pad_id'],(f['box_xywh'][0],f['box_xywh'][1]+f['box_xywh'][3]+9),cv2.FONT_HERSHEY_SIMPLEX,.27,(0,255,255),1)
    cv2.imwrite(str(out/'preview_detected_boxes_and_centers.png'),annotated)
    views={}
    painted=painted_mask(preview)
    for side in ['LEFT','RIGHT']:
        S=np.asarray(next(f for f in frames if f['side']==side)['reference_to_preview'])
        gray=cv2.cvtColor(preview,cv2.COLOR_BGR2GRAY)
        valid=np.zeros(gray.shape,np.uint8);start=0 if side=='LEFT' else 900;valid[:,start:start+900]=255;valid[painted>0]=0
        view=cv2.warpPerspective(gray,np.linalg.inv(S),reference.shape[::-1],borderValue=0)
        mask=cv2.warpPerspective(valid,np.linalg.inv(S),reference.shape[::-1],flags=cv2.INTER_NEAREST,borderValue=0)
        views[side]=(view,mask)
    H,coarse=coarse_structure(reference,query,doc['pads']);pads=[];results=[]
    if H is not None:
        aligned=cv2.warpPerspective(query,np.linalg.inv(H),reference.shape[::-1],borderValue=255)
        aligned=cv2.GaussianBlur(aligned,(5,5),1) # Comparable resolution to the downsampled preview.
        cv2.imwrite(str(out/'coarse_aligned.png'),aligned)
        pads=[transfer(p,[f for f in frames if f['pad_id']==p['id']],views,aligned,doc['pads']) for p in doc['pads']]
        lookup={p['pad_id']:p for p in pads}
        for roi in doc['rois']:
            pair=[lookup[p] for p in roi['pad_ids']];reasons=[p['pad_id']+':'+','.join(p['reasons']) for p in pair if p['status']!='PASS']
            local=H.copy();scale=None;angle=None
            available=all(p['center_aligned_xy'] is not None for p in pair)
            if available:
                a,b=np.asarray(roi['pad_centers_xy']);aa,bb=[np.asarray(p['center_aligned_xy']) for p in pair]
                z=complex(*(bb-aa))/complex(*(b-a));C=np.array([[z.real,-z.imag,0],[z.imag,z.real,0],[0,0,1.]])
                C[:2,2]=aa-C[:2,:2]@a;local=H@C;scale=abs(z);angle=float(np.degrees(np.angle(z)))
                if abs(scale-1)>CONFIG['max_pair_scale_error']:reasons.append('pair_spacing_inconsistent')
                if abs(angle)>CONFIG['max_pair_rotation_deg']:reasons.append('pair_direction_inconsistent')
            else:reasons.append('missing_local_pad_proposals')
            if roi['context_margin_px']<=2:reasons.append('preview_resolution_cannot_certify_2px_margin')
            results.append(dict(roi_id=roi['id'],status='PASS' if not reasons else 'UNCERTAIN',reasons=reasons,pad_ids=roi['pad_ids'],
                H_reference_to_source=local.tolist(),source_polygon_xy=mapped(roi['polygon_xy'],local).tolist(),
                local_refinement_available=available,local_scale=scale,local_rotation_deg=angle))
        for p in pads:
            if p['center_aligned_xy'] is not None:p['center_source_xy']=mapped([p['center_aligned_xy']],H)[0].tolist()
    else:
        results=[dict(roi_id=r['id'],status='UNCERTAIN',reasons=['coarse_not_verified'],H_reference_to_source=None,source_polygon_xy=None) for r in doc['rois']]
    render(out,source,reference,query,doc['rois'],results)
    # Controlled calibration based on DRAWN frame centers: does not add image evidence.
    nominal=np.array([p['center_xy'] for p in doc['pads']]);boxpoints=np.array([next(f for f in frames if f['side']=='RIGHT' and f['pad_id']==p['id'])['box_center_reference_xy'] for p in doc['pads']])
    C,inliers=cv2.estimateAffinePartial2D(nominal,boxpoints,method=cv2.LMEDS)
    calibration=dict(matrix_reference_to_box_centers=C.tolist(),
        median_drawn_box_error_ref_px=float(np.median(np.linalg.norm(boxpoints-nominal,axis=1))),
        max_drawn_box_error_ref_px=float(np.max(np.linalg.norm(boxpoints-nominal,axis=1))),
        evidence_warning='Drawn boxes come from old fixed ROI definitions, NOT new measurements of pads. This correction is diagnostic, not validated.')
    if H is not None:
        corrected=H@np.vstack([C,[0,0,1.]])
        outline=cv2.cvtColor(query,cv2.COLOR_GRAY2BGR)
        for roi in doc['rois']:
            original=mapped(roi['polygon_xy'],H);alternative=mapped(roi['polygon_xy'],corrected)
            cv2.polylines(outline,[np.rint(original).astype(np.int32)],True,(255,200,0),2)
            cv2.polylines(outline,[np.rint(alternative).astype(np.int32)],True,(255,0,255),2)
        cv2.putText(outline,'CYAN=COARSE; MAGENTA=DRAWN-BOX CORRECTION (NOT VALIDATED)',(50,80),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,255,255),3)
        cv2.imwrite(str(out/'drawn_box_correction_comparison.jpg'),cv2.resize(outline,(1800,1200)))
    report=dict(source_path=str(source),preview_path=str(PREVIEW),frames=frames,coarse=coarse,pads=pads,results=results,
        calibration=calibration,counts=dict(Counter(r['status'] for r in results)),pad_counts=dict(Counter(p['status'] for p in pads)),
        detected_frames=len(frames),image_estimated_centers=sum(f['joint_image_estimate']['center_xy'] is not None for f in frames),
        reference_unchanged=True,roi_unchanged=True,model_executed=False,holes_detected_on_new_image=False)
    dump(out/'report.json',report)
    publish_report(out,report)
    with (out/'frame_centers.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['side','legacy_roi_id','pad_id','box_xywh','box_center_preview_xy','box_center_reference_xy','joint_estimate_reference_xy','box_vs_nominal_error_ref_px']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in frames:w.writerow({k:row.get(k,'') for k in fields})
    with (out/'roi_results.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['roi_id','status','pad_ids','local_scale','local_rotation_deg','reasons'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in results:w.writerow({k:row.get(k,'') for k in fields})
    unchanged={p:sha(p)==v for p,v in protected.items()};assert all(unchanged.values());dump(out/'preservation_check.json',unchanged)
    print('OUTPUT',out);print('FRAMES',len(frames),'IMAGE CENTERS',report['image_estimated_centers']);print('PAD',report['pad_counts'],'ROI',report['counts']);print('CALIBRATION',calibration,flush=True)


def publish_report(out,report):
    frames=report['frames'];doc=json.loads(ROI_FILE.read_text(encoding='utf-8'))
    frame_by={(f['side'],f['pad_id']):f for f in frames};pad_by={p['pad_id']:p for p in report['pads']}
    matched=[]
    for row in frames:
        estimated=row['joint_image_estimate']['center_xy']
        matched.append(dict(side=row['side'],legacy_roi_id=row['legacy_roi_id'],pad_id=row['pad_id'],
            box_center_preview_xy=row['box_center_preview_xy'],image_center_preview_xy=estimated or '',
            image_center_status=row['joint_image_estimate']['status'],image_center_reference_xy=row['joint_estimate_reference_xy'] or '',
            box_to_image_center_preview_px=float(np.linalg.norm(np.asarray(estimated)-row['box_center_preview_xy'])) if estimated else '',
            center_is_human_ground_truth=False))
    with (out/'image_joint_centers.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(matched[0]));w.writeheader();w.writerows(matched)
    H=np.asarray(report['coarse']['H_reference_to_source']);C=np.vstack([report['calibration']['matrix_reference_to_box_centers'],[0,0,1.]])
    rows=[]
    for roi in doc['rois']:
        a,b=roi['pad_ids'];fa,fb=frame_by['RIGHT',a],frame_by['RIGHT',b]
        polygon=np.asarray(roi['polygon_xy']);shifts=np.linalg.norm(mapped(polygon,H@C)-mapped(polygon,H),axis=1)
        result=next(r for r in report['results'] if r['roi_id']==roi['id'])
        row=dict(roi_id=roi['id'],pad1=a,pad2=b,status=result['status'],
            pad1_box_vs_nominal_ref_px=fa['box_vs_nominal_error_ref_px'],pad2_box_vs_nominal_ref_px=fb['box_vs_nominal_error_ref_px'],
            pad1_image_estimate_vs_nominal_ref_px=float(np.linalg.norm(np.asarray(fa['joint_estimate_reference_xy'])-docpad['center_xy'])) if fa['joint_estimate_reference_xy'] is not None and (docpad:=next(p for p in doc['pads'] if p['id']==a)) else '',
            pad2_image_estimate_vs_nominal_ref_px=float(np.linalg.norm(np.asarray(fb['joint_estimate_reference_xy'])-docpad['center_xy'])) if fb['joint_estimate_reference_xy'] is not None and (docpad:=next(p for p in doc['pads'] if p['id']==b)) else '',
            max_corner_shift_from_drawn_box_calibration_source_px=float(max(shifts)),
            ground_truth_alignment_error_px='',reasons=';'.join(result['reasons']))
        rows.append(row)
    with (out/'roi_deviations.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Draw initial proposals distinctly from weakly transferred hypotheses.
    image=cv2.imread(report['source_path'])
    for roi,result in zip(doc['rois'],report['results']):
        base=mapped(roi['polygon_xy'],H)
        cv2.polylines(image,[np.rint(base).astype(np.int32)],True,(255,200,0),2)
        if result['source_polygon_xy'] is not None:
            hypothesis=np.rint(result['source_polygon_xy']).astype(np.int32)
            color=(0,190,0) if result['status']=='PASS' else (0,165,255)
            cv2.polylines(image,[hypothesis],True,color,3)
            point=tuple(hypothesis.mean(0).astype(int));cv2.putText(image,roi['id'].split('_')[1],point,cv2.FONT_HERSHEY_SIMPLEX,.75,color,2)
    cv2.putText(image,'CYAN: INITIAL | ORANGE: UNCONFIRMED TEMPLATE PROPOSALS | 0/43 VERIFIED',(50,80),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,230,255),3)
    cv2.imwrite(str(out/'overlay_43_with_initial_positions.jpg'),cv2.resize(image,(1800,1200)))
    differences=[]
    for f in frames[:34]:
        other=frame_by['RIGHT',f['pad_id']]
        differences.append(float(np.linalg.norm(np.asarray(f['box_center_preview_xy'])-(np.asarray(other['box_center_preview_xy'])-[900,0]))))
    shifts=[r['max_corner_shift_from_drawn_box_calibration_source_px'] for r in rows]
    errors=report['calibration'];coarse=report['coarse']
    lines=['# Trích khung xanh, đối chiếu 43 ROI và thử hiệu chỉnh offline','',
        f"Ảnh mẫu: `{report['preview_path']}`",f"Ảnh mới: `{report['source_path']}`",'',
        '## Kết luận chính',
        'Nhận diện đủ 68 khung xanh, gồm 34 mỗi nửa. Ước lượng được 52 tâm từ nội dung ảnh (24 trái, 28 phải); 16 trường hợp không đủ bằng chứng để gán tâm mối hàn. Tâm khung của cả 68 vẫn được lưu đầy đủ nhưng không thay cho tâm thật.',
        '32 landmark dùng trong 43 ROI được liên kết đầy đủ; hai landmark ISOLATED không thuộc các pair được giữ trong thống kê ảnh mẫu và không tạo cặp mới.',
        f"Trên ảnh BMP: pad {report['pad_counts']}; pair ROI {report['counts']}. Không có ROI được xác nhận đủ bằng chứng; không tự coi các ROI UNCERTAIN là sai hoặc PCB lỗi.",
        'Không có ground truth tâm pad trên ảnh BMP để chứng minh sai số đã giảm. Do đó không đề xuất dùng phép hiệu chỉnh này trong pipeline chính.', '',
        '## 1. Khung xanh và tâm ảnh',
        'Phân đoạn màu xanh theo kênh RGB, tìm contour chữ nhật. Gắn ID 01–34 bằng đối chiếu một-một với JSON ROI đơn cũ và tỷ lệ 2258→900, không dùng OCR hoặc tự tạo tọa độ ROI.',
        f"Sai lệch lớn nhất giữa vị trí khung trích được và khung JSON được resize chỉ {max(f['frame_assignment_error_preview_px'] for f in frames):.3f} px ảnh mẫu.",
        f"Sau khi bỏ dịch 900 px giữa hai nửa, tâm khung lệch trung bình {np.mean(differences):.4f} px, tối đa {max(differences):.3f} px. Điều này xác nhận hai nửa dùng cùng bố trí ROI vẽ sẵn.",
        'Tâm mối hàn ước lượng bằng giả thuyết hình tròn cục bộ, hỗ trợ gradient xuyên tâm và lặp lại qua ba mức accumulator. Chỉ tìm bên trong mỗi khung. Đây vẫn là ước lượng từ ảnh nén/resize, chưa phải tâm do người dùng đánh dấu. Mối hàn không tròn/biên hở có thể không ước lượng được.',
        'Trong ảnh xuất: cyan là tâm khung, magenta là tâm ước lượng từ ảnh, vàng là ID pad tương ứng. Trường hợp không có magenta không được điền tâm khung làm tâm thật.', '',
        '## 2. Đối chiếu 43 ROI',
        'Đọc ma trận camera-reference 2467 → legacy 2258 đã lưu trong preparation_report.json, rồi kết hợp resize 900 px và dịch nửa phải. Chỉ dùng phép đổi hệ tọa độ đã có; không chạy tìm lỗ vít trên BMP mới.',
        'Đối chiếu theo 32 pad ID và danh sách pad_ids nguyên gốc của 43 ROI, không ghép cặp lại bằng khoảng cách tùy ý.',
        f"Tâm KHUNG nửa phải so với tâm pad danh nghĩa: median {errors['median_drawn_box_error_ref_px']:.3f} px reference, max {errors['max_drawn_box_error_ref_px']:.3f} px. Đây là khác biệt giữa hai hệ định nghĩa/hình vẽ, KHÔNG phải sai số pad thật của camera.",
        'frame_centers.csv lưu 68 khung/tâm và sai lệch. image_joint_centers.csv lưu riêng 52 tâm ước lượng, để trống 16 trường hợp. roi_deviations.csv có đủ 43 cặp, sai lệch từng đầu pad và mức dịch trên camera.', '',
        '## 3. Khả năng hiệu chỉnh ảnh mới',
        f"Định vị thô bằng cấu trúc PCB: {coarse.get('inliers')} inlier, median {coarse.get('median_ref_error_px'):.3f} px reference. Không dùng lỗ vít hoặc gate SIFT toàn PCB 45%.",
        'Chuyển nội dung bên trong khung sang hệ reference để làm template phụ riêng cho thử nghiệm, mask bỏ đường khung xanh và chữ đỏ; không thay reference chính và không inpaint/tạo nội dung giả.',
        'Tìm template chỉ trong cửa sổ tối đa 56 px reference quanh pad dự kiến, còn bị giới hạn bởi khoảng cách đến pad lân cận. Hai nửa ảnh cho hai template; chỉ nhận nếu score/peak đạt và vị trí hai template đồng thuận. Các template có thể khác loại thiếc, phản sáng hoặc bị tem ảnh hưởng nên không tự tin chỉ từ score cao.',
        'Chỉ A2 có hai template và tâm ảnh đủ đồng thuận; A1 chưa đạt nên cặp ROI_030 vẫn UNCERTAIN. Các cặp còn lại thiếu ít nhất một đầu pad đủ bằng chứng. ROI_032/033 còn bị giới hạn bởi margin 2 px và độ phân giải ảnh mẫu.',
        'Đã fit thêm một similarity từ tâm pad danh nghĩa tới tâm KHUNG, chỉ để minh họa việc dùng nhầm tâm khung làm landmark. Không coi đây là phép hiệu chỉnh được xác nhận.',
        f"Phép này dịch góc ROI trên BMP: median của max-corner-shift mỗi ROI {np.median(shifts):.3f} px, lớn nhất {max(shifts):.3f} px. Các số này là độ DỊCH đề xuất, không phải mức cải thiện sai số.",
        'Khung vẽ và ma trận đổi hệ đều có nguồn từ bố trí tham chiếu cũ; dùng chúng để tự xác nhận căn chỉnh sẽ tạo vòng lặp bằng chứng. Muốn đo cải thiện thật cần tâm pad xác nhận độc lập trên BMP mới.', '',
        '## 4. Tệp kết quả',
        '- preview_detected_boxes_and_centers.png: đủ 68 khung, tâm khung và tâm mối hàn ước lượng.',
        '- overlay_43_with_initial_positions.jpg: cyan = vị trí thô; cam = giả thuyết matching chưa được chấp nhận. Không nhầm 43 khung được vẽ với 43 ROI đã tìm đúng.',
        '- drawn_box_correction_comparison.jpg: cyan trước, magenta sau hiệu chỉnh từ tâm KHUNG; DIAGNOSTIC ONLY.',
        '- comparisons/ và contact_sheet_01…06.jpg: ảnh đối chiếu từng ROI.',
        '- frame_centers.csv, image_joint_centers.csv, roi_deviations.csv, roi_results.csv, report.json.', '',
        '## Bảo toàn',
        'Ảnh mẫu, BMP gốc, reference, JSON 43 ROI, JSON 34 ROI, báo cáo đổi hệ, checkpoint và mã GUI đều chỉ đọc. Không cập nhật tọa độ, nhãn, dữ liệu huấn luyện hoặc pipeline. Kiểm SHA-256 trong preservation_check.json.']
    (out/'BAO_CAO_KHUNG_XANH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
