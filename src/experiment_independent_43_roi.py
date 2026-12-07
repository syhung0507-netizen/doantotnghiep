"""Offline per-ROI feature localisation. No holes, shared homography or model.

Each local affine is fitted ONLY from that ROI's context correspondences.
PASS is an experimental evidence gate, never a solder-quality verdict.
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

ROOT=Path(__file__).resolve().parents[1]
ROI_FILE=ROOT/'datasets/pcb_pairs_v2/annotations/whole_board_20261030_111020_471332_0c4af20a/pair_rois.json'
SOURCE_NAME='PCB_20261117_175320_457939.bmp'
CONFIG=dict(reference_max_side=1800,query_max_side=3000,reference_features=10000,query_features=20000,
    lowe_ratio=.75,context_padding_ref_px=220,excluded_pair_margin_ref_px=10,
    ransac_threshold_source_px=5.,min_fit_matches=8,min_inliers=8,min_inlier_fraction=.60,
    max_median_ref_error_px=3.,min_holdout_support=3,max_holdout_ref_error_px=5.,
    max_hull_extrapolation_ref_px=20.,max_affine_anisotropy=1.20,
    min_source_scale=.35,max_source_scale=2.,min_context_gradient_correlation=.35,
    max_neighbour_disagreement_ref_px=8.,seed=42)
COLORS={'PASS':(0,190,0),'FAIL':(0,0,230),'UNCERTAIN':(0,180,255)}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def feature_image(image,max_side):
    scale=min(1.,max_side/max(image.shape))
    small=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(2,(8,8)).apply(small),scale


def mapped(points,H):
    return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(1,-1,2),H)[0]


def local_fit(roi,ref_pts,query_pts,reference,query):
    c=CONFIG;p=np.asarray(roi['polygon_xy']);lo=p.min(0)-c['context_padding_ref_px'];hi=p.max(0)+c['context_padding_ref_px']
    selected=np.all((ref_pts>=lo)&(ref_pts<=hi),axis=1)
    # The inspected pair, its gap and its two solder surfaces cannot be fit anchors.
    for i,point in enumerate(ref_pts):
        if selected[i] and cv2.pointPolygonTest(p.astype(np.float32),tuple(point),True)>=-c['excluded_pair_margin_ref_px']:
            selected[i]=False
    indices=np.flatnonzero(selected)
    out=dict(roi_id=roi['id'],status='FAIL',reasons=[],context_matches=len(indices),
             reference_context_box=[lo.tolist(),hi.tolist()],source_polygon_xy=None,
             H_reference_to_source=None,fit_ref_points=[],fit_source_points=[],holdout_ref_points=[],holdout_source_points=[])
    if len(indices)<12:
        out['reasons']=['insufficient_context_correspondences_for_fit_and_holdout'];return out
    # Spatially ordered deterministic holdout. Never used to select the RANSAC fit.
    indices=indices[np.lexsort((ref_pts[indices,0],ref_pts[indices,1]))]
    hold=indices[::4];train=np.delete(indices,np.arange(0,len(indices),4))
    out.update(fit_matches=len(train),holdout_matches=len(hold),fit_ref_points=ref_pts[train].tolist(),
               fit_source_points=query_pts[train].tolist(),holdout_ref_points=ref_pts[hold].tolist(),holdout_source_points=query_pts[hold].tolist())
    cv2.setRNGSeed(c['seed'])
    A,mask=cv2.estimateAffine2D(ref_pts[train],query_pts[train],method=cv2.RANSAC,
        ransacReprojThreshold=c['ransac_threshold_source_px'],maxIters=5000,confidence=.999,refineIters=20)
    if A is None or not np.isfinite(A).all():
        out['reasons']=['no_finite_local_affine'];return out
    H=np.vstack([A,[0,0,1.]])
    singular=np.linalg.svd(A[:,:2],compute_uv=False)
    if np.linalg.det(A[:,:2])<=0 or singular[-1]<1e-6:
        out['reasons']=['degenerate_or_reflected_affine'];return out
    inv=np.linalg.inv(H);inliers=mask.ravel().astype(bool)
    train_error=np.linalg.norm(mapped(query_pts[train],inv)-ref_pts[train],axis=1)
    hold_error=np.linalg.norm(mapped(query_pts[hold],inv)-ref_pts[hold],axis=1)
    holdgood=hold_error<=c['max_holdout_ref_error_px']
    nin=int(inliers.sum());fraction=nin/len(train)
    median=float(np.median(train_error[inliers])) if nin else None
    reasons=[]
    if nin<c['min_inliers']:reasons.append('too_few_local_inliers')
    if fraction<c['min_inlier_fraction']:reasons.append('ambiguous_context_matches')
    if median is None or median>c['max_median_ref_error_px']:reasons.append('large_local_reprojection_error')
    if int(holdgood.sum())<c['min_holdout_support']:reasons.append('independent_holdout_not_supported')
    if singular[0]/singular[-1]>c['max_affine_anisotropy']:reasons.append('excessive_local_shape_distortion')
    if singular[-1]<c['min_source_scale'] or singular[0]>c['max_source_scale']:reasons.append('implausible_source_scale')
    hull=cv2.convexHull(ref_pts[train][inliers].astype(np.float32)) if nin>=3 else None
    extrapolation=max(0.,max(-cv2.pointPolygonTest(hull,tuple(x),True) for x in roi['pad_centers_xy'])) if hull is not None else 1e6
    if extrapolation>c['max_hull_extrapolation_ref_px']:reasons.append('pad_centers_outside_supported_context')
    polygon=mapped(p,H)
    h,w=query.shape
    inside=bool(np.all(polygon>=[0,0]) and np.all(polygon<=[w-1,h-1]))
    if not inside:reasons.append('candidate_outside_source')
    # Appearance corroboration in surrounding PCB only, no solder/gap pixels.
    x0,y0=np.maximum([0,0],np.floor(lo).astype(int));x1,y1=np.minimum(reference.shape[::-1],np.ceil(hi).astype(int))
    T=np.array([[1.,0,-x0],[0,1.,-y0],[0,0,1.]])
    patch=cv2.warpPerspective(query,T@inv,(int(x1-x0),int(y1-y0)),borderValue=255)
    template=reference[y0:y1,x0:x1]
    cm=np.full(template.shape,255,np.uint8)
    cv2.fillPoly(cm,[np.rint(p-[x0,y0]).astype(np.int32)],0)
    cm=cv2.erode(cm,np.ones((21,21),np.uint8))
    def grad(a):
        a=cv2.GaussianBlur(a,(3,3),0).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1))
    aa,bb=grad(template)[cm>0],grad(patch)[cm>0]
    corr=float(np.corrcoef(aa,bb)[0,1]) if min(aa.std(),bb.std())>1e-6 else 0.
    if not np.isfinite(corr):corr=0.
    if corr<c['min_context_gradient_correlation']:reasons.append('weak_independent_context_appearance')
    out.update(status='PASS' if not reasons else 'UNCERTAIN',reasons=reasons,
        H_reference_to_source=H.tolist(),source_polygon_xy=polygon.tolist(),inliers=nin,inlier_fraction=fraction,
        fit_inlier_mask=inliers.tolist(),median_ref_reprojection_px=median,holdout_supported=int(holdgood.sum()),
        holdout_errors_ref_px=hold_error.tolist(),holdout_supported_mask=holdgood.tolist(),
        hull_extrapolation_ref_px=extrapolation,affine_singular_values=singular.tolist(),
        context_gradient_correlation=corr)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    found=[args.source.resolve()] if args.source else list(ROOT.rglob(SOURCE_NAME))
    if len(found)!=1 or found[0].name!=SOURCE_NAME:raise ValueError('Need exactly one exact original BMP: '+str(found))
    source=found[0];doc=json.loads(ROI_FILE.read_text(encoding='utf-8'));reference_path=ROOT/doc['source_image']
    protected_paths=[source,reference_path,ROI_FILE]+[ROOT/'src'/x for x in ['test_2.py','pcb_mobilenet_inspection.py',
        'pcb_bridge_hole_alignment.py','pcb_bridge_roi_geometry_experiment.py','pcb_scratch_v2_camera_inspection.py']]
    protected_paths+=[ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']
    before={str(p):sha(p) for p in protected_paths}
    if before[str(reference_path)]!=doc['source_sha256']:raise ValueError('Reference checksum mismatch')
    out=ROOT/'results'/('independent_43_roi_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8])
    out.mkdir(exist_ok=False);dump(out/'protected_before.json',before);dump(out/'configuration.json',CONFIG)
    reference=cv2.imread(str(reference_path),0);query=cv2.imread(str(source),0)
    if reference is None or query is None:raise ValueError('Unreadable exact source/reference')
    rois=doc['rois'];assert len(rois)==43 and len({r['id'] for r in rois})==43
    cv2.setNumThreads(4);cv2.setRNGSeed(CONFIG['seed'])
    rf,rs=feature_image(reference,CONFIG['reference_max_side']);qf,qs=feature_image(query,CONFIG['query_max_side'])
    # Exclude all four reference corner patches, not detected hole centers.
    # No mounting_holes import/call, no hole-derived H or prior camera transform.
    mask=np.full(reference.shape,255,np.uint8);corner=420
    for y in (0,reference.shape[0]-corner):
        for x in (0,reference.shape[1]-corner):mask[y:y+corner,x:x+corner]=0
    mask=cv2.resize(mask,rf.shape[::-1],interpolation=cv2.INTER_NEAREST)
    rk,rd=cv2.SIFT_create(nfeatures=CONFIG['reference_features']).detectAndCompute(rf,mask)
    qk,qd=cv2.SIFT_create(nfeatures=CONFIG['query_features']).detectAndCompute(qf,None)
    if rd is None or qd is None:raise ValueError('No descriptors; cannot localize ROIs')
    matcher=cv2.BFMatcher();pairs=matcher.knnMatch(rd,qd,k=2)
    good=[m for m,n in pairs if m.distance<CONFIG['lowe_ratio']*n.distance]
    qids=sorted({m.trainIdx for m in good});reverse=matcher.match(qd[qids],rd)
    back={qi:m.trainIdx for qi,m in zip(qids,reverse)}
    good=[m for m in good if back[m.trainIdx]==m.queryIdx]
    # Deduplicate multi-orientation SIFT at the same physical point.
    chosen=[];usedr=set();usedq=set()
    for m in sorted(good,key=lambda m:m.distance):
        rp=np.array(rk[m.queryIdx].pt)/rs;qp=np.array(qk[m.trainIdx].pt)/qs
        a=tuple(np.rint(rp/3).astype(int));b=tuple(np.rint(qp/3).astype(int))
        if a not in usedr and b not in usedq:chosen.append(m);usedr.add(a);usedq.add(b)
    rp=np.array([rk[m.queryIdx].pt for m in chosen],float).reshape(-1,2)/rs
    qp=np.array([qk[m.trainIdx].pt for m in chosen],float).reshape(-1,2)/qs
    results=[local_fit(r,rp,qp,reference,query) for r in rois]
    # Cross-check neighbours without re-fitting or borrowing their transforms.
    initial=[r['status']=='PASS' for r in results]
    centers=np.array([r['center_xy'] for r in rois])
    for i,result in enumerate(results):
        if not initial[i]:continue
        H=np.asarray(result['H_reference_to_source']);inverted=np.linalg.inv(H)
        distances=np.linalg.norm(centers-centers[i],axis=1)
        neighbours=[j for j in np.argsort(distances) if j!=i and initial[j]][:4]
        discrepancies=[]
        for j in neighbours:
            other=np.asarray(results[j]['H_reference_to_source'])
            discrepancies.append(float(np.linalg.norm(mapped(mapped([centers[i]],other),inverted)[0]-centers[i])))
        result['neighbour_disagreement_ref_px']=discrepancies
        if len(discrepancies)<2:
            result['status']='UNCERTAIN';result['reasons'].append('insufficient_independent_neighbour_models')
        elif float(np.median(discrepancies))>CONFIG['max_neighbour_disagreement_ref_px']:
            result['status']='UNCERTAIN';result['reasons'].append('local_models_disagree')
    counts=Counter(r['status'] for r in results)
    render(out,source,reference,query,rois,results)
    report=dict(source_path=str(source),source_sha256=sha(source),source_pixel_sha256=hashlib.sha256(query.tobytes()).hexdigest(),
        reference_path=str(reference_path),roi_file=str(ROI_FILE),source_size=list(query.shape[::-1]),
        reference_keypoints=len(rk),query_keypoints=len(qk),unique_mutual_matches=len(chosen),counts=dict(counts),
        holes_used=False,global_transform_used=False,global_sift_gate_used=False,model_executed=False,
        status_note='PASS=local evidence, not human ground truth or permission for production inspection; FAIL=no reliable localization, not solder defect',
        results=results)
    dump(out/'report.json',report)
    fields=['roi_id','status','context_matches','fit_matches','inliers','inlier_fraction','median_ref_reprojection_px',
            'holdout_supported','hull_extrapolation_ref_px','context_gradient_correlation','reasons']
    with (out/'roi_results.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:writer.writerow({k:';'.join(r[k]) if k=='reasons' else r.get(k,'') for k in fields})
    dump(out/'preservation_check.json',{p:sha(p)==digest for p,digest in before.items()})
    lines=['# Phương án B: tìm độc lập 43 ROI', '',f'Ảnh gốc: `{source}`',
        f"PASS {counts['PASS']}, UNCERTAIN {counts['UNCERTAIN']}, FAIL {counts['FAIL']}.",
        'Không dùng tâm lỗ, H từ camera hay ngưỡng SIFT toàn PCB 45%. Mỗi ROI có affine riêng từ các matching trong ngữ cảnh; không dùng vùng cặp thiếc/gap làm anchor.',
        'PASS chỉ là bằng chứng hình học/thị giác của thử nghiệm, chưa có annotation pad để xác nhận đúng tuyệt đối. FAIL không phải lỗi cầu hàn. Không chạy MobileNet.', '',
        '|ROI|Trạng thái|Inlier|Holdout hỗ trợ|Sai số median (px reference)|Correlation ngữ cảnh|Lý do|',
        '|---|---|---:|---:|---:|---:|---|']
    for r in results:lines.append(f"|{r['roi_id']}|{r['status']}|{r.get('inliers','')}|{r.get('holdout_supported','')}|{r.get('median_ref_reprojection_px','')}|{r.get('context_gradient_correlation','')}|{'; '.join(r['reasons'])}|")
    lines+=['','## Cơ sở và giới hạn',
        'Lowe 0.75 và reciprocal nearest match giảm matching lặp. Fit affine RANSAC 5 px ảnh nguồn; tối thiểu 8 inlier và 60% giúp chống nhóm ngẫu nhiên. Một phần tư điểm giữ lại để xác minh độc lập, tối thiểu 3 điểm trong 5 px reference.',
        'Kiểm tra median 3 px reference, ngoại suy tâm pad tối đa 20 px, anisotropy tối đa 1.20, tương quan gradient ngữ cảnh tối thiểu 0.35 (mốc hiện có). Kiểm tra mô hình lân cận chỉ để hạ về UNCERTAIN, không kéo ROI hay ép khớp.',
        'Các mốc mới là guard kỹ thuật của thử nghiệm, chưa phải ngưỡng đã hiệu chuẩn với pad thật. Không quét tham số để đạt 43/43. Trên PCB phẳng gần vuông góc, affine cục bộ là xấp xỉ; phối cảnh hoặc linh kiện nhô cao có thể khiến phép này không đúng.',
        'Các ROI sát nhau có thể dùng chung điểm ngữ cảnh; vì thế 43 lần fit không phải 43 bằng chứng thống kê độc lập. Holdout có thể vẫn chứa match sai có cấu trúc. Cần người dùng xem ảnh đối chiếu.',
        'Xem overlay_source.jpg, contact_sheet_*.jpg và comparisons/ cho mọi ROI; vị trí UNCERTAIN chỉ là đề xuất, không được đưa vào kiểm tra. ROI không có transform đáng tin cậy không được vẽ giả trên ảnh nguồn.',
        'Không sửa reference, JSON ROI, thuật toán camera, checkpoint hay ảnh gốc. Checksum trong preservation_check.json.']
    (out/'BAO_CAO_PHUONG_AN_B.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('OUTPUT',out);print('COUNTS',dict(counts),flush=True)


def render(out,source,reference,query,rois,results):
    overlay=cv2.cvtColor(query,cv2.COLOR_GRAY2BGR);comparisons=out/'comparisons';comparisons.mkdir()
    panels=[]
    for roi,result in zip(rois,results):
        color=COLORS[result['status']]
        if result['source_polygon_xy'] is not None:
            polygon=np.rint(result['source_polygon_xy']).astype(np.int32)
            cv2.polylines(overlay,[polygon],True,color,4)
            center=tuple(polygon.mean(0).astype(int));cv2.putText(overlay,roi['id']+' '+result['status'],center,cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        p=np.asarray(roi['polygon_xy']);lo=np.maximum(0,np.floor(p.min(0)).astype(int)-45)
        hi=np.minimum(reference.shape[::-1],np.ceil(p.max(0)).astype(int)+46)
        x,y=lo;xx,yy=hi;T=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])
        refpatch=cv2.cvtColor(reference[y:yy,x:xx],cv2.COLOR_GRAY2BGR)
        if result['H_reference_to_source'] is not None:
            querypatch=cv2.warpPerspective(query,T@np.linalg.inv(result['H_reference_to_source']),(int(xx-x),int(yy-y)),borderValue=255)
            querypatch=cv2.cvtColor(querypatch,cv2.COLOR_GRAY2BGR)
        else:querypatch=np.full_like(refpatch,35)
        for image in (refpatch,querypatch):
            cv2.polylines(image,[np.rint(p-lo).astype(np.int32)],True,color,1)
            for point in roi['pad_centers_xy']:
                cv2.drawMarker(image,tuple(np.rint(np.asarray(point)-lo).astype(int)),(255,200,0),cv2.MARKER_CROSS,10,1)
        cells=[]
        for label,image in [('REFERENCE',refpatch),('SOURCE -> local reference',querypatch)]:
            scale=min(460/image.shape[1],280/image.shape[0])
            small=cv2.resize(image,None,fx=scale,fy=scale);cell=np.full((320,480,3),25,np.uint8)
            oy=35+(280-small.shape[0])//2;ox=(480-small.shape[1])//2
            cell[oy:oy+small.shape[0],ox:ox+small.shape[1]]=small
            cv2.putText(cell,label,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(230,230,230),1);cells.append(cell)
        panel=cv2.vconcat([np.full((38,960,3),25,np.uint8),cv2.hconcat(cells)])
        text=roi['id']+' '+result['status']+' | '+(';'.join(result['reasons']) or 'local evidence; HUMAN REVIEW NEEDED')
        cv2.putText(panel,text[:115],(10,25),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
        cv2.imwrite(str(comparisons/(roi['id']+'.jpg')),panel);panels.append(panel)
    for i in range(0,len(panels),8):
        chunk=panels[i:i+8]
        while len(chunk)%2:chunk.append(np.zeros_like(chunk[0]))
        sheet=cv2.vconcat([cv2.hconcat(chunk[j:j+2]) for j in range(0,len(chunk),2)])
        cv2.imwrite(str(out/f'contact_sheet_{i//8+1:02}.jpg'),sheet)
    cv2.putText(overlay,'LOCALISATION ONLY: GREEN PASS / ORANGE UNCERTAIN / RED FAIL',(50,70),cv2.FONT_HERSHEY_SIMPLEX,1.3,(255,255,0),3)
    cv2.imwrite(str(out/'overlay_source_full.png'),overlay)
    cv2.imwrite(str(out/'overlay_source.jpg'),cv2.resize(overlay,(1800,1200)))


if __name__=='__main__':main()
