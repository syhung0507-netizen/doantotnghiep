"""Read-only inputs and manual homography diagnostics, separate from camera code."""
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SESSIONS=ROOT/'results/pcb_manual_correspondence'
ROI_FILE=ROOT/'datasets/pcb_pairs_v2/annotations/whole_board_20261030_111020_471332_0c4af20a/pair_rois.json'
TARGET='PCB_20261117_175320_457939.bmp'
CONFIG=dict(ransac_threshold_target_px=5.,seed=42,min_points=4,max_points=6,
    min_redundant_inliers=5,min_reference_span_fraction=.5,min_reference_hull_fraction=.20,
    max_inlier_median_target_px=5.,max_inlier_p95_target_px=8.,max_loo_p95_target_px=20.)


def stamp():return datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,data):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def project(points,H):
    return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(1,-1,2),np.asarray(H,np.float64))[0]
def fingerprint(points):return hashlib.sha256(json.dumps(points,sort_keys=True,allow_nan=False).encode()).hexdigest()


def new_session():
    found=list(ROOT.rglob(TARGET))
    if len(found)!=1:raise ValueError('Không tìm thấy duy nhất đúng ảnh BMP: '+str(found))
    roi=json.loads(ROI_FILE.read_text(encoding='utf-8'));reference=ROOT/roi['source_image']
    if sha(reference)!=roi['source_sha256']:raise ValueError('Reference checksum mismatch')
    if len(roi['rois'])!=43 or len({r['id'] for r in roi['rois']})!=43:raise ValueError('Expected 43 unique fixed ROIs')
    paths=[reference,found[0],ROI_FILE,ROOT/'src/test_2.py',ROOT/'src/pcb_mobilenet_inspection.py',
        ROOT/'src/pcb_bridge_hole_alignment.py',ROOT/'src/pcb_scratch_v2_camera_inspection.py',
        ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']
    protected={str(p):sha(p) for p in paths}
    folder=SESSIONS/('session_'+stamp());folder.mkdir(parents=True,exist_ok=False)
    sizes={k:list(cv2.imread(str(p),0).shape[::-1]) for k,p in [('reference',reference),('target',found[0])]}
    manifest=dict(reference_path=str(reference),target_path=str(found[0]),roi_path=str(ROI_FILE),
        sizes=sizes,protected_files=protected,configuration=CONFIG,created_at=datetime.now().isoformat(),
        scope='Manual offline review only; no camera, classifier, training or ROI replacement')
    dump(folder/'manifest.json',manifest)
    return folder


class PointStore:
    def __init__(self,folder):
        self.folder=Path(folder).resolve();self.manifest_path=self.folder/'manifest.json'
        self.manifest=json.loads(self.manifest_path.read_text(encoding='utf-8'))
        self.verify()
        self.document=json.loads(Path(self.manifest['roi_path']).read_text(encoding='utf-8'))
        self.path=self.folder/'points.json'
        if self.path.exists():
            saved=json.loads(self.path.read_text(encoding='utf-8'))
            if saved['manifest_sha256']!=sha(self.manifest_path):raise ValueError('Points refer to a different manifest')
            self.points=saved['points']
        else:self.points=[]
        self.validate()

    def verify(self):
        for p,digest in self.manifest['protected_files'].items():
            if sha(p)!=digest:raise ValueError('Protected input changed: '+p)

    def validate(self):
        if len(self.points)>6:raise ValueError('At most six pairs')
        for pair in self.points:
            for side in ['reference','target']:
                value=pair.get(side)
                if value is None:continue
                a=np.asarray(value,float);w,h=self.manifest['sizes'][side]
                if a.shape!=(2,) or not np.isfinite(a).all() or not (0<=a[0]<=w-1 and 0<=a[1]<=h-1):
                    raise ValueError('Invalid original-image coordinate')

    def save(self):
        self.validate()
        if self.path.exists():
            backups=self.folder/'point_backups';backups.mkdir(exist_ok=True)
            (backups/(stamp()+'.json')).write_bytes(self.path.read_bytes())
        tmp=self.folder/('points_'+uuid4().hex+'.tmp')
        dump(tmp,dict(manifest_sha256=sha(self.manifest_path),points=self.points,
            coordinate_system='original image pixels; not viewport coordinates',updated_at=datetime.now().isoformat()))
        os.replace(tmp,self.path)


def solve(points,reference_size,target_size,rois):
    if not 4<=len(points)<=6 or any(p.get('reference') is None or p.get('target') is None for p in points):
        raise ValueError('Cần 4–6 cặp điểm đầy đủ.')
    a=np.asarray([p['reference'] for p in points],float);b=np.asarray([p['target'] for p in points],float)
    for x in [a,b]:
        distance=np.linalg.norm(x[:,None]-x[None,:],axis=2)+np.eye(len(x))*1e9
        if distance.min()<8:raise ValueError('Có điểm quá gần/trùng nhau (<8 px ảnh gốc).')
        if cv2.contourArea(cv2.convexHull(x.astype(np.float32)))<100:raise ValueError('Các điểm gần thẳng hàng hoặc không đủ diện tích.')
    cv2.setRNGSeed(CONFIG['seed'])
    H,mask=cv2.findHomography(a,b,cv2.RANSAC,CONFIG['ransac_threshold_target_px'],maxIters=10000,confidence=.999)
    if H is None or mask is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        raise ValueError('OpenCV không tìm được homography khả nghịch.')
    H=H/H[2,2] if abs(H[2,2])>1e-12 else H
    inverse=np.linalg.inv(H);inside=mask.ravel().astype(bool);nin=int(inside.sum())
    if nin<4:raise ValueError('RANSAC có dưới bốn inlier.')
    forward=np.linalg.norm(project(a,H)-b,axis=1);backward=np.linalg.norm(project(b,inverse)-a,axis=1)
    rw,rh=reference_size;tw,th=target_size
    span=np.ptp(a[inside],axis=0)/[rw-1,rh-1]
    hull=float(cv2.contourArea(cv2.convexHull(a[inside].astype(np.float32)))/((rw-1)*(rh-1)))
    warnings=[]
    if nin<CONFIG['min_redundant_inliers']:warnings.append('Chỉ 4 inlier: không có điểm dư để kiểm chứng; sai số fit gần 0 không chứng minh đúng.')
    if min(span)<CONFIG['min_reference_span_fraction'] or hull<CONFIG['min_reference_hull_fraction']:
        warnings.append('Điểm chưa phân bố đủ rộng trên PCB; ROI xa điểm có thể bị ngoại suy sai.')
    if float(np.median(forward[inside]))>CONFIG['max_inlier_median_target_px'] or float(np.percentile(forward[inside],95))>CONFIG['max_inlier_p95_target_px']:
        warnings.append('Sai số reprojection inlier vượt guard hình học.')
    loo=[None]*len(points)
    if nin>=5:
        for i in np.flatnonzero(inside):
            others=np.flatnonzero(inside & (np.arange(len(points))!=i))
            otherH,_=cv2.findHomography(a[others],b[others],0)
            if otherH is not None and np.isfinite(otherH).all():
                error=float(np.linalg.norm(project([a[i]],otherH)[0]-b[i]))
                if np.isfinite(error):loo[i]=error
        known=[loo[i] for i in np.flatnonzero(inside) if loo[i] is not None]
        if len(known)!=nin or np.percentile(known,95)>CONFIG['max_loo_p95_target_px']:
            warnings.append('Kiểm tra bỏ từng điểm (leave-one-out) không ổn định.')
    corners=np.array([[0,0],[rw-1,0],[rw-1,rh-1],[0,rh-1]],float)
    homogeneous=np.column_stack([corners,np.ones(4)])@H.T
    projected=project(corners,H)
    fold=bool(np.min(homogeneous[:,2])*np.max(homogeneous[:,2])<=0 or
        not cv2.isContourConvex(projected.astype(np.float32)) or cv2.contourArea(projected.astype(np.float32),oriented=True)<=0)
    if fold:warnings.append('Phép chiếu gấp/đảo hướng hoặc có đường chân trời qua PCB; không được sử dụng.')
    rows=[]
    support=cv2.convexHull(a[inside].astype(np.float32))
    for roi in rois:
        original=np.asarray(roi['polygon_xy'],float);q=project(original,H)
        bounded=bool(np.all(np.isfinite(q)) and np.all(q>=[0,0]) and np.all(q<=[tw-1,th-1]))
        source_to_crop=np.vstack([np.asarray(roi['source_to_crop_affine']),[0,0,1.]])@inverse
        rows.append(dict(roi_id=roi['id'],pad_ids=roi['pad_ids'],polygon_reference_xy=original.tolist(),
            polygon_target_xy=q.tolist(),pad_centers_target_xy=project(roi['pad_centers_xy'],H).tolist(),
            crop_size_unchanged=roi['crop_size'],target_to_original_crop_homography=source_to_crop.tolist(),
            all_corners_inside_target=bounded,
            inlier_hull_extrapolation_reference_px=float(max(0.,max(-cv2.pointPolygonTest(support,tuple(p),True) for p in original))),
            status='UNCONFIRMED' if bounded and not fold else 'REJECTED_GEOMETRY',
            automatic_roi_confirmation=False))
    if any(not r['all_corners_inside_target'] for r in rows):warnings.append('Có ROI ra ngoài ảnh mới; không xác nhận đủ 43 vùng.')
    if nin<len(points):warnings.append('RANSAC đã loại điểm: '+', '.join(str(i+1) for i in range(len(points)) if not inside[i]))
    hard_warnings=[w for w in warnings if not w.startswith('RANSAC đã loại')]
    return dict(H_reference_to_target=H.tolist(),H_target_to_reference=inverse.tolist(),
        point_set_sha256=fingerprint(points),config=CONFIG,point_count=len(points),inlier_count=nin,
        points=[dict(id=i+1,reference_xy=points[i]['reference'],target_xy=points[i]['target'],
            reference_selection=points[i].get('reference_selection',dict(mode='legacy_manual')),
            target_selection=points[i].get('target_selection',dict(mode='legacy_manual')),
            ransac_inlier=bool(inside[i]),forward_error_target_px=float(forward[i]),
            inverse_error_reference_px=float(backward[i]),leave_one_out_error_target_px=loo[i]) for i in range(len(points))],
        median_inlier_error_target_px=float(np.median(forward[inside])),p95_inlier_error_target_px=float(np.percentile(forward[inside],95)),
        reference_span_fraction=span.tolist(),reference_hull_area_fraction=hull,warnings=warnings,
        geometric_guards_passed=not hard_warnings,operator_review_required=True,
        production_inspection_allowed=False,rois=rows)


def export_result(store,result,verification_assets=None):
    store.verify();store.validate()
    if result['point_set_sha256']!=fingerprint(store.points):raise ValueError('Điểm đã thay đổi; hãy tính homography lại trước khi xuất.')
    folder=store.folder/'exports'/('export_'+stamp());folder.mkdir(parents=True,exist_ok=False)
    target=cv2.imread(store.manifest['target_path']);reference=cv2.imread(store.manifest['reference_path'])
    if target is None or reference is None:raise ValueError('Unreadable original input')
    marked=target.copy();refmarked=reference.copy()
    for roi in result['rois']:
        color=(0,190,0) if roi['status']=='INDEPENDENT_GEOMETRY_CONFIRMED' else (0,170,255) if roi['all_corners_inside_target'] else (0,0,255)
        poly=np.rint(roi['polygon_target_xy']).astype(np.int32)
        cv2.polylines(marked,[poly],True,color,3)
        cv2.putText(marked,roi['roi_id'].split('_')[1],tuple(poly.mean(0).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        original=np.rint(roi['polygon_reference_xy']).astype(np.int32)
        cv2.polylines(refmarked,[original],True,(255,200,0),2)
    for point in result['points']:
        color=(0,220,0) if point['ransac_inlier'] else (0,0,255)
        for image,name in [(marked,'target_xy'),(refmarked,'reference_xy')]:
            xy=tuple(np.rint(point[name]).astype(int));cv2.drawMarker(image,xy,color,cv2.MARKER_CROSS,25,3)
            cv2.putText(image,str(point['id']),xy,cv2.FONT_HERSHEY_SIMPLEX,1,color,3)
    independent=result.get('independent_verification',{})
    title='43 ROI INDEPENDENT GEOMETRY CONFIRMED - NOT A SOLDER VERDICT' if independent.get('all_43_independently_confirmed') else 'MANUAL HOMOGRAPHY | 43 ROI UNCONFIRMED - REVIEW REQUIRED'
    cv2.putText(marked,title,(40,70),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,210,255),3)
    cv2.imwrite(str(folder/'overlay_43_roi_target.png'),marked)
    cv2.imwrite(str(folder/'overlay_preview.jpg'),cv2.resize(marked,(1800,1200)))
    warped=cv2.warpPerspective(target,np.asarray(result['H_target_to_reference']),reference.shape[1::-1],borderValue=(255,255,255))
    cv2.imwrite(str(folder/'target_warped_to_reference.png'),warped)
    cv2.imwrite(str(folder/'reference_and_warped.jpg'),cv2.hconcat([cv2.resize(refmarked,(1000,1000)),cv2.resize(warped,(1000,1000))]))
    # Side-by-side original views with numbered pairing lines, including outliers.
    refsize=np.array(reference.shape[1::-1]);tarsize=np.array(target.shape[1::-1])
    canvas=np.full((800,2000,3),25,np.uint8)
    sr=min(980/refsize[0],740/refsize[1]);st=min(980/tarsize[0],740/tarsize[1])
    left=cv2.resize(refmarked,None,fx=sr,fy=sr);right=cv2.resize(marked,None,fx=st,fy=st)
    canvas[40:40+left.shape[0],:left.shape[1]]=left;canvas[40:40+right.shape[0],1000:1000+right.shape[1]]=right
    for point in result['points']:
        a=tuple(np.rint(np.asarray(point['reference_xy'])*sr+[0,40]).astype(int))
        b=tuple(np.rint(np.asarray(point['target_xy'])*st+[1000,40]).astype(int))
        cv2.line(canvas,a,b,(0,220,0) if point['ransac_inlier'] else (0,0,255),1)
    cv2.imwrite(str(folder/'point_correspondences.jpg'),canvas)
    dump(folder/'homography_report.json',result)
    dump(folder/'point_selection_evidence.json',dict(points=result['points'],
        note='Hole centers are used only after local fit and operator confirmation; old manual points remain manual.'))
    dump(folder/'rois_transformed.json',dict(original_roi_file=store.manifest['roi_path'],
        original_roi_sha256=sha(store.manifest['roi_path']),target_path=store.manifest['target_path'],
        H_reference_to_target=result['H_reference_to_target'],coordinates_for_review_only=True,rois=result['rois']))
    with (folder/'point_errors.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result['points'][0]));writer.writeheader();writer.writerows(result['points'])
    lines=['# Căn chỉnh thủ công — cần kiểm tra trực quan', '',f"Ảnh mới: `{store.manifest['target_path']}`",
        f"Số điểm: {result['point_count']}; inlier: {result['inlier_count']}; RANSAC loại: "+(', '.join(str(p['id']) for p in result['points'] if not p['ransac_inlier']) or 'không có'),
        f"Median inlier: {result['median_inlier_error_target_px']:.3f} px ảnh mới; P95: {result['p95_inlier_error_target_px']:.3f} px.",
        'Sai số này đo tại điểm người dùng chọn, KHÔNG phải sai số pad hoặc 43 ROI. Bốn điểm có thể fit gần 0 ngay cả khi chọn sai tương ứng.',
        f"Guard tại điểm fit: {result['geometric_guards_passed']}; xác nhận cấu trúc độc lập đủ 43: {independent.get('all_43_independently_confirmed',False)}. Không cho phép pipeline kiểm tra tự động từ công cụ này.", '',
        '## Cảnh báo',*(result['warnings'] or ['Không phát hiện vi phạm guard; vẫn phải xem overlay và vị trí hai pad của từng ROI.']), '',
        '## Tệp', 'overlay_43_roi_target.png / overlay_preview.jpg: ROI cam cần duyệt, đỏ là ngoài ảnh; dấu điểm xanh=inlier, đỏ=outlier.',
        'point_correspondences.jpg: các cặp điểm nối nhau. point_errors.csv: sai số xuôi/ngược và leave-one-out.',
        'point_selection_evidence.json: điểm nhấp ban đầu, tâm fit, bằng chứng biên/độ ổn định và xác nhận của người dùng nếu chọn theo lỗ. Điểm thủ công cũ không tự coi là tâm lỗ.',
        'rois_transformed.json: tọa độ mới CHỈ trong thư mục kết quả; JSON ROI gốc giữ nguyên. ROI ngoài hull điểm có thông tin khoảng ngoại suy.',
        'reference_and_warped.jpg: reference cạnh ảnh mới warp về reference. target_warped_to_reference.png: ảnh dẫn xuất, không phải dữ liệu huấn luyện.', '',
        'Không tự xác nhận pad, không phân loại OK/BRIDGE, không sửa GUI/checkpoint/dataset. RANSAC có thể chọn sai tập khi quá ít điểm hoặc nhiều điểm sai; người dùng phải duyệt.']
    (folder/'BAO_CAO_CAN_CHINH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(folder/'preservation_check.json',{p:sha(p)==v for p,v in store.manifest['protected_files'].items()})
    if verification_assets is not None and independent:
        from pcb_manual_independent_verification import export_verification
        export_verification(folder,independent,verification_assets)
    return folder
