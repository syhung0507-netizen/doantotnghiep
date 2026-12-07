"""Offline new-reference registration from four verified mounting centers only."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from pcb_bridge_hole_alignment import mounting_holes, HoleValidationError
from gradient_verification import verify_fixed_roi_context

BASELINE = ROOT/'results/sift_count_threshold_experiment/20261207_171923_310667_a0c9a22e'
NEW = ROOT/'datasets/pcb_pairs_v2/reference/experimental_20261201_205309_181425_7c131607/reference.json'
PAIRS = ROOT/'datasets/pcb_pairs_v2/annotations/whole_board_20261030_111020_471332_0c4af20a/pair_rois.json'
JOINTS = ROOT/'results/individual_solder_rois/PCB_20261024_103452_281760/20261027_100914_705301/individual_rois.json'
STATIC = ROOT/'datasets/pcb_insufficient_solder_v1/batch_20261116_165732_765394_628eb36f/preparation_report.json'
IDS = {f'ROI_{i:03}' for i in (*range(1,7),*range(21,32),34,*range(37,44))}


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(p,d):
    with p.open('x',encoding='utf-8') as f:
        json.dump(d,f,ensure_ascii=False,indent=2)


def table(p,rows):
    if not rows:return
    with p.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def read(p):
    im=cv2.imdecode(np.frombuffer(Path(p).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    if im is None:raise ValueError('Image unreadable: '+str(p))
    return im


def image(p,im):
    ok,encoded=cv2.imencode(p.suffix,im)
    if not ok:raise ValueError('Cannot encode '+str(p))
    with p.open('xb') as f:f.write(encoded.tobytes())


def points(H,p):
    return cv2.perspectiveTransform(np.float64(p).reshape(1,-1,2),H)[0]


def rect(im):
    h,w=im.shape
    return np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])


def assets():
    config=load(NEW);ref=read(config['file'])
    assert sha(config['file'])==config['reference_sha256']
    target=np.float32(config['hole_centers_reference'])
    frozen=load(BASELINE/'thresholds.json')
    old_to_new=np.array(frozen['reference_transfer']['old_to_new_homography'])
    old_to_legacy=np.array(load(STATIC)['alignment']['camera_to_legacy_homography'])
    joint_to_new=old_to_new @ np.linalg.inv(old_to_legacy)
    pair_doc,joint_doc=load(PAIRS),load(JOINTS)
    rois=[]
    for r in pair_doc['rois']:
        if r['id'] in IDS:
            p=points(old_to_new,r['polygon_xy'])
            rois.append(dict(id='BRIDGE_'+r['id'],original_id=r['id'],branch='bridge',
                             polygon_xy=p.tolist(),center_xy=p.mean(axis=0).tolist()))
    assert len(rois)==25
    for r in joint_doc['rois']:
        x,y,w,h=(r[k] for k in ('x','y','width','height'))
        p=points(joint_to_new,[[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]])
        rois.append(dict(id=f'JOINT_ROI_{r["id"]:02}',original_id=f'ROI_{r["id"]:02}',
                         branch='insufficient_solder_legacy34',polygon_xy=p.tolist(),
                         center_xy=p.mean(axis=0).tolist(),original_xywh=[x,y,w,h]))
    assert len(rois)==59 and len(joint_doc['rois'])==34
    # Non-solder context for independent orientation and displacement evidence.
    mask=np.full(ref.shape,255,np.uint8)
    mask[:50]=mask[-50:]=0;mask[:,:50]=mask[:,-50:]=0
    for r in rois:cv2.fillConvexPoly(mask,np.rint(r['polygon_xy']).astype(np.int32),0)
    for c in target:cv2.circle(mask,tuple(np.rint(c).astype(int)),150,0,-1)
    return config,ref,target,rois,mask


def geometry(raw,ref,H,holes,target,rois):
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        raise ValueError('Invalid/singular homography')
    inverse=np.linalg.inv(H)
    poly=points(inverse,rect(ref)).astype(np.float32)
    area=cv2.contourArea(poly,oriented=True)
    edges=np.linalg.norm(np.roll(poly,-1,axis=0)-poly,axis=1)
    inside,_=cv2.intersectConvexConvex(poly,rect(raw))
    if not cv2.isContourConvex(poly) or not .02<=area/raw.size<=.9 or inside/area<.96 or edges.max()/edges.min()>1.75:
        raise ValueError('Invalid board quadrilateral, image support or scale')
    source=[]
    for r in rois:
        p=np.array(r['polygon_xy'])
        den=np.c_[p,np.ones(4)] @ inverse[2]
        if min(abs(den))<1e-9 or den.min()*den.max()<=0:raise ValueError('Projective fold at '+r['id'])
        q=points(inverse,p)
        if (not np.isfinite(q).all() or q.min()<0 or np.any(q>=np.array(raw.shape[::-1]))
                or not cv2.isContourConvex(q.astype(np.float32)) or cv2.contourArea(q.astype(np.float32))<10):
            raise ValueError('Missing or degenerate ROI '+r['id'])
        source.append(dict(r,polygon_xy=q.tolist(),center_xy=points(inverse,[r['center_xy']])[0].tolist()))
    fit=np.linalg.norm(points(H,holes)-target,axis=1)
    if fit.max()>.1:raise ValueError('Anchor fit residual >0.1 px')
    return source,fit,poly.tolist()


def mark(im,holes,rois,title):
    view=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
    for r in rois:
        p=np.rint(r['polygon_xy']).astype(np.int32)
        color=(255,200,0) if r['branch']=='bridge' else (200,0,255)
        cv2.polylines(view,[p],True,color,2)
        cv2.putText(view,r['original_id'].split('_')[-1],tuple(p[0]),0,.55,color,1,cv2.LINE_AA)
    cv2.polylines(view,[np.rint(holes).astype(np.int32)],True,(20,230,40),3)
    for i,p in enumerate(holes):
        c=tuple(np.rint(p).astype(int));cv2.drawMarker(view,c,(0,255,255),cv2.MARKER_CROSS,32,3)
        cv2.putText(view,str(i+1),(c[0]+18,c[1]-15),0,.9,(0,255,255),2)
    cv2.rectangle(view,(0,0),(im.shape[1],55),(20,20,20),-1)
    cv2.putText(view,title,(12,37),0,.85,(255,255,255),2)
    return view


def correlation(ref,query,mask):
    def grad(im):
        im=cv2.GaussianBlur(cv2.resize(im,(550,550)),(5,5),1.2)
        return np.clip(cv2.magnitude(cv2.Sobel(im,cv2.CV_32F,1,0),cv2.Sobel(im,cv2.CV_32F,0,1)),0,180)
    a,b=grad(ref),grad(query);use=cv2.resize(mask,(550,550),interpolation=cv2.INTER_NEAREST)>0
    return float(np.corrcoef(a[use],b[use])[0,1])


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',default='2026-12-07')
    args=parser.parse_args()
    cv2.setNumThreads(4)
    # Tripwires: these APIs must never be reached, including through reused code.
    forbidden=[]
    def blocked(*a,**kw):
        forbidden.append('forbidden feature/robust estimation call')
        raise RuntimeError('SIFT/findHomography is forbidden in this experiment')
    cv2.SIFT_create=blocked;cv2.findHomography=blocked
    config,ref,target,rois,mask=assets()
    out=ROOT/'results/pcb_four_hole_reference_experiment'/(
        datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out,flush=True)
    protected=[NEW,PAIRS,JOINTS,STATIC,Path(config['file']),BASELINE/'thresholds.json',ROOT/'src/test_2.py',
               ROOT/'src/pcb_sift_reference_experiment.py',ROOT/'src/experiment_pcb_direct_sift.py',
               ROOT/'src/pcb_bridge_hole_alignment.py']
    hashes={str(p):sha(p) for p in protected}
    save_json(out/'reference_rois.json',dict(rois=rois,hole_centers=target.tolist(),
        coordinate_source='Frozen existing GUI old-to-new map and previously validated legacy34 map; no transform refit',
        note='GUI uses 32 solder ROIs; this experiment explicitly checks the preserved older 34-ROI set.'))
    image(out/'reference_overlay.jpg',mark(ref,target,rois,'REFERENCE | CYAN bridge25 | MAGENTA legacy34'))
    with (BASELINE/'images.csv').open(encoding='utf-8-sig') as f:
        inputs=[r for r in csv.DictReader(f) if r['snapshot_at'].startswith(args.date)]
    with (BASELINE/'per_image.csv').open(encoding='utf-8-sig') as f:
        baseline={r['image']:r for r in csv.DictReader(f) if r['config']=='original'}
    rows,roi_rows,hole_rows=[],[],[]
    for n,item in enumerate(inputs,1):
        source=Path(item['source_path']);raw=read(source)
        report=load(source.parent/'report.json')
        assert sha(source)==item['sha256'] and hashlib.sha256(raw.tobytes()).hexdigest()==item['pixel_sha256']
        assert str(Path(report['source_path']).resolve())==str(source.resolve())
        folder=out/source.stem;folder.mkdir()
        row=dict(image=source.name,source_path=str(source),status='FAIL',reason='',valid_holes=0,
            quad_pass=False,orientation_shift=None,orientation_gap=None,context_median_px=None,
            bridge_count=0,joint_count=0,anchor_fit_max_px=None,
            sift_status=baseline[source.name]['sift_status'],sift_final_status=baseline[source.name]['final_status'],
            roi_delta_median_vs_sift_camera_px=None,roi_delta_max_vs_sift_camera_px=None)
        candidates=[];details=None;best=None
        try:
            holes,details=mounting_holes(raw)
            row['valid_holes']=4
            if not all(d.get('center_validated') and not d.get('raw_hough_used') for d in details):
                raise ValueError('Four independently verified centers required')
            for shift in range(4):
                paired=np.roll(holes,shift,axis=0)
                H=cv2.getPerspectiveTransform(np.float32(paired),target)
                candidate=dict(shift=shift,H=H.tolist(),quad_pass=False,context=None,reason='')
                try:
                    projected,fit,polygon=geometry(raw,ref,H,paired,target,rois)
                    aligned=cv2.warpPerspective(raw,H,ref.shape[::-1])
                    candidate.update(quad_pass=True,roi_projection=projected,anchor_fit=fit.tolist(),
                        polygon=polygon,score=correlation(ref,aligned,mask))
                    candidate['context']=verify_fixed_roi_context(ref,aligned,mask,rois)
                except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
                    candidate['reason']=str(exc)
                candidates.append(candidate)
            viable=[c for c in candidates if c['quad_pass']]
            row['quad_pass']=bool(viable)
            if not viable:raise ValueError('All four correspondences failed geometric checks')
            viable.sort(key=lambda c:c['score'],reverse=True)
            accepted=[c for c in viable if c['context']['passed']]
            best=accepted[0] if len(accepted)==1 else viable[0]
            gap=viable[0]['score']-viable[1]['score'] if len(viable)>1 else None
            row.update(orientation_shift=best['shift'],orientation_gap=gap,
                anchor_fit_max_px=max(best['anchor_fit']),context_median_px=best['context']['median_residual_px'],
                bridge_count=25,joint_count=34)
            if len(accepted)==1 and best is viable[0] and (gap is None or gap>=.09):
                row.update(status='PASS',reason='Four verified holes + unique non-solder gradient evidence for all 59 ROI')
            else:
                row.update(status='UNCERTAIN',reason='Missing/ambiguous independent PCB content evidence; not cleared for inference')
            H=np.array(best['H']);inverse=np.linalg.inv(H)
            aligned=cv2.warpPerspective(raw,H,ref.shape[::-1])
            image(folder/'aligned.png',aligned)
            image(folder/'aligned_overlay.jpg',mark(aligned,target,rois,row['status']+' | 25+34 ROI'))
            image(folder/'source_overlay.jpg',mark(raw,np.roll(holes,best['shift'],axis=0),best['roi_projection'],
                                                 row['status']+' | HOLE CORRESPONDENCE'))
            image(folder/'reference_blend.jpg',mark(cv2.addWeighted(ref,.5,aligned,.5,0),target,rois,
                                                  row['status']+' | REF/ALIGNED BLEND'))
            previous=next(BASELINE.glob(source.stem+'*/original.json'))
            previous=load(previous)
            oldH=np.array(previous['H']) if previous['H'] is not None else None
            if oldH is not None:
                centers=np.array([r['center_xy'] for r in rois])
                delta=np.linalg.norm(points(inverse,centers)-points(np.linalg.inv(oldH),centers),axis=1)
                row.update(roi_delta_median_vs_sift_camera_px=float(np.median(delta)),
                           roi_delta_max_vs_sift_camera_px=float(delta.max()))
            for i,r in enumerate(best['roi_projection']):
                roi_rows.append(dict(image=source.name,roi_id=r['id'],status=row['status'],
                    source_x=r['center_xy'][0],source_y=r['center_xy'][1],
                    delta_vs_sift_camera_px=float(delta[i]) if oldH is not None else None,
                    context_support_distance_reference_px=best['context']['nearest_support_px'].get(r['id']),
                    reference_polygon=json.dumps(rois[i]['polygon_xy']),source_polygon=json.dumps(r['polygon_xy'])))
            for i,(c,p,t,err) in enumerate(zip(np.roll(holes,best['shift'],axis=0),points(H,np.roll(holes,best['shift'],axis=0)),target,best['anchor_fit'])):
                hole_rows.append(dict(image=source.name,corner=('TL','TR','BR','BL')[i],
                    camera_x=float(c[0]),camera_y=float(c[1]),reference_x=float(t[0]),reference_y=float(t[1]),
                    mapped_x=float(p[0]),mapped_y=float(p[1]),fit_residual_px=err))
        except (HoleValidationError,ValueError,cv2.error,np.linalg.LinAlgError) as exc:
            row['reason']=str(exc)
            details=getattr(exc,'diagnostics',details)
            if isinstance(details,dict):row['valid_holes']=details.get('valid_holes',0)
        save_json(folder/'report.json',dict(summary=row,hole_evidence=details,orientation_candidates=candidates,
            note='Anchor residual is fit only, not independent accuracy; no classification is run.'))
        if best is None:image(folder/'source_rejected.jpg',cv2.resize(raw,(1368,912)))
        rows.append(row)
        print(f'{n}/{len(inputs)} {source.name}: {row["status"]}',flush=True)
    assert not forbidden
    assert all(sha(p)==h for p,h in hashes.items())
    assert all(sha(r['source_path'])==r['sha256'] for r in inputs)
    table(out/'comparison.csv',rows);table(out/'roi_comparison.csv',roi_rows);table(out/'holes.csv',hole_rows)
    save_json(out/'audit.json',dict(protected_sha256=hashes,forbidden_calls=forbidden,date=args.date,
        reference_path=config['file'],reference_holes=target.tolist(),input_images=inputs,
        orientation='4 cyclic correspondences, one uniquely passing non-solder gradient check',
        gradient_source='Existing verify_fixed_roi_context unchanged; no robust fit, no feature detector'))
    summary(out,rows)
    from compare_saved_results import compare
    compare(out)


def summary(out,rows):
    counts=Counter(r['status'] for r in rows)
    lines=['# Căn chỉnh bằng 4 lỗ vít — reference mới','',
        f'Đánh giá {len(rows)} BMP camera cùng ngày; SIFT baseline được đọc từ kết quả offline đã lưu, không chạy lại.',
        '',f'- 4 lỗ + kiểm tra tứ giác đạt: {sum(r["quad_pass"] for r in rows)}.',
        f'- Kết quả cuối: PASS {counts["PASS"]}, FAIL {counts["FAIL"]}, UNCERTAIN {counts["UNCERTAIN"]}.',
        f'- SIFT hiện tại: PASS SIFT {sum(r["sift_status"]=="PASS" for r in rows)}, '
        f'PASS cuối {sum(r["sift_final_status"]=="PASS" for r in rows)}.',
        '', '## Cơ chế và giới hạn','',
        'Tái sử dụng detector tâm lỗ có xác nhận biên vòng/ellipse ổn định. Tính H bằng '
        'getPerspectiveTransform trên đúng 4 cặp, không fit thêm điểm. Thử 4 thứ tự quay, kiểm tra hướng '
        'độc lập bằng gradient ngoài vùng chân hàn và lỗ vít. Chỉ PASS khi một hướng duy nhất có '
        'đủ bằng chứng phân bố và hỗ trợ quanh cả 25+34 ROI; giữ ngưỡng gradient của bộ kiểm chứng hiện có. '
        'Khoảng cách score giữa hai hướng tối thiểu 0,09, tái sử dụng biên phân biệt đỉnh của bộ đối chiếu gradient.',
        '', 'Không gọi SIFT, findHomography, RANSAC hoặc dùng inlier. Hai API đầu có tripwire chặn runtime. '
        'Sai số bốn neo gần 0 là hệ quả fit đúng 4 điểm, không chứng minh nội dung bên trong đã khớp.',
        '', '25 ROI được giữ ở chính hệ tọa độ GUI reference mới qua phép chuyển đã lưu trước đây. '
        'Không ước lượng lại phép chuyển reference. Bộ thiếu thiếc 34 là bộ cũ còn được lưu, '
        'khác bộ 32 hiện chạy GUI. Giữ nguyên tọa độ/kích thước gốc và phép liên kết hệ chuẩn đã được xác nhận.',
        '', 'Sai lệch ROI là chênh lệch giữa H bốn lỗ và H SIFT đã lưu trên pixel camera. '
        'Nếu SIFT bị từ chối, phép H SIFT chỉ mang tính chẩn đoán. Không coi đây là ground truth. '
        'Không có tâm pad gán thủ công cho toàn bộ tập nên chưa xác nhận độ chính xác tuyệt đối.',
        '', '## Từng ảnh','',
        '| Ảnh | 4 lỗ | Cuối | SIFT cuối | Lệch ROI median / max (camera px) |',
        '|---|---:|---|---|---|']
    for r in rows:
        lines.append(f'| {r["image"]} | {r["valid_holes"]} | {r["status"]} | {r["sift_final_status"]} | '
                     f'{r["roi_delta_median_vs_sift_camera_px"]} / {r["roi_delta_max_vs_sift_camera_px"]} |')
    lines+=['','Chưa đề xuất thay thế SIFT chỉ từ độ khớp 4 neo. Cần xem overlay và độ lệch ở các ROI xa lỗ, '
             'các ảnh xoay và ảnh SIFT từ chối. Ảnh thiếu tâm hoặc thiếu bằng chứng nội dung không được kết luận PCB đạt.',
             '', '[CSV từng ảnh](comparison.csv) · [CSV từng ROI](roi_comparison.csv) · [Tâm lỗ](holes.csv) · [Audit](audit.json)','']
    (out/'BAO_CAO.md').write_text('\n'.join(lines),encoding='utf-8')
    print('DONE '+str(out),flush=True)


if __name__=='__main__':run()
