"""Offline Template Matching versus the current fixed 25 bridge crops."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from bridge_alignment_4holes_4pads import frame
from experiment_pcb_direct_sift import points
from pcb_insufficient_solder_camera_inspection import CONFIG, CONFIG_SHA
from pcb_mobilenet_inspection import PcbMobileNetInspector
from pcb_sift_reference_experiment import (
    APPROVED_ROI_SHA, ROOT, ROI_FILE, Features, check_checkpoint, load, mapped_rois,
    reference_assets, register, save_csv, save_image, save_json, sha, sift_tools,
    verify_missing_bridge_pads, verify_roi_geometry,
)


SEARCH, MAX_SHIFT, PAIR_SHIFT = 22, 20., 10.
MIN_SCORE, MIN_GAP, MAX_CYCLE = .48, .035, 4.
DEFAULT_STEMS = ('PCB_20261201_224025_784080', 'PCB_20261201_224532_612559',
                 'PCB_20261104_100620_707280', 'PCB_20261201_223956_809686',
                 'PCB_20261204_205206_205901')


def default_paths():
    roots = [ROOT/'results'/n for n in ('sift_new_reference_gui_experiment', 'mobilenet_camera_inspection')]
    paths = []
    for name in DEFAULT_STEMS:
        matches = [f for root in roots for f in root.glob(f'*/{name}.bmp')]
        if len(matches) != 1:
            raise ValueError(f'Cần đúng một BMP camera tên {name}.')
        paths.append(matches[0])
    return paths


def gradients(gray):
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.2)
    return np.clip(cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
                                cv2.Sobel(smooth, cv2.CV_32F, 0, 1)), 0, 180)


def peak(search, template, mask):
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    scores[~np.isfinite(scores)] = -1
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    scores[max(0,v-5):v+6,max(0,u-5):u+6] = -1
    return float(score), float(score-scores.max()), np.array([u-SEARCH,v-SEARCH])


def find_pad(ref, target, valid, pad):
    center = np.asarray(pad['center_xy'], dtype=float)
    x, y = np.rint(center).astype(int)
    radius = round(float(pad['radius_px'])*1.24)
    span = radius + SEARCH
    result = dict(pad_id=pad['id'], status='UNCERTAIN', center_xy=center.tolist())
    if min(x, y, target.shape[1]-1-x, target.shape[0]-1-y) < span:
        return dict(result, reason='Vùng tìm kiếm ra ngoài ảnh.')
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    ring = xx*xx+yy*yy
    mask = ((ring >= (.50*pad['radius_px'])**2) & (ring <= radius**2)).astype(np.uint8)
    template = ref[y-radius:y+radius+1,x-radius:x+radius+1]
    search = target[y-span:y+span+1,x-span:x+span+1]
    if np.any(valid[y-span:y+span+1,x-span:x+span+1] != 255) or template[mask>0].std()<6:
        return dict(result, reason='Thiếu pixel nguồn hoặc biên mẫu yếu.')
    score,gap,shift = peak(search,template,mask)
    dx,dy = shift
    observed = target[y+dy-radius:y+dy+radius+1,x+dx-radius:x+dx+radius+1]
    reverse,_,back = peak(ref[y-span:y+span+1,x-span:x+span+1],observed,mask)
    # Reverse search is centered on the original reference position.
    cycle = float(np.linalg.norm(back))
    distance = float(np.linalg.norm(shift))
    passed = (min(score,reverse)>=MIN_SCORE and gap>=MIN_GAP and cycle<=MAX_CYCLE
              and distance<=MAX_SHIFT and np.max(np.abs(shift))<SEARCH)
    return dict(result,status='PASS' if passed else 'UNCERTAIN',
                proposed_xy=(center+shift).tolist(),shift_xy=shift.tolist(),distance_px=distance,
                score=score,peak_gap=gap,reverse_score=reverse,cycle_px=cycle,
                reason='' if passed else 'Đỉnh khớp, kiểm tra ngược hoặc độ dịch chưa đạt.')


def pair_shift(roi, matches):
    a,b = [matches[k] for k in roi['pad_ids']]
    if any(p['status']!='PASS' for p in (a,b)):
        return None,'Ít nhất một pad chưa khớp tin cậy.'
    deltas = np.array([a['shift_xy'],b['shift_xy']], dtype=float)
    if np.linalg.norm(deltas[0]-deltas[1])>PAIR_SHIFT:
        return None,'Hai pad dịch không nhất quán.'
    shift = deltas.mean(axis=0)
    affine = np.array(roi['source_to_crop_affine'])
    size = roi['crop_size']
    for point,radius,delta in zip(roi['pad_centers_xy'],roi['pad_envelope_radii_px'],deltas,strict=True):
        x,y = affine @ np.r_[np.asarray(point)+delta-shift,1.]
        if min(x,y,size['width']-1-x,size['height']-1-y)<radius-1e-6:
            return None,'Biên pad vượt khung crop theo kích thước đã duyệt.'
    return shift,''


def crop(image, mask, matrix, roi, shift):
    affine = np.vstack((roi['source_to_crop_affine'], [0.,0.,1.]))
    translation = np.eye(3)
    translation[:2,2] = -shift
    H = affine @ translation @ matrix
    size = roi['crop_size']['width'],roi['crop_size']['height']
    if not np.all(cv2.warpPerspective(mask,H,size,flags=cv2.INTER_NEAREST)==255):
        raise ValueError(f'{roi["id"]}: crop thiếu pixel nguồn.')
    return cv2.warpPerspective(image,H,size,flags=cv2.INTER_LINEAR)


def sheet(rows, fixed, adjusted):
    view = np.full((len(rows)*91,354,3),235,np.uint8)
    for i,(row,baseline) in enumerate(zip(rows,fixed,strict=True)):
        top=i*91
        cv2.putText(view,f'{row["roi_id"]}   Fixed: {row["fixed_label"]}   Template: {row["template_label"] or "UNCERTAIN"}',
                    (6,19),0,.45,(20,20,20),1,cv2.LINE_AA)
        for j,image in enumerate((baseline, adjusted.get(row['roi_id']))):
            if image is None:
                continue
            factor=min(169/image.shape[1],63/image.shape[0])
            tile=cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
            view[top+24:top+24+tile.shape[0],6+j*174:6+j*174+tile.shape[1]]=tile[:,:,None]
    return view


def draw(aligned, rois, matches, adjusted):
    view=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
    for r in rois:
        poly=np.float64(r['polygon_xy'])
        cv2.polylines(view,[np.rint(poly).astype(np.int32)],True,(235,175,50),2,cv2.LINE_AA)
        shift=adjusted.get(r['id'])
        if shift is not None:
            xy=np.rint(poly+shift).astype(np.int32)
            cv2.polylines(view,[xy],True,(45,235,65),2,cv2.LINE_AA)
            cv2.putText(view,r['id'][-3:],tuple(xy[0]),0,.6,(45,235,65),2,cv2.LINE_AA)
    for p in matches.values():
        a=tuple(np.rint(p['center_xy']).astype(int))
        cv2.drawMarker(view,a,(235,175,50),cv2.MARKER_CROSS,14,2)
        if p['status']=='PASS':
            b=tuple(np.rint(p['proposed_xy']).astype(int))
            cv2.circle(view,b,8,(0,220,255),2,cv2.LINE_AA)
            cv2.line(view,a,b,(0,220,255),2,cv2.LINE_AA)
    return view


def inspect(path, folder, assets, inspector, detector, clahe):
    _,ref,rois,preview,transfer_matrix,transfer,_ = assets
    image,digest = frame(path)
    snapshot=load(path.parent/'report.json')['snapshot']
    folder.mkdir()
    query=Features(image,2000,detector,clahe)
    sift,H,_,_=register(query,ref)
    report=dict(image=path.name,source=str(path),source_sha256=digest,sift=sift,geometry=None,
                fixed_count=0,matched_count=0,label_changes=0,reason='')
    try:
        if sift['status']!='PASS':
            raise ValueError(sift['reason'])
        mapped_rois(preview,np.linalg.inv(H),image.shape)
        matrix=np.linalg.solve(transfer_matrix,H)
        geometry=verify_roi_geometry(image,matrix,transfer,inspector,rois)
        verify_missing_bridge_pads(path,matrix,geometry,dict(
            snapshot=snapshot,sift_status='PASS',source_to_reference=H),rois,inspector)
        report['geometry']=geometry
        if not geometry['passed']:
            raise ValueError(geometry.get('reason') or 'Chưa xác minh được hình học 25 ROI.')
        rows,pads=compare_crops(image,matrix,folder,assets,inspector)
        report.update(fixed_count=len(rows),matched_count=sum(bool(r['template_label']) for r in rows),
                      label_changes=sum(bool(r['template_label']) and r['template_label']!=r['fixed_label'] for r in rows))
    except ValueError as exc:
        report['reason']=str(exc)
        rows,pads=[],[]
    save_json(folder/'report.json',report)
    return report,rows,pads


def compare_crops(image, matrix, folder, assets, inspector):
    rois=assets[2]
    frame_mask=np.full(image.shape,255,np.uint8)
    aligned=cv2.warpPerspective(image,matrix,inspector.reference.shape[::-1])
    valid=cv2.warpPerspective(frame_mask,matrix,inspector.reference.shape[::-1],flags=cv2.INTER_NEAREST)
    document=load(ROI_FILE)
    ids={pid for r in rois for pid in r['pad_ids']}
    # Render the current SIFT reference in the original ROI coordinates.
    # This keeps the official pad centers and crop transform in one grid.
    template=cv2.warpPerspective(assets[1].image,np.linalg.inv(assets[4]),aligned.shape[::-1])
    ref,target=gradients(template),gradients(aligned)
    matches={p['id']:find_pad(ref,target,valid,p) for p in document['pads'] if p['id'] in ids}
    fixed=[crop(image,frame_mask,matrix,r,np.zeros(2)) for r in rois]
    adjusted,shifts,reasons={},{},{}
    for r in rois:
        rid=r['id']
        shift,reason=pair_shift(r,matches)
        reasons[rid]=reason
        if shift is not None:
            try:
                adjusted[rid]=crop(image,frame_mask,matrix,r,shift)
            except ValueError as exc:
                reasons[rid]=str(exc)
            else:
                shifts[rid]=shift
    predictions=inspector.predictor.predict(fixed+list(adjusted.values()))
    if len(predictions)!=len(fixed)+len(adjusted):
        raise ValueError('Checkpoint trả thiếu dự đoán.')
    new=dict(zip(adjusted,predictions[len(fixed):],strict=True))
    rows=[]
    for r,before in zip(rois,predictions[:len(fixed)],strict=True):
        rid=r['id']
        after=new.get(rid)
        shift=shifts.get(rid)
        rows.append(dict(roi_id=rid,pads='|'.join(r['pad_ids']),fixed_label=before['label'],
            fixed_probability_bridge=before['probability_bridge'],template_label=after['label'] if after else '',
            template_probability_bridge=after['probability_bridge'] if after else None,
            dx_px=float(shift[0]) if shift is not None else None,dy_px=float(shift[1]) if shift is not None else None,
            crop_width=r['crop_size']['width'],crop_height=r['crop_size']['height'],reason=reasons[rid]))
    (folder/'fixed').mkdir()
    (folder/'template').mkdir()
    for r,baseline in zip(rows,fixed,strict=True):
        rid=r['roi_id']
        save_image(folder/'fixed'/f'{rid}.png',baseline)
        if rid in adjusted:
            save_image(folder/'template'/f'{rid}.png',adjusted[rid])
    save_image(folder/'pad_overlay.jpg',draw(aligned,rois,matches,shifts))
    save_image(folder/'crop_comparison.jpg',sheet(rows,fixed,adjusted))
    save_csv(folder/'predictions.csv',rows)
    save_csv(folder/'pad_matches.csv',list(matches.values()),
             fields=['pad_id','status','center_xy','proposed_xy','shift_xy','distance_px','score',
                     'peak_gap','reverse_score','cycle_px','reason'])
    return rows,list(matches.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',nargs='*',type=Path,help='Camera BMPs with report.json next to each image')
    args=parser.parse_args()
    paths=[p.resolve(strict=True) for p in (args.images or default_paths())]
    if len(paths)!=len({p.stem for p in paths}):
        parser.error('Tên BMP phải duy nhất.')
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    assets=reference_assets()
    if assets[3] is None or sha(ROI_FILE.read_bytes())!=APPROVED_ROI_SHA or sha(CONFIG.read_bytes())!=CONFIG_SHA:
        raise ValueError('Reference hoặc cấu hình ROI không khớp.')
    inspector=PcbMobileNetInspector(scope='same_row_or_column')
    inspector.solder_inspector=SimpleNamespace(config=load(CONFIG))
    check_checkpoint(inspector.predictor,assets[2])
    detector,clahe=sift_tools()
    out=ROOT/'results/template_matching_experiment'/f'run_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True)
    print(out,flush=True)
    save_json(out/'config.json',dict(sift_reference=str(assets[0]),template_reference=str(assets[0]),
        roi_coordinate_reference=str(inspector.reference_path),
        roi_sha256=APPROVED_ROI_SHA,model=inspector.predictor.metadata,search_radius_px=SEARCH,max_shift_px=MAX_SHIFT,
        pair_disagreement_px=PAIR_SHIFT,min_correlation=MIN_SCORE,min_peak_gap=MIN_GAP,reverse_cycle_px=MAX_CYCLE))
    reports,rows,pads=[],[],[]
    for path in paths:
        report,r,p=inspect(path,out/path.stem,assets,inspector,detector,clahe)
        reports.append(report)
        rows.extend(dict(image=path.name,**x) for x in r)
        pads.extend(dict(image=path.name,**x) for x in p)
        print(path.name,report['fixed_count'],report['matched_count'],report['label_changes'],report['reason'],flush=True)
    save_csv(out/'image_summary.csv',[{k:r[k] for k in
        ('image','source','source_sha256','fixed_count','matched_count','label_changes','reason')} for r in reports])
    if rows:
        save_csv(out/'predictions.csv',rows)
        save_csv(out/'pad_matches.csv',pads,fields=['image','pad_id','status','center_xy','proposed_xy','shift_xy',
            'distance_px','score','peak_gap','reverse_score','cycle_px','reason'])
    changes=Counter((r['fixed_label'],r['template_label']) for r in rows if r['template_label'])
    lines=['# Thử nghiệm Template Matching cho 25 cặp cầu hàn','',
        'Căn chỉnh SIFT và xác minh hình học theo luồng thử nghiệm hiện có. Trong hệ tọa độ 25 ROI gốc, '
        'đối chiếu vành gradient từng pad bằng Template Matching cục bộ. Chỉ dịch crop khi hai pad khớp '
        'hai chiều, cùng hướng dịch và còn nằm trong khung. Crop giữ kích thước, góc và tiền xử lý checkpoint.',
        '', 'Mẫu gradient lấy từ reference SIFT hiện tại, chiếu về hệ tọa độ ROI gốc. '
        'Khung xanh lam là ROI cố định. Khung xanh lá là ROI đã dịch. Dấu tròn vàng là tâm pad khớp.',
        '', '| BMP | Crop cố định | Crop Template Matching | Đổi dự đoán |',
        '|---|---:|---:|---:|']
    for r in reports:
        stem=Path(r['image']).stem
        name=f'[{r["image"]}]({stem}/crop_comparison.jpg)' if r['fixed_count'] else r['image']
        lines.append(f'| {name} | {r["fixed_count"]} | {r["matched_count"]} | {r["label_changes"]} |')
    lines.extend(['', f'Số cặp OK → BRIDGE là {changes["OK","BRIDGE"]}. '
                  f'Số cặp BRIDGE → OK là {changes["BRIDGE","OK"]}.',
                  'Mẫu không đủ bằng chứng chỉ có dự đoán crop cố định. Chưa có nhãn đối chiếu trên bộ ảnh này '
                  'để kết luận phương pháp nào chính xác hơn.', '', '[CSV theo ảnh](image_summary.csv)'])
    if rows:
        lines.append('[CSV dự đoán](predictions.csv) · [CSV khớp từng pad](pad_matches.csv)')
    (out/'BAO_CAO_TEMPLATE_MATCHING.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
