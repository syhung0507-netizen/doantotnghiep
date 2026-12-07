"""Compare pad-context and solder-joint templates after verified PCB rotation."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from bridge_alignment_4holes_4pads import frame
from experiment_pcb_cardinal_rotation import ANGLES, camera_paths, inspect, rotate
from experiment_pcb_direct_sift import points
from experiment_pcb_template_matching import (
    MAX_CYCLE, MAX_SHIFT, MIN_GAP, MIN_SCORE, PAIR_SHIFT, SEARCH, crop, draw, gradients, pair_shift, peak,
)
from pcb_insufficient_solder_camera_inspection import CONFIG, CONFIG_SHA
from pcb_mobilenet_inspection import PcbMobileNetInspector
from pcb_sift_reference_experiment import (
    APPROVED_ROI_SHA, ROOT, ROI_FILE, load, reference_assets, save_csv, save_image, save_json, sha, sift_tools,
)


METHODS = ('pad_context', 'solder_joint')
MANUAL_CORRECT_MAX_PX = 10.


def annotations(path, sources, ids):
    if path is None:
        return {}
    labels = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            key = r['image'], r['pad_id']
            if key[0] not in sources or key[1] not in ids or key in labels:
                raise ValueError(f'Ảnh/pad không hợp lệ hoặc lặp trong tọa độ thủ công: {key}')
            if not r['x'].strip() and not r['y'].strip():
                continue
            labels[key] = np.array([float(r['x']),float(r['y'])])
            if not np.isfinite(labels[key]).all():
                raise ValueError(f'Tọa độ thủ công không hữu hạn: {key}')
    return labels


def locate(reference, aligned, valid, pad, all_pads, method):
    center=np.array(pad['center_xy'],dtype=float)
    x,y=np.rint(center).astype(int)
    size=float(pad['radius_px'])
    radius=round(size*(1.48 if method=='pad_context' else .85))
    span=radius+SEARCH
    result=dict(pad_id=pad['id'],center_xy=center.tolist(),status='NOT_FOUND')
    if min(x,y,reference.shape[1]-1-x,reference.shape[0]-1-y)<span:
        return dict(result,reason='Cửa sổ tìm kiếm ra ngoài ảnh.')
    yy,xx=np.ogrid[y-radius:y+radius+1,x-radius:x+radius+1]
    d2=(yy-y)**2+(xx-x)**2
    if method=='pad_context':
        use=(d2 >= (.77*size)**2) & (d2 <= radius**2)
        for other in all_pads:
            if other['id']!=pad['id']:
                u,v=other['center_xy']
                use &= (xx-u)**2+(yy-v)**2 > float(other['radius_px'])**2
    else:
        use=d2<=radius**2
    mask=use.astype(np.uint8)
    template=reference[y-radius:y+radius+1,x-radius:x+radius+1]
    if use.sum()<128 or template[use].std()<6 or np.any(valid[y-span:y+span+1,x-span:x+span+1]!=255):
        return dict(result,reason='Mẫu ít đặc trưng hoặc cửa sổ thiếu pixel nguồn.')
    score,gap,shift=peak(aligned[y-span:y+span+1,x-span:x+span+1],template,mask)
    dx,dy=shift
    target=aligned[y+dy-radius:y+dy+radius+1,x+dx-radius:x+dx+radius+1]
    reverse,_,back=peak(reference[y-span:y+span+1,x-span:x+span+1],target,mask)
    cycle=float(np.linalg.norm(back))
    passed=(min(score,reverse)>=MIN_SCORE and gap>=MIN_GAP and cycle<=MAX_CYCLE
            and np.linalg.norm(shift)<=MAX_SHIFT and np.max(np.abs(shift))<SEARCH)
    return dict(result,status='PASS' if passed else 'NOT_FOUND',score=score,peak_gap=gap,reverse_score=reverse,
                cycle_px=cycle,proposed_xy=(center+shift).tolist(),shift_xy=shift.tolist(),
                reason='' if passed else 'Tương quan, đỉnh khớp, kiểm tra ngược hoặc độ dịch chưa đạt.')


def evaluate_pad(proposal, manual, id_, radius):
    if proposal['status']!='PASS' or id_ not in manual:
        return None,None
    p=np.asarray(proposal['proposed_xy'])
    distance=float(np.linalg.norm(p-manual[id_]))
    # A wrong-neighbor verdict requires annotations for every pad in the tested scope.
    if not manual.complete:
        return distance,None
    nearest=min(manual,key=lambda k:np.linalg.norm(p-manual[k]))
    wrong=nearest!=id_ and np.linalg.norm(p-manual[nearest])<=radius
    return distance,bool(wrong)


class ManualPoints(dict):
    def __init__(self, entries, ids):
        super().__init__(entries)
        self.complete=set(self)==ids


def contact(fixed, adjusted, rois):
    board=np.full((5*135,5*338,3),236,np.uint8)
    for i,r in enumerate(rois):
        rid=r['id']
        x,y=(i%5)*338,(i//5)*135
        cv2.putText(board,f'{rid}   FIXED / CONTEXT / JOINT',(x+5,y+18),0,.46,(20,20,20),1,cv2.LINE_AA)
        for col,im in enumerate((fixed[rid],*(adjusted[k].get(rid) for k in METHODS))):
            left=x+5+col*110
            if im is None:
                cv2.putText(board,'NOT FOUND',(left,y+68),0,.4,(20,20,160),1,cv2.LINE_AA)
                continue
            scale=min(105/im.shape[1],102/im.shape[0])
            patch=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            board[y+29:y+29+patch.shape[0],left:left+patch.shape[1]]=patch[:,:,None]
    return board


def row_base(name, rotation, method, roi, status, reason):
    a,b=roi['pad_ids']
    return dict(image=name,applied_clockwise=rotation['applied_clockwise'],detected_clockwise=rotation['detected_clockwise'],
                method=method,roi_id=roi['id'],pad_a=a,pad_b=b,status=status,reason=reason,
                score_a=None,score_b=None,center_error_a_px=None,center_error_b_px=None,
                center_error_mean_px=None,correct_pair=None,
                wrong_neighbor_a=None,wrong_neighbor_b=None,dx_px=None,dy_px=None)


def match_rotation(image, path, directory, rotation, assets, rois, pads, labels, template):
    report=load(directory/'report.json')
    if report['status']!='PASS':
        return [row_base(path.name,rotation,k,r,'SKIPPED_ALIGNMENT',report['reason']) for k in METHODS for r in rois],[]
    raw,turn=rotate(image,rotation['applied_clockwise'])
    H=np.linalg.solve(assets[4],np.asarray(report['homography_to_reference']))
    valid_source=np.full(raw.shape,255,np.uint8)
    shape=template.shape[::-1]
    aligned=cv2.warpPerspective(raw,H,shape)
    mask=cv2.warpPerspective(valid_source,H,shape,flags=cv2.INTER_NEAREST)
    ref,target=gradients(template),gradients(aligned)
    fixed={r['id']:crop(raw,valid_source,H,r,np.zeros(2)) for r in rois}
    manual={}
    pad_by_id={p['id']:p for p in pads}
    ids=set(pad_by_id)
    for (name,id_),xy in labels.items():
        if name==path.name:
            if (xy<0).any() or (xy>=image.shape[::-1]).any():
                raise ValueError(f'Tọa độ đánh dấu nằm ngoài BMP: {path.name}, {id_}')
            manual[id_]=points(H@turn,[xy])[0]
    manual=ManualPoints(manual,ids)
    pad_rows,rows,adjusted=[],[],{}
    for method in METHODS:
        matches={p['id']:locate(ref,target,mask,p,pads,method) for p in pads}
        errors={k:evaluate_pad(v,manual,k,pad_by_id[k]['radius_px']) for k,v in matches.items()}
        crops,shifts={},{}
        for r in rois:
            a,b=r['pad_ids']
            row=row_base(path.name,rotation,method,r,'NOT_FOUND','')
            shift,reason=pair_shift(r,matches)
            if shift is not None:
                try:
                    crops[r['id']]=crop(raw,valid_source,H,r,shift)
                except ValueError as exc:
                    reason=str(exc)
                else:
                    shifts[r['id']]=shift
                    row.update(status='FOUND',dx_px=float(shift[0]),dy_px=float(shift[1]))
            pair_errors=[errors[a][0],errors[b][0]]
            row.update(reason=reason,score_a=matches[a].get('score'),score_b=matches[b].get('score'),
                center_error_a_px=pair_errors[0],center_error_b_px=pair_errors[1],
                center_error_mean_px=float(np.mean(pair_errors)) if None not in pair_errors else None,
                correct_pair=(row['status']=='FOUND' and max(pair_errors)<=MANUAL_CORRECT_MAX_PX)
                if a in manual and b in manual else None,
                wrong_neighbor_a=errors[a][1],wrong_neighbor_b=errors[b][1])
            rows.append(row)
        for id_,match in matches.items():
            error,wrong=errors[id_]
            pad_rows.append(dict(image=path.name,applied_clockwise=rotation['applied_clockwise'],method=method,
                center_error_px=error,correct_pad=(error is not None and error<=MANUAL_CORRECT_MAX_PX)
                if id_ in manual else None,wrong_neighbor=wrong,**match))
        adjusted[method]=crops
        save_image(directory/f'{method}_overlay.jpg',draw(aligned,rois,matches,shifts))
    save_image(directory/'crop_comparison.jpg',contact(fixed,adjusted,rois))
    return rows,pad_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',nargs='*',type=Path)
    parser.add_argument('--manual-centers',type=Path,help='CSV image,pad_id,x,y in the original camera BMP coordinates')
    args=parser.parse_args()
    sources=[p.resolve(strict=True) for p in (args.images or camera_paths())]
    if len({p.stem for p in sources})!=len(sources):
        parser.error('Tên BMP phải duy nhất.')
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    assets=reference_assets()
    ref_path,ref,rois,preview,matrix,transfer,_=assets
    if preview is None or sha(ROI_FILE.read_bytes())!=APPROVED_ROI_SHA or sha(CONFIG.read_bytes())!=CONFIG_SHA:
        raise ValueError('Checksum reference hoặc cấu hình ROI không hợp lệ.')
    inspector=PcbMobileNetInspector(predictor=object(),scope='same_row_or_column')
    inspector.solder_inspector=SimpleNamespace(config=load(CONFIG))
    det,clahe=sift_tools()
    relevant={k for r in rois for k in r['pad_ids']}
    pads=[p for p in load(ROI_FILE)['pads'] if p['id'] in relevant]
    labels=annotations(args.manual_centers,{p.name for p in sources},relevant)
    template=cv2.warpPerspective(ref.image,np.linalg.inv(matrix),inspector.reference.shape[::-1])
    out=ROOT/'results/template_matching_experiment'/f'rotation_templates_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True)
    print(out,flush=True)
    save_csv(out/'manual_centers_blank.csv',[dict(image=f.name,pad_id=p['id'],x='',y='') for f in sources for p in pads])
    save_json(out/'config.json',dict(reference=str(ref_path),reference_sha256=sha(ref_path.read_bytes()),
        roi_sha256=APPROVED_ROI_SHA,roi_ids=[r['id'] for r in rois],sources=[str(p) for p in sources],
        manual_centers=str(args.manual_centers) if args.manual_centers else None,manual_points=len(labels),
        manual_correct_max_px=MANUAL_CORRECT_MAX_PX,
        search_px=SEARCH,min_score=MIN_SCORE,min_gap=MIN_GAP,max_cycle_px=MAX_CYCLE,
        max_pad_shift_px=MAX_SHIFT,max_pair_disagreement_px=PAIR_SHIFT))
    rows,pad_rows,images=[],[],[]
    for path in sources:
        image,_=frame(path)
        folder=out/path.stem
        rotations,_,_=inspect(path,folder,ref,rois,preview,matrix,transfer,inspector,det,clahe)
        for rotation in rotations:
            angle=rotation['applied_clockwise']
            r,p=match_rotation(image,path,folder/f'rotation_{angle:03}',rotation,assets,rois,pads,labels,template)
            rows.extend(r)
            pad_rows.extend(p)
            for method in METHODS:
                group=[x for x in r if x['method']==method]
                images.append(dict(**rotation,method=method,found=sum(x['status']=='FOUND' for x in group),
                    not_found=sum(x['status']=='NOT_FOUND' for x in group),
                    skipped=sum(x['status']=='SKIPPED_ALIGNMENT' for x in group),expected=25))
        print(path.name,[(r['detected_clockwise'],r['status']) for r in rotations],flush=True)
    save_csv(out/'image_results.csv',images)
    save_csv(out/'roi_results.csv',rows)
    save_csv(out/'pad_results.csv',pad_rows or [],fields=['image','applied_clockwise','method','center_error_px','correct_pad',
        'wrong_neighbor','pad_id','center_xy','status','reason','score','peak_gap','reverse_score','cycle_px','proposed_xy','shift_xy'])
    lines=['# Template Matching theo hướng PCB', '',
           'Thí nghiệm offline. Giữ nguyên SIFT và kiểm chứng hình học 25 ROI. '
           'Chỉ thử khớp cục bộ trên những lượt đạt. Template pad_context dùng vành pad và cấu trúc lân cận. '
           'Template solder_joint dùng vùng bên trong mối hàn. Khung xanh lam là ROI cố định. Khung xanh lá là ROI tinh chỉnh.',
           '', '| Hướng PCB đo được | Template | Ảnh qua căn chỉnh | Cặp tìm được / cặp đã tìm |',
           '|---|---|---:|---:|']
    for angle in ANGLES:
        for method in METHODS:
            group=[r for r in images if r['detected_clockwise']==angle and r['method']==method and r['status']=='PASS']
            lines.append(f'| {angle}° | {method} | {len(group)} | {sum(r["found"] for r in group)} / {25*len(group)} |')
    lines += ['',f'Tổng lượt ảnh dừng trước Template Matching: {sum(r["status"]!="PASS" for r in images)//2}.',
              f'Sai số tâm tính theo pixel trong hệ tọa độ 25 ROI gốc. Đúng tâm khi sai số ≤ {MANUAL_CORRECT_MAX_PX:g} px. '
              'Đúng cặp khi có crop tinh chỉnh và cả hai tâm đều đạt. '
              'Chỉ tính nhầm pad bên cạnh nếu cả 32 pad của ảnh có tọa độ đánh dấu thủ công.',
              '', '| Template | Đúng pad / pad đã đánh dấu | Đúng cặp / cặp đã đánh dấu | Median sai số tâm | Nhầm pad / số có thể đánh giá |',
              '|---|---:|---:|---:|---:|']
    for method in METHODS:
        group=[r for r in pad_rows if r['method']==method]
        errors=[r['center_error_px'] for r in group if r['center_error_px'] is not None]
        wrong=[r['wrong_neighbor'] for r in group if r['wrong_neighbor'] is not None]
        correct=[r['correct_pad'] for r in group if r['correct_pad'] is not None]
        pairs=[r['correct_pair'] for r in rows if r['method']==method and r['correct_pair'] is not None]
        lines.append(f'| {method} | {f"{sum(correct)}/{len(correct)}" if correct else "Chưa đo"} | '
                     f'{f"{sum(pairs)}/{len(pairs)}" if pairs else "Chưa đo"} | '
                     f'{f"{np.median(errors):.2f} px" if errors else "Chưa đo"} | '
                     f'{f"{sum(wrong)}/{len(wrong)}" if wrong else "Chưa đo"} |')
    lines += ['', '[CSV theo lượt ảnh](image_results.csv) · [CSV theo ROI](roi_results.csv) · '
              '[CSV theo pad](pad_results.csv) · [CSV trống để nhập tâm pad](manual_centers_blank.csv)',
              '', 'Các biến thể xoay số của cùng BMP kiểm tra tính lặp lại theo hướng. '
              'Chúng không phải các lần chụp độc lập dưới góc chiếu sáng khác nhau.']
    (out/'BAO_CAO_TEMPLATE_THEO_HUONG.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
