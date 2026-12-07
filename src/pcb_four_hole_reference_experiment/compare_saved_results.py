"""Visualize and summarize recorded transforms; no alignment estimator is run."""
import argparse
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

from evaluate import BASELINE, assets, load, read, image, mark, table


def compare(out):
    out=Path(out)
    _,ref,target,rois,_=assets()
    rows=[]
    for f in sorted(out.glob('PCB_*/report.json')):
        report=load(f);row=report['summary'];rows.append(row)
        if row['valid_holes']!=4 or not row['quad_pass']:
            view=cv2.cvtColor(read(row['source_path']),cv2.COLOR_GRAY2BGR)
            details=report.get('hole_evidence')
            if isinstance(details,dict):
                box=details.get('pcb_search_polygon_xy')
                if box:cv2.polylines(view,[np.rint(box).astype(np.int32)],True,(0,150,255),3)
                for c in details.get('corners',[]):
                    if c.get('passed') and c.get('selected_center_xy'):
                        point=tuple(np.rint(c['selected_center_xy']).astype(int))
                        cv2.drawMarker(view,point,(0,255,255),cv2.MARKER_CROSS,30,3)
                        cv2.putText(view,c['corner'],point,0,1,(0,255,255),2)
            cv2.putText(view,'REJECTED: '+row['reason'],(35,75),0,1.1,(0,100,255),2)
            image(f.parent/'rejection_diagnostic.jpg',cv2.resize(view,(1368,912)))
            continue
        previous=load(next(BASELINE.glob(Path(row['image']).stem+'*/original.json')))
        aligned=read(f.parent/'aligned.png')
        parts=[mark(ref,target,rois,'REFERENCE - UNCHANGED ROI')]
        if previous['H'] is not None:
            warped=cv2.warpPerspective(read(row['source_path']),np.array(previous['H']),ref.shape[::-1])
            parts.append(mark(warped,target,rois,'SAVED SIFT: '+row['sift_final_status']))
        else:
            parts.append(np.zeros((ref.shape[0],ref.shape[1],3),np.uint8))
        parts.append(mark(aligned,target,rois,'FOUR HOLES: '+row['status']))
        image(f.parent/'comparison_reference_sift_holes.jpg',np.hstack([cv2.resize(v,(730,730)) for v in parts]))
    with (out/'roi_comparison.csv').open(encoding='utf-8-sig') as f:
        import csv
        roi=list(csv.DictReader(f))
    statistics=[]
    for branch,prefix in [('bridge25','BRIDGE_'),('legacy_solder34','JOINT_')]:
        for scope in ('all_projected','both_final_pass'):
            both={r['image'] for r in rows if r['status']=='PASS' and r['sift_final_status']=='PASS'}
            values=[float(r['delta_vs_sift_camera_px']) for r in roi
                    if r['roi_id'].startswith(prefix) and r['delta_vs_sift_camera_px']
                    and (scope=='all_projected' or r['image'] in both)]
            statistics.append(dict(branch=branch,scope=scope,roi_comparisons=len(values),
                median_delta_camera_px=float(np.median(values)) if values else None,
                p95_delta_camera_px=float(np.percentile(values,95)) if values else None,
                max_delta_camera_px=max(values) if values else None))
    table(out/'branch_statistics.csv',statistics)
    gained=[r for r in rows if r['status']=='PASS' and r['sift_final_status']!='PASS']
    lost=[r for r in rows if r['status']!='PASS' and r['sift_final_status']=='PASS']
    table(out/'changed_cases.csv',[dict(r,comparison='HOLES_PASS_SIFT_NOT_PASS') for r in gained]+
                                 [dict(r,comparison='SIFT_PASS_HOLES_NOT_PASS') for r in lost])
    lines=['','## So sánh và kết luận thực nghiệm','',
        f'- Bốn lỗ PASS thêm {len(gained)} ảnh mà SIFT cuối chưa PASS; đồng thời không PASS {len(lost)} ảnh SIFT đã PASS.',
        '- Không có bằng chứng để thay thế SIFT hoàn toàn: detector lỗ còn từ chối các ảnh đã được SIFT chấp nhận. '
        'Có thể phát triển thành nhánh dự phòng, với kiểm chứng nội dung PCB độc lập và duyệt vị trí pad.',
        '- Không dùng sai số fit bốn lỗ gần 0 để khẳng định đúng toàn bộ ROI. '
        'Sự khác biệt H với SIFT chỉ là bất đồng hai phương pháp, không tự chỉ ra phương pháp nào đúng.',
        '', '| Nhánh | Phạm vi | Số ROI đối chiếu | Median / P95 / Max (camera px) |',
        '|---|---|---:|---|']
    for r in statistics:
        lines.append(f'| {r["branch"]} | {r["scope"]} | {r["roi_comparisons"]} | '
                     f'{r["median_delta_camera_px"]} / {r["p95_delta_camera_px"]} / {r["max_delta_camera_px"]} |')
    lines+=['','### Nguyên nhân từ chối','']
    for reason,count in Counter(r['reason'] for r in rows if r['status']!='PASS').items():
        lines.append(f'- {count} ảnh: {reason}')
    lines+=['','[Sai lệch theo nhánh](branch_statistics.csv) · [Các trường hợp khác kết quả](changed_cases.csv)',
        '', 'Trong từng thư mục ảnh: `source_overlay.jpg` (hệ camera), `aligned_overlay.jpg` (hệ chuẩn), '
        '`reference_blend.jpg`, `comparison_reference_sift_holes.jpg`. '
        'Ảnh bị từ chối có `rejection_diagnostic.jpg` và lý do trong JSON.', '']
    with (out/'BAO_CAO.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines))
    print('Compared saved transforms: gains',len(gained),'losses',len(lost))
    compare_gui_records(out)


def compare_gui_records(out):
    """Separate actual GUI Auto Rotation logs from the OFF-only SIFT ablation."""
    out=Path(out)
    _,_,_,rois,_=assets()
    centers=np.array([r['center_xy'] for r in rois])
    from evaluate import points
    rows,details=[],[]
    for f in sorted(out.glob('PCB_*/report.json')):
        recorded=load(f);s=recorded['summary']
        doc=load(Path(s['source_path']).parent/'report.json');bridge=doc.get('bridge',doc)
        gui_pass=bool(bridge.get('success'))
        h=bridge.get('source_to_reference')
        viable=[c for c in recorded['orientation_candidates'] if c['quad_pass']]
        selected=next((c for c in viable if c['shift']==s['orientation_shift']),None)
        row=dict(image=s['image'],holes_status=s['status'],gui_success=gui_pass,
            gui_auto_rotation=bool(bridge.get('auto_rotation')),gui_sift_status=bridge.get('sift_status'),
            gui_roi_status=bridge.get('roi_status'),median_delta_camera_px=None,max_delta_camera_px=None)
        if selected is not None and h is not None:
            q=points(np.linalg.inv(np.array(selected['H'])),centers)
            actual=points(np.linalg.inv(np.array(h)),centers)
            distance=np.linalg.norm(q-actual,axis=1)
            row.update(median_delta_camera_px=float(np.median(distance)),max_delta_camera_px=float(distance.max()))
            details.extend(dict(image=s['image'],roi_id=r['id'],holes_status=s['status'],gui_success=gui_pass,
                                delta_camera_px=float(d)) for r,d in zip(rois,distance))
        rows.append(row)
    table(out/'recorded_gui_comparison.csv',rows)
    table(out/'roi_vs_recorded_gui.csv',details)
    gains=[r['image'] for r in rows if r['holes_status']=='PASS' and not r['gui_success']]
    losses=[r['image'] for r in rows if r['holes_status']!='PASS' and r['gui_success']]
    both=sum(r['holes_status']=='PASS' and r['gui_success'] for r in rows)
    lines=['','## Đối chiếu thêm với log GUI thực tế (có Auto Rotation)','',
        'Bảng SIFT phía trên là baseline offline Auto Rotation OFF từ thí nghiệm ngưỡng. '
        'Để tránh gộp lợi ích xử lý hướng vào lợi ích thay SIFT, bảng dưới đọc thêm chính report GUI '
        'của từng lần chụp. GUI bật/tắt Auto Rotation theo thao tác lúc chụp; không chạy lại thuật toán.', '',
        f'- GUI đã lưu: {sum(r["gui_success"] for r in rows)}/{len(rows)} kiểm tra cầu hàn thành công.',
        f'- Bốn lỗ: {sum(r["holes_status"]=="PASS" for r in rows)}/{len(rows)} PASS kiểm chứng hình học/nội dung; không chạy phân loại.',
        f'- Cùng PASS: {both}; bốn lỗ PASS nhưng GUI chưa PASS: {len(gains)}; GUI PASS nhưng bốn lỗ chưa PASS: {len(losses)}.',
        '', 'Các ảnh GUI PASS nhưng bốn lỗ từ chối:', '']
    lines += ['- '+s for s in losses]
    lines+=['','Bộ kiểm chứng hai pipeline khác nhau: SIFT/GUI xác nhận 25 ROI, còn nhánh mới kiểm tra '
            'gradient quanh 25+34 ROI. Do đó số PASS không phải tỷ lệ đúng đo bằng ground truth, '
            'và không phải phép đo thay riêng estimator với mọi điều kiện còn lại đồng nhất.', '',
            '[So sánh log GUI thực tế](recorded_gui_comparison.csv) · [Sai lệch với H GUI đã lưu](roi_vs_recorded_gui.csv)','']
    with (out/'BAO_CAO.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines))
    print('GUI actual',sum(r['gui_success'] for r in rows),'holes gains',len(gains),'losses',len(losses))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('result_dir',type=Path)
    compare(parser.parse_args().result_dir)
