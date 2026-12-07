"""Run the existing UNKNOWN algorithm on one exact verified camera BMP."""
import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pcb_scratch_local_unknown_deformation import ContinuityConfig,build_local_reference,detect_trace_interruptions
from build_ok_v2_aligned_crops import ROI_FILE
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_trace_continuity_unknown import BASE,V2,MASTER,evaluate_visible
from evaluate_pcb_scratch_opencv import ROOT,DATASET,read_csv,sha,save_json,save_image

FROZEN=ROOT/'results/scratch_trace_continuity_unknown_20261111_072924_962142_3446fca8'
TARGET='PCB_20261110_175224_407369.bmp'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def header(image,title,details):
    scale=image.shape[1]/1536
    border=round(90*scale)
    result=cv2.copyMakeBorder(image,border,0,0,0,cv2.BORDER_CONSTANT,value=(240,240,240))
    cv2.putText(result,title,(round(15*scale),round(32*scale)),cv2.FONT_HERSHEY_SIMPLEX,.65*scale,(0,0,0),max(1,round(scale)))
    cv2.putText(result,details,(round(15*scale),round(66*scale)),cv2.FONT_HERSHEY_SIMPLEX,.5*scale,(0,0,0),max(1,round(scale)))
    return result


def overlay(image,unknown,detections,key,thickness):
    marked=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    marked[unknown]=(marked[unknown]*.70+np.array([0,140,255])*.30).astype(np.uint8)
    for number,item in enumerate(detections,1):
        points=np.rint(item[key]).astype(np.int32)
        cv2.polylines(marked,[points],False,(0,0,255),thickness,cv2.LINE_AA)
        pos=tuple(points[len(points)//2])
        cv2.putText(marked,f'S{number}',pos,cv2.FONT_HERSHEY_SIMPLEX,.6*thickness/3,(0,0,0),max(2,thickness),cv2.LINE_AA)
        cv2.putText(marked,f'S{number}',pos,cv2.FONT_HERSHEY_SIMPLEX,.6*thickness/3,(0,0,255),max(1,thickness//3),cv2.LINE_AA)
    return marked


def project_pads():
    document=load(ROI_FILE);path=ROOT/document['source_image']
    if sha(path)!=document['source_sha256']:raise ValueError('Fixed PCB reference checksum differs')
    reference=cv2.imread(str(path),0);holes,_=mounting_holes(reference)
    target=np.float32([[120,120],[1416,120],[1416,1416],[120,1416]])
    transform=cv2.getPerspectiveTransform(np.float32(holes),target)
    pads=[]
    anchors=list(document['pads'])+[dict(id=f'ISOLATED_{i+1}',center_xy=p['center_xy'],radius_px=40)
        for i,p in enumerate(document['isolated_features_without_pair'])]
    for pad in anchors:
        center=np.float32(pad['center_xy']);r=pad['radius_px']
        probes=np.float32([center,center+[r,0],center+[-r,0],center+[0,r],center+[0,-r]])
        mapped=cv2.perspectiveTransform(probes[None],transform)[0]
        pads.append(dict(id=pad['id'],center=mapped[0].tolist(),radius=float(np.median(np.linalg.norm(mapped[1:]-mapped[0],axis=1)))))
    return pads,dict(roi_file=str(ROI_FILE),reference_path=str(path),source_to_pcb=transform.tolist(),
        solder_anchors=len(pads),isolated_radius_assumption_source_px=40,
        method='existing approved pad centers/radii projected by four mounting holes; no ROI modification')


def describe_candidates(result,design):
    rows=[]
    for i,item in enumerate(result['detections'],1):
        points=np.float32(item['polyline_canonical']);original=np.float32(item['polyline_original'])
        length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum());width=float(item['width_px'])
        samples=[];directions=[]
        for a,b in zip(points[:-1],points[1:]):
            delta=b-a;n=max(2,int(np.ceil(np.linalg.norm(delta)))+1)
            samples.extend(np.linspace(a,b,n));directions.extend([delta/max(np.linalg.norm(delta),1e-6)]*n)
        xy=np.clip(np.rint(samples).astype(int),0,1535);directions=np.asarray(directions)
        cosine=np.clip(np.abs(directions[:,0]*design['tx'][xy[:,1],xy[:,0]]+directions[:,1]*design['ty'][xy[:,1],xy[:,0]]),0,1)
        valid=design['valid'][xy[:,1],xy[:,0]]
        angle=float(np.median(np.degrees(np.arccos(cosine[valid])))) if valid.any() else None
        rows.append(dict(id=f'S{i}',parent_id=item['parent_candidate_id'],length_pcb_px=length,width_pcb_px=width,
            length_width_ratio=length/max(width,1e-6),median_crossing_angle_deg=item['profile_confirmation']['median_crossing_angle_deg'],
            median_ridge_contrast=float(np.median(result['events']['ridge'][xy[:,1],xy[:,0]])),
            two_sided_ridge_fraction=item['profile_confirmation']['two_sided_ridge_fraction'],
            median_two_sided_contrast=item['profile_confirmation']['median_two_sided_contrast'],
            bbox_original_xyxy=np.r_[original.min(axis=0),original.max(axis=0)].tolist(),
            polyline_original=item['polyline_original']))
    return rows


def export_diagnostics(out,aligned,design,result):
    tracks=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
    valid=design['material']>0;tracks[valid]=(tracks[valid]*.55+np.array([0,110,0])).astype(np.uint8)
    tracks[design['unknown']]=(tracks[design['unknown']]*.7+np.array([0,140,255])*.3).astype(np.uint8)
    for y in range(90,1450,55):
        for x in range(90,1450,55):
            if not design['valid'][y,x]:continue
            tx,ty=float(design['tx'][y,x]),float(design['ty'][y,x])
            cv2.arrowedLine(tracks,(round(x-10*tx),round(y-10*ty)),(round(x+10*tx),round(y+10*ty)),(255,255,0),1,tipLength=.3)
    save_image(out/'tracks.png',header(tracks,'TRACK STRUCTURE AND TANGENT DIRECTIONS','Green: estimated conductor | Cyan: tangent | Orange: UNKNOWN'))
    categories=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
    for key,color in [('unknown_ink',[255,180,0]),('unknown_solder',[0,140,255]),('unknown_glare',[0,255,255])]:
        mask=design[key];categories[mask]=(categories[mask]*.4+np.array(color)*.6).astype(np.uint8)
        save_image(out/f'{key}.png',mask.astype(np.uint8)*255)
    save_image(out/'unknown_categories.png',header(categories,'LOCAL UNKNOWN SOURCES','Blue: ink | Orange: solder cores | Yellow: attached glare'))
    save_image(out/'unknown_overlay.png',header(overlay(aligned,design['unknown'],[],'polyline_canonical',3),'LOCAL UNKNOWN - NO VERDICT','Visible track segments outside UNKNOWN remain eligible'))
    save_image(out/'previous_unknown_mask.png',design['old_unknown'].astype(np.uint8)*255)
    save_image(out/'local_deformation_events.png',result['events']['local_deformation_mask'].astype(np.uint8)*255)
    save_image(out/'legacy_continuity_events.png',result['events']['legacy_event_mask'].astype(np.uint8)*255)
    save_image(out/'track_width.png',np.clip(design['width'],0,255).astype(np.uint8))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--filename',default=TARGET)
    args=parser.parse_args();cv2.setNumThreads(4)
    if Path(args.filename).name!=args.filename or not args.filename.lower().endswith('.bmp'):
        raise ValueError('An exact BMP filename is required')
    paths=list((ROOT/'results/mobilenet_camera_inspection').rglob(args.filename))
    if len(paths)!=1:raise FileNotFoundError(f'Expected one exact camera BMP, found {len(paths)}: {paths}; no substitute selected')
    source=paths[0].resolve();rows=read_csv(DATASET/'labels.csv')
    matches=[r for r in rows if Path(r['source_path']).resolve()==source]
    if len(matches)!=1:raise ValueError('Original is not uniquely identified by the existing manifest')
    row=matches[0];ident=row['image_id'];original=cv2.imread(str(source),0)
    if original is None or original.shape!=(3648,5472):raise ValueError('Not the original 5472x3648 image')
    if sha(source)!=row['source_sha256'] or hashlib.sha256(original.tobytes()).hexdigest()!=row['decoded_pixel_sha256']:
        raise ValueError('Camera source checksum differs')
    protected={Path(p):v for p,v in load(MASTER).items()}
    if any(not p.is_file() or sha(p)!=v for p,v in protected.items()):raise ValueError('Protected input differs before execution')
    protected.update({p:sha(p) for p in (ROOT/'src').glob('*.py')})
    for p in (FROZEN/'code_snapshot').glob('*.py'):
        if sha(p)!=sha(ROOT/'src'/p.name):raise ValueError('Existing source differs from last UNKNOWN evaluation: '+p.name)
    config=ContinuityConfig()
    if {k:asdict(config)[k] for k in load(FROZEN/'config.json')['parameters']}!=load(FROZEN/'config.json')['parameters']:raise ValueError('Current defaults differ from the last run')
    base=next(r for r in read_csv(BASE/'per_image.csv') if r['image_id']==ident)
    if base['status']!='INSPECTED':raise ValueError('No verified alignment; stop without verdict')
    refid=base['reference_id'];template=BASE/f'clean_median_template_{refid}.png'
    cached_path=V2/'predictions'/f'{ident}.json';cached=load(cached_path)
    if Path(cached['source_path']).resolve()!=source:raise ValueError('Cached alignment source differs')
    protected.update({p:sha(p) for p in [source,template,cached_path,DATASET/'labels.csv',DATASET/'annotations/annotations.json']})
    H=np.asarray(cached['homography']);aligned=cv2.warpPerspective(original,H,(1536,1536),borderValue=255)
    out=ROOT/'results'/f'scratch_local_unknown_deformation_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False);(out/'code_snapshot').mkdir()
    for p in (ROOT/'src').glob('*.py'):shutil.copy2(p,out/'code_snapshot'/p.name)
    print('OUTPUT',out,flush=True)
    pads,pad_metadata=project_pads()
    for name in [pad_metadata['roi_file'],pad_metadata['reference_path']]:protected[Path(name)]=sha(Path(name))
    shutil.copy2(source,out/'source_original.bmp')
    assert sha(out/'source_original.bmp')==sha(source)
    design=build_local_reference(cv2.imread(str(template),0),aligned,pads,config)
    save_json(out/'local_mask_metadata.json',dict(**design['metadata'],projection=pad_metadata))
    result=detect_trace_interruptions(aligned,H,design,config)
    if result['accepted_mask'][design['unknown']].any():raise RuntimeError('Prediction entered UNKNOWN')
    unknown_original=cv2.warpPerspective(design['unknown'].astype(np.uint8),np.linalg.inv(H),
        (5472,3648),flags=cv2.INTER_NEAREST)>0
    legend='RED: SCRATCH CANDIDATE (unconfirmed) | ORANGE: UNKNOWN (no verdict)'
    marked=overlay(original,unknown_original,result['detections'],'polyline_original',8)
    original_view=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR)
    save_image(out/'overlay_original.png',header(marked,args.filename,legend))
    save_image(out/'original_vs_overlay.png',np.hstack([
        header(original_view,'ORIGINAL CAMERA BMP - UNMODIFIED CONTENT',args.filename),
        header(marked,'UNKNOWN ALGORITHM - CANDIDATES ONLY',legend)]))
    marked_pcb=overlay(aligned,design['unknown'],result['detections'],'polyline_canonical',3)
    save_image(out/'pcb_overlay.png',header(marked_pcb,f'{ident}: {len(result["detections"])} scratch candidate(s)',legend))
    save_image(out/'pcb_comparison.png',np.hstack([
        header(cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR),'ALIGNED INPUT',args.filename),
        header(marked_pcb,'SCRATCH CANDIDATES AND UNKNOWN',legend)]))
    save_image(out/'unknown_mask_original.png',unknown_original.astype(np.uint8)*255)
    save_image(out/'unknown_mask_pcb.png',design['unknown'].astype(np.uint8)*255)
    save_image(out/'candidate_mask_pcb.png',result['accepted_mask']*255)
    save_image(out/'unknown_context.png',result['events']['unknown_context'])
    save_json(out/'decisions.json',result['decisions'])
    entry=next(e for e in load(DATASET/'annotations/annotations.json')['images'] if e['image_id']==ident)
    evaluation=evaluate_visible(result,entry,original.shape,design['unknown'])
    frozen=load(FROZEN/'predictions'/f'{ident}.json')
    same_predictions=result['detections']==frozen['detections']
    candidate_rows=describe_candidates(result,design)
    with (out/'candidates.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','parent_id','length_pcb_px','width_pcb_px','length_width_ratio','median_crossing_angle_deg','median_ridge_contrast','two_sided_ridge_fraction','median_two_sided_contrast','bbox_original_xyxy','polyline_original'])
        w.writeheader();w.writerows(candidate_rows)
    export_diagnostics(out,aligned,design,result)
    report=dict(source_path=str(source),image_id=ident,source_sha256=sha(source),width=5472,height=3648,
        default_configuration=asdict(config),defaults_unchanged=True,legacy_parameters_unchanged=True,reference_template=str(template),
        alignment=dict(method='same previously verified frozen H; source byte/pixel identity verified',homography=H.tolist()),
        candidate_count=len(result['detections']),parent_candidates=len({d['parent_candidate_id'] for d in result['detections']}),
        detections=result['detections'],candidate_coordinates=candidate_rows,local_unknown_metadata=design['metadata'],unknown_prediction_pixels=0,
        unknown_compatible_visible_context_pixels=int(np.sum(result['events']['unknown_context']==1)),
        annotation_evaluation=evaluation,same_predictions_as_previous_66_image_run=same_predictions,previous_candidate_count=len(frozen['detections']),
        scratch_verdict=None,unknown_verdict=None,no_camera=True,no_gui=True)
    save_json(out/'report.json',report)
    changed=[str(p) for p,v in protected.items() if not p.is_file() or sha(p)!=v]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected files changed')
    descriptions=[]
    for r in candidate_rows:
        bbox=[round(x,1) for x in r['bbox_original_xyxy']]
        descriptions.append(f'| {r["id"]} | {bbox} | {r["length_pcb_px"]:.1f} | {r["width_pcb_px"]:.2f} | {r["median_crossing_angle_deg"]} | {r["median_two_sided_contrast"]:.2f} |')
    text=f'''# Thử nghiệm UNKNOWN cục bộ và xước làm biến dạng đường mạch

Ảnh gốc: `{source}`, BMP5472×3648, byte và checksum pixel khớp manifest.

## Kết quả

- **{len(result['detections'])} đoạn ứng viên**, từ {report['parent_candidates']} parent.
- Bản UNKNOWN trước: {len(frozen['detections'])} ứng viên. Không xem tăng ứng viên là bằng chứng cải thiện độ chính xác.
- Đối chiếu annotation sau dự đoán: {evaluation['detected_gt_polylines']}/{evaluation['gt_polylines']} nét đạt phủ50%, dung sai12pixel gốc. Không cộng điểm cho phần UNKNOWN.
- Không có pixel dự đoán trong UNKNOWN. Đây chỉ là ứng viên nghi ngờ, không tự kết luận vật lý SCRATCH hoặc PCB sạch.

| ID | Bbox trên ảnh camera gốc [x0,y0,x1,y1] | Chiều dài PCBpx | Rộng PCBpx | Góc cắt mạch trung vị (độ) | Tương phản hai phía trung vị |
|---|---|---:|---:|---:|---:|
{chr(10).join(descriptions)}

Polyline đầy đủ trong `candidates.csv` và `report.json`. Tọa độ tính trên ảnh camera5472×3648, không gồm dải chú thích thêm vào overlay. Chiều dài/rộng trong bảng theo hệ PCB1536, không phải mm; tương phản là mức xám sau chuẩn hóa. Một parent có thể được chia thành nhiều đoạn nhìn thấy.

## UNKNOWN bám khu vực gây nhiễu

Giữ cơ chế Otsu → skeleton → distance transform chiều rộng → tensor hướng như bản cũ; tính lại các array vì miền nhìn thấy đã đổi, không khẳng định array số học vẫn giống cũ. Giữ các thông số lọc/hướng/chiều rộng nền cũ. Không sửa code gốc.

Thay khung artwork đầy bằng nét sáng có tương phản cục bộ trong các cửa sổ tìm artwork cũ, cùng biên3pixel. Dùng cả template sạch và ảnh kiểm tra để bù thay đổi ánh sáng. Không phải OCR/logo detector tổng quát. Vùng chân hàn lấy34tâm từ metadata chuẩn hiện có (32pad và2điểmisolated), chiếu bằng bốn lỗ vít; không đổi ROI hoặc nhãn. Radius của2điểmisolated là giả định40pixel source chuẩn, chưa được gán biên thủ công.

Mask phản sáng chỉ được mở rộng tối đa10pixelcanonical ngoài lõi chân hàn, phải là vùng sáng rộng có tương phản cục bộ và nối với lõi kim loại. Opening5pixel hạn chế che nhầm nét xước rất mảnh; không dùng ngưỡng sáng đơn lẻ để kết luận xước. Không có bộ lọc bụi.

UNKNOWN cũ: {design['metadata']['old_unknown_pixels']}pixel ({design['metadata']['old_unknown_pixels']/1536**2:.2%}); UNKNOWN mới: {int(design['unknown'].sum())}pixel ({design['unknown'].mean():.2%}). Mở rộng loại đối tượng được bảo vệ nhưng tổng diện tích có thể giảm vì bỏ box lớn. Chưa có nhãn phân vùng chữ/kim loại để xác nhận biên mask chính xác từng pixel; cần kiểm tra `unknown_categories.png`, đặc biệt sát mép pad. Không khẳng định chắc chắn không che nhầm bất kỳ pixel đồng nào.

## Dấu hiệu xước không đòi mạch đứt hoàn toàn

Ngoài bằng chứng flank xa của continuityUNKNOWN, đo rãnh/ridge sáng hoặc tối tại các offset±4/±8pixel dọc theo hướng mạch. Hai phía phải nhìn thấy, thuộc bề mặt mạch hợp lệ và tương hợp mức sáng. Tâm chỉ cần có biến đổi mảnh đủ tương phản; không cần mất toàn bộ bề rộng đồng. Chỉ ứng viên dài/mảnh và cắt mạch≥30° có đủ hỗ trợ mới được giữ. Khe thiết kế, via và vùng UNKNOWN vẫn không tạo kết luận xước. Các đoạn nhìn thấy trước/sau UNKNOWN tiếp tục được kiểm tra theo cơ chế tìm flank cũ.

Kiểm tra xác nhận bổ sung dùng tiết diện vuông góc với đường nghi ngờ: tâm phải sáng hơn cả hai bên hoặc tối hơn cả hai bên trên ít nhất60% mẫu nhìn thấy. Điều kiện này phân biệt ridge/rãnh với một biên bậc sáng thông thường; mức60% và ngưỡng3/4MAD lấy từ bộ kiểm tra tiết diện sẵn có. Hướng cắt trung vị trên các điểm có tiết diện nhìn thấy phải≥30°, tránh chỉ dựa vào vài điểm ở chỗ uốn. Không lấy giá trị pixel trong UNKNOWN để xác nhận. Có8kiểm tra điều khiển tổng hợp, gồm biên bậc sáng bình thường phải bị loại và nét chữ query dày hơn reference phải còn UNKNOWN.

Lượt đầu được giữ nguyên tại `results/scratch_local_unknown_deformation_20261111_080710_226569_0b630a6a`:28ứng viên nhưng mask còn bám một số dải đồng/lỗ vít. Vì vậy lượt hiện tại chỉ dùng cửa sổ artwork đã biết của PCB này, nét query chỉ mở rộng quanh nét reference; không dùng các hộp sáng tự động chưa xác minh làm vùng chữ. Hai lượt là thử nghiệm phát triển, không phải so sánh trên tập test độc lập.

Phần giữa nét chữ dày được bổ sung từ cường độ ảnh gốc trong từng cửa sổ artwork: ngưỡng ở mức65% giữa percentile20và99, cùng opening5pixel. Không phủ cả hộp. UNKNOWN hiển thị trong miền cách biên canvas20pixel để giữ cả ký hiệu nguồn ở mép dưới; vùng xử lý mạch và ngưỡng an toàn vẫn giữ border60pixel như trước. Không suy ra sạch cho phần ngoài vùng xử lý.

Đây là lượt phát triển trên một ảnh, chưa đánh giá falsepositive trên58ảnh sạch. Không suy diễn độ chính xác tổng quát hoặc tự thay thế bản cũ. Các ngưỡng mới được ghi trong `report.json`, không điều chỉnh theo annotation từng nét trong lượt này.

## File kết quả

- `source_original.bmp`: bản sao nguyên byte ảnh camera gốc.
- `tracks.png`: cấu trúc mạch ước lượng và hướng.
- `unknown_overlay.png`, `unknown_categories.png`, các mask `unknown_*.png`: UNKNOWN riêng theo nguyên nhân.
- `overlay_original.png`, `original_vs_overlay.png`, `pcb_overlay.png`, `pcb_comparison.png`: đỏ=ứng viên, cam=UNKNOWN.
- `candidates.csv`, `report.json`, `decisions.json`, `local_mask_metadata.json`: tọa độ, số đo, lý do, cấu hình và phép chiếu pad.
- `integrity_check.json`: {len(protected)}file bảo vệ không thay đổi.

Mã mới: `src/pcb_scratch_local_unknown_deformation.py`, `src/inspect_scratch_local_unknown_deformation.py`, `src/test_pcb_scratch_local_unknown_deformation.py`. Không sửa thuật toán cũ, V2, MobileNet, GUI, ảnh, annotation hoặc ROI. Chưa tích hợp GUI.

```powershell
python src/inspect_scratch_local_unknown_deformation.py
```

Thư mục kết quả: `{out}`.
'''
    with (out/'BAO_CAO.md').open('x',encoding='utf-8') as f:f.write(text)
    print(json.dumps(dict(output=str(out),source=str(source),candidates=len(result['detections']),
        coordinate_rows=candidate_rows,annotation=evaluation,unknown_pixels=int(design['unknown'].sum()),
        unchanged_files=len(protected)),indent=2),flush=True)


if __name__=='__main__':main()
