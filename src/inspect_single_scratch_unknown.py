"""Run the existing UNKNOWN algorithm on one exact verified camera BMP."""
import argparse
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

from pcb_scratch_trace_continuity_unknown import ContinuityConfig,build_design_reference,detect_trace_interruptions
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
    if asdict(config)!=load(FROZEN/'config.json')['parameters']:raise ValueError('Current defaults differ from the last run')
    base=next(r for r in read_csv(BASE/'per_image.csv') if r['image_id']==ident)
    if base['status']!='INSPECTED':raise ValueError('No verified alignment; stop without verdict')
    refid=base['reference_id'];template=BASE/f'clean_median_template_{refid}.png'
    cached_path=V2/'predictions'/f'{ident}.json';cached=load(cached_path)
    if Path(cached['source_path']).resolve()!=source:raise ValueError('Cached alignment source differs')
    protected.update({p:sha(p) for p in [source,template,cached_path,DATASET/'labels.csv',DATASET/'annotations/annotations.json']})
    H=np.asarray(cached['homography']);aligned=cv2.warpPerspective(original,H,(1536,1536),borderValue=255)
    out=ROOT/'results'/f'scratch_unknown_single_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False);(out/'code_snapshot').mkdir()
    for p in (ROOT/'src').glob('*.py'):shutil.copy2(p,out/'code_snapshot'/p.name)
    print('OUTPUT',out,flush=True)
    design=build_design_reference(cv2.imread(str(template),0),config)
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
    report=dict(source_path=str(source),image_id=ident,source_sha256=sha(source),width=5472,height=3648,
        default_configuration=asdict(config),defaults_unchanged=True,reference_template=str(template),
        alignment=dict(method='same previously verified frozen H; source byte/pixel identity verified',homography=H.tolist()),
        candidate_count=len(result['detections']),parent_candidates=len({d['parent_candidate_id'] for d in result['detections']}),
        detections=result['detections'],unknown_prediction_pixels=0,
        unknown_compatible_visible_context_pixels=int(np.sum(result['events']['unknown_context']==1)),
        annotation_evaluation=evaluation,same_predictions_as_previous_66_image_run=same_predictions,
        scratch_verdict=None,unknown_verdict=None,no_camera=True,no_gui=True)
    save_json(out/'report.json',report)
    changed=[str(p) for p,v in protected.items() if not p.is_file() or sha(p)!=v]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected files changed')
    text=f'''# Kiểm tra một ảnh bằng continuity UNKNOWN

Ảnh đầu vào: `{source}`. BMP gốc5472×3648, byte và checksum pixel khớp manifest. ID: {ident}.

Chạy lại hàm hiện tại với `ContinuityConfig()` mặc định, không đổi tham số. Dùng cùng phép căn chỉnh đã xác nhận của lượt66ảnh; không nới ngưỡng hoặc chọn ảnh thay thế. Nguồn/code được đối chiếu snapshot của lượt UNKNOWN trước.

- Số ứng viên xuất ra: **{len(result['detections'])}** đoạn nhìn thấy.
- So annotation hiện có: {evaluation['detected_gt_polylines']}/{evaluation['gt_polylines']} nét đạt độ phủ50%, dung sai12pixel camera gốc; phần UNKNOWN không được cộng điểm.
- Dự đoán trong UNKNOWN: **0pixel**.
- Kết quả dự đoán giống lượt66ảnh trước: **{same_predictions}**.

Đỏ là vị trí nghi ngờ xước, không phải nhãn vật lý tự động xác nhận. Cam bán trong suốt làUNKNOWNdo chữ/logo/cấu trúc không đủ thông tin. Không thấy ứng viên tại một vùng không chứng minh vùng đó sạch. Không kết luận phần mạch bị che.

## File kết quả

- `overlay_original.png`: kết quả trên toàn bộ ảnh camera ở độ phân giải gốc, có thêm dải chú thích phía trên.
- `original_vs_overlay.png`: ảnh camera và overlay đặt cạnh nhau, giữ nội dung ảnh gốc.
- `pcb_overlay.png`, `pcb_comparison.png`: hình PCB đã căn chỉnh để quan sát rõ hơn.
- `unknown_mask_original.png`, `unknown_mask_pcb.png`, `candidate_mask_pcb.png`: mask riêng biệt.
- `report.json`, `decisions.json`, `integrity_check.json`: tọa độ, tham số và kiểm tra bảo toàn.

Thư mục: `{out}`.

SHA-256 sau chạy: {len(protected)}file được bảo vệ không thay đổi. Chỉ tạo script điều phối `src/inspect_single_scratch_unknown.py` và kết quả mới. Không sửa thuật toán UNKNOWN, V2, MobileNet, GUI, ảnh hoặc annotation.

```powershell
python src/inspect_single_scratch_unknown.py
```
'''
    with (out/'BAO_CAO.md').open('x',encoding='utf-8') as f:f.write(text)
    print(json.dumps(dict(output=str(out),source=str(source),candidates=report['candidate_count'],annotation=evaluation,
        unchanged_files=len(protected),same_as_previous=same_predictions),indent=2),flush=True)


if __name__=='__main__':main()
