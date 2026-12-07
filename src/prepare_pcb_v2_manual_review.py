"""Keep all 172 existing crops and build a separate, unlabeled review manifest."""

import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/'datasets/pcb_pairs_v2/annotations/ok_alignment_20261030_113928_985823_3da056ca'
ROI_FILE = ROOT/'datasets/pcb_pairs_v2/annotations/whole_board_20261030_111020_471332_0c4af20a/pair_rois.json'
UNCERTAINTY_RULES = dict(gap_saturated_fraction=.08,
    gap_saturated_increase_over_reference=.05, severe_relative_focus_ratio=.25)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)


def save_image(path, image):
    ok, data = cv2.imencode('.png',image)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    with path.open('xb') as stream:
        stream.write(data.tobytes())


def read(path):
    image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read crop {path}')
    return image


def get_gap(crop,roi):
    affine=np.array(roi['source_to_crop_affine'])
    a,b=[affine@np.r_[p,1] for p in roi['pad_centers_xy']]
    ra,rb=roi['pad_envelope_radii_px']
    x0=int(np.ceil(a[0]+ra+2))
    x1=int(np.floor(b[0]-rb-2))
    cy=crop.shape[0]//2
    half=round(min(ra,rb)*.55)
    if x1<=x0:
        raise ValueError('No measurable gap in existing ROI')
    return crop[cy-half:cy+half+1,x0:x1],dict(x=x0,y=cy-half,width=x1-x0,height=2*half+1)


def tile(record, crop):
    canvas=np.full((270,460,3),242,np.uint8)
    color=(0,90,220) if record['uncertain_candidate'] else (165,95,20)
    cv2.rectangle(canvas,(1,1),(458,268),color,3)
    cv2.putText(canvas,record['roi_id']+' | KEPT | UNLABELED',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.58,color,2)
    status='UNCERTAIN CANDIDATE / pending review' if record['uncertain_candidate'] else 'Manual review pending'
    source_name=record['source_image'].replace('PCB_20261030_','').replace('.bmp','')
    cv2.putText(canvas,'Source: '+source_name,(10,43),cv2.FONT_HERSHEY_SIMPLEX,.43,(30,30,30),1)
    cv2.putText(canvas,status,(10,62),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    warning=', '.join(record['quality_warnings']) or 'no previous quality warning'
    for line,text in enumerate([warning[i:i+51] for i in range(0,len(warning),51)][:2]):
        cv2.putText(canvas,text,(10,81+17*line),cv2.FONT_HERSHEY_SIMPLEX,.42,(40,40,40),1)
    scale=min(440/crop.shape[1],145/crop.shape[0],1)
    small=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    h,w=small.shape
    canvas[115:115+h,(460-w)//2:(460-w)//2+w]=cv2.cvtColor(small,cv2.COLOR_GRAY2BGR)
    return canvas


def sheet(path, tiles):
    tiles=list(tiles)
    while len(tiles)%4:
        tiles.append(np.full((270,460,3),242,np.uint8))
    save_image(path,np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))


def write_csv(path,records):
    columns=['review_id','source_image','roi_id','crop_path','crop_sha256','keep',
             'excluded','quality_warnings','uncertain_candidate','uncertainty_reasons',
             'manual_review_status','manual_bridge_determinability','manual_observation',
             'formal_label','reviewer','reviewed_at','notes']
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        for record in records:
            row={name:record.get(name) for name in columns}
            row['quality_warnings']=';'.join(record['quality_warnings'])
            row['uncertainty_reasons']=';'.join(record['uncertainty_reasons'])
            writer.writerow(row)


def main():
    old_files={p:digest(p) for p in INPUT.rglob('*') if p.is_file()}
    old_files[ROI_FILE]=digest(ROI_FILE)
    summary=load(INPUT/'summary.json')
    roi_document=load(ROI_FILE)
    roi_by_id={r['id']:r for r in roi_document['rois']}
    reference_path=ROOT/roi_document['source_image']
    old_files[reference_path]=digest(reference_path)
    reference=read(reference_path)
    reference_gap={}
    for roi in roi_document['rois']:
        size=roi['crop_size']
        crop=cv2.warpAffine(reference,np.array(roi['source_to_crop_affine']),
            (size['width'],size['height']),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        gap,_=get_gap(crop,roi)
        reference_gap[roi['id']]=float(np.mean(gap>=245))
    destination=ROOT/'datasets/pcb_pairs_v2/annotations'/(
        f'manual_review_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}')
    destination.mkdir(parents=True,exist_ok=False)
    records=[]
    image_summaries=[]
    uncertain_tiles=[]
    for image_summary in summary['images']:
        source=ROOT/image_summary['source']
        old_files[source]=digest(source)
        quality=load(ROOT/image_summary['quality_report'])
        folder=destination/source.stem
        folder.mkdir(exist_ok=False)
        image_records=[]
        tiles=[]
        for entry in quality['crops']:
            roi=roi_by_id[entry['id']]
            crop_path=ROOT/entry['crop_path']
            old_files[crop_path]=digest(crop_path)
            crop=read(crop_path)
            gap,bbox=get_gap(crop,roi)
            saturation=float(np.mean(gap>=245))
            focus=entry['comparison']['normalized_focus_ratio']
            reasons=[]
            if saturation>=UNCERTAINTY_RULES['gap_saturated_fraction'] and saturation-reference_gap[entry['id']]>=UNCERTAINTY_RULES['gap_saturated_increase_over_reference']:
                reasons.append('gap_partly_obscured_by_bright_saturation')
            if focus<UNCERTAINTY_RULES['severe_relative_focus_ratio']:
                reasons.append('very_low_detail_relative_to_reference')
            record=dict(review_id=f'{source.stem}__{entry["id"]}',source_image=source.name,
                source_path=str(source.relative_to(ROOT)),roi_id=entry['id'],
                crop_path=entry['crop_path'],crop_sha256=old_files[crop_path],
                keep=True,excluded=False,retention_reason='user_requested_keep_all_172',
                quality_warnings=list(entry['flags']),quality_metrics=entry['metrics'],
                alignment_comparison=entry['comparison'],
                uncertain_candidate=bool(reasons),uncertainty_reasons=reasons,
                uncertainty_evidence=dict(gap_bbox_in_crop=bbox,gap_saturated_fraction=saturation,
                    reference_gap_saturated_fraction=reference_gap[entry['id']],
                    relative_focus_ratio=focus),
                manual_review_status='pending',manual_bridge_determinability='pending',
                manual_observation=None,formal_label=None,reviewer='',reviewed_at='',notes='')
            image_records.append(record)
            preview=tile(record,crop)
            tiles.append(preview)
            if reasons:
                uncertain_tiles.append(preview)
        assert len(image_records)==43
        records.extend(image_records)
        sheet(folder/'review_contact_sheet.png',tiles)
        for page,start in enumerate(range(0,len(tiles),16),1):
            sheet(folder/f'review_contact_sheet_{page:02}.png',tiles[start:start+16])
        write_csv(folder/'review_list.csv',image_records)
        image_summaries.append(dict(source_image=source.name,retained_count=43,excluded_count=0,
            quality_warning_count=sum(bool(r['quality_warnings']) for r in image_records),
            uncertain_candidate_count=sum(r['uncertain_candidate'] for r in image_records),
            manual_review_pending_count=43,
            contact_sheet=str((folder/'review_contact_sheet.png').relative_to(ROOT))))
    assert len(records)==172 and len({r['review_id'] for r in records})==172
    uncertain=[r for r in records if r['uncertain_candidate']]
    write_csv(destination/'review_list_172.csv',records)
    write_csv(destination/'uncertain_candidates.csv',uncertain)
    report=dict(source_alignment_run=str(INPUT.relative_to(ROOT)),source_roi_file=str(ROI_FILE.relative_to(ROOT)),
        policy='retain all 172; warnings and uncertainty flags never auto-exclude or assign class',
        total_count=172,retained_count=172,excluded_count=0,formal_label_count=0,
        manual_review_pending_count=172,uncertain_candidate_count=len(uncertain),
        uncertainty_note='Automatic review-priority suggestions, not confirmed manual inability to assess. Only a reviewer sets manual_bridge_determinability to uncertain.',
        uncertainty_rules=UNCERTAINTY_RULES,images=image_summaries,crops=records)
    save_json(destination/'review_manifest_172.json',report)
    save_json(destination/'uncertain_candidates.json',dict(count=len(uncertain),crops=uncertain,
        note=report['uncertainty_note']))
    if uncertain_tiles:
        sheet(destination/'uncertain_contact_sheet.png',uncertain_tiles)
    links=[]
    for record in records:
        target=os.path.relpath(ROOT/record['crop_path'],destination).replace('\\','/')
        warnings=', '.join(record['quality_warnings']) or '—'
        priority='Ưu tiên kiểm tra khả năng quan sát' if record['uncertain_candidate'] else 'Chờ duyệt'
        links.append(f'| {record["review_id"]} | [Mở crop](<{target}>) | {warnings} | {priority} | |')
    text='''# Danh sách duyệt thủ công 172 crop PCB v2

Giữ đủ **172/172 crop**, không loại mẫu nào. Ảnh và dữ liệu cũ không thay đổi.
Các cảnh báo chất lượng chỉ cung cấp thông tin. Không có nhãn OK/BRIDGE chính thức.

- `review_list_172.csv`: danh sách đầy đủ, một dòng cho mỗi crop; mở được bằng Excel.
- `review_manifest_172.json`: cùng danh sách, kèm checksum, cảnh báo và số đo.
- `uncertain_candidates.csv` / `.json`: danh sách ưu tiên kiểm tra khả năng quan sát.
- `uncertain_contact_sheet.png`: xem các ứng viên khó quan sát cạnh nhau.
- Mỗi thư mục ảnh có contact sheet đầy đủ, ba trang nhỏ và CSV riêng.

## Cách ghi kết quả duyệt

Tất cả `manual_review_status` và `manual_bridge_determinability` ban đầu là
`pending`. Có thể ghi kết quả vào một bản sao CSV:

- `manual_review_status`: `reviewed` khi đã xem ảnh.
- `manual_bridge_determinability`: `assessable` nếu nhìn đủ rõ hai chân và khe;
  `uncertain` nếu chưa thể xác định chắc chắn có cầu hàn hay không.
- `manual_observation`: ghi mô tả quan sát, chưa chuyển thành nhãn chính thức.
- Điền `reviewer`, `reviewed_at`, `notes` nếu cần. Giữ `formal_label` trống.
- `keep` luôn giữ `True`, `excluded` luôn giữ `False` theo quyết định hiện tại.

`uncertain_candidate` chỉ là cờ hỗ trợ ưu tiên duyệt, không phải kết luận
thủ công. Cờ được đặt khi vùng khe có >=8% pixel >=245 và tăng >=5 điểm
phần trăm so với cùng ROI ở chuẩn; hoặc chỉ số độ nét tương đối <0,25.
Đây là ngưỡng kinh nghiệm, không phải mô hình phát hiện cầu hàn. Khe đo là
dải trung tâm giữa hai bao chân theo ROI hiện có; tọa độ được lưu trong JSON.
Crop bị cảnh báo lệch ROI/mờ/thiếu sáng/lóa vẫn được giữ, kể cả ứng viên
khó quan sát. Crop không có cờ cũng vẫn cần người duyệt.

## Tổng hợp từng ảnh

| Ảnh | Giữ | Có cảnh báo chất lượng | Ưu tiên xem khả năng quan sát | Loại |
|---|---:|---:|---:|---:|
'''
    for item in image_summaries:
        text+=f'| {item["source_image"]} | 43 | {item["quality_warning_count"]} | {item["uncertain_candidate_count"]} | 0 |\n'
    text+='\n## Danh sách đầy đủ\n\n| Mã duyệt | Ảnh | Cảnh báo cũ | Trạng thái | Ghi chú thủ công |\n|---|---|---|---|---|\n'
    text+='\n'.join(links)+'\n'
    with (destination/'REVIEW_GUIDE.md').open('x',encoding='utf-8') as stream:
        stream.write(text)
    assert all(digest(path)==value for path,value in old_files.items())
    save_json(destination/'integrity_check.json',dict(passed=True,checked_file_count=len(old_files),
        checked_files=[dict(path=str(path.relative_to(ROOT)),sha256=value) for path,value in old_files.items()],
        original_files_modified=0,crops_retained=172,crops_excluded=0,formal_labels_assigned=0))
    print(json.dumps(dict(output=str(destination),retained_count=172,excluded_count=0,
        uncertain_candidate_count=len(uncertain),images=image_summaries),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
