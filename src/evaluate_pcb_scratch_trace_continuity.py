"""Evaluate immutable 66-frame scope with trace continuity and artwork exclusion."""
import csv
import json
import shutil
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pcb_scratch_trace_continuity import ContinuityConfig,build_design_reference,detect_trace_interruptions
from evaluate_pcb_scratch_opencv import ROOT,DATASET,audit,read_csv,sha,save_json,save_image,evaluate_localization,sample_line

BASE=ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
V2=ROOT/'results/scratch_object_filter_v2_20261110_231941_228697_722a205f'
TRACE=ROOT/'results/scratch_trace_reference_multitone_20261111_003555_907551_2fdf5e76'
FIRST=ROOT/'results/scratch_trace_reference_20261111_002108_887265_b7671ef6'
MASTER=ROOT/'results/scratch_opencv_experiment_20261110_183003_096446_daf95ca1/protected_inputs.json'


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def visualize(image,design,result,entry,path):
    panels=[cv2.cvtColor(image,cv2.COLOR_GRAY2BGR) for _ in range(4)]
    panels[0][design['material']>0]=(panels[0][design['material']>0]*.5+[0,100,0]).astype(np.uint8)
    panels[0][design['artwork']>0]=(0,120,230);panels[0][design['via']>0]=(0,210,230)
    panels[1][result['events']['event_mask']]=(255,0,255)
    for line in entry['polylines']:
        xy=cv2.perspectiveTransform(np.float32(line['points'])[None],result['homography'])[0]
        cv2.polylines(panels[2],[np.rint(xy).astype(np.int32)],False,(0,220,0),3)
    for item in result['detections']:
        cv2.polylines(panels[2],[np.rint(item['polyline_canonical']).astype(np.int32)],False,(0,0,255),2)
    for item in result['decisions']:
        if item['removed']:
            xy=cv2.perspectiveTransform(np.float32(item['polyline_original'])[None],result['homography'])[0]
            cv2.polylines(panels[3],[np.rint(xy).astype(np.int32)],False,(255,150,0),2)
    tiles=[]
    for title,panel in zip(['TRACKS; PRINT ORANGE; VIA YELLOW','TRANSVERSE INTERRUPTION EVIDENCE','MANUAL GT GREEN / CANDIDATES RED','REJECTED CANDIDATES BLUE'],panels):
        tile=np.full((820,768,3),240,np.uint8);tile[52:]=cv2.resize(panel,(768,768))
        cv2.putText(tile,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,0,0),1)
        cv2.putText(tile,entry['image_id']+' '+entry['label'],(8,45),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1)
        tiles.append(tile)
    save_image(path,np.hstack(tiles))


def main():
    cv2.setNumThreads(4)
    rows,entries,protected=audit(DATASET);byid={r['image_id']:r for r in rows}
    master=load(MASTER)
    if any(not Path(p).is_file() or sha(Path(p))!=v for p,v in master.items()):raise ValueError('Protected inputs changed before run')
    protected.update({Path(p):v for p,v in master.items()})
    protected.update({p:sha(p) for p in (ROOT/'src').glob('*.py')})
    # Baseline outputs remain immutable too.
    for directory in [V2,TRACE,FIRST]:protected.update({p:sha(p) for p in directory.rglob('*') if p.is_file()})
    selected=read_csv(V2/'per_image.csv');base_rows={r['image_id']:r for r in read_csv(BASE/'per_image.csv')}
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'SCRATCH':8,'NO_SCRATCH':58}:raise ValueError('Scope differs')
    if any(base_rows[r['image_id']]['status']!='INSPECTED' for r in selected):raise ValueError('Alignment failure included')
    out=ROOT/'results'/f'scratch_trace_continuity_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for name in ['models','frames','predictions','decisions','comparisons','code_snapshot']:(out/name).mkdir()
    for p in (ROOT/'src').glob('*.py'):shutil.copy2(p,out/'code_snapshot'/p.name)
    config=ContinuityConfig()
    save_json(out/'config.json',dict(parameters=asdict(config),scope=str(V2),design_templates=str(BASE),
        alignment='same frozen verified H as V2 and trace branches; no new matching or threshold changes',
        geometry_from_clean_templates=True,query_minus_clean_subtraction=False,no_dust_classifier=True,
        artwork_policy='whole known design artwork regions plus conservative bright compact region hypotheses',
        annotations_used_after_prediction_only=True,no_clean_board_verdict=True,tolerance_original_px=12.))
    print('OUTPUT',out,flush=True)
    designs={};records=[];line_rows=[];reasons=Counter()
    trace_lines={(r['image_id'],int(r['polyline_index'])):r for r in read_csv(TRACE/'polyline_coverage.csv')}
    for number,base in enumerate(selected,1):
        ident=base['image_id'];row=byid[ident];refid=base_rows[ident]['reference_id']
        if refid not in designs:
            template=BASE/f'clean_median_template_{refid}.png';protected[template]=sha(template)
            design=build_design_reference(cv2.imread(str(template),0),config);designs[refid]=design
            save_json(out/'models'/f'{refid}.json',dict(template=str(template),sha256=sha(template),**design['metadata']))
            for key in ['material','skeleton','artwork','via','valid']:
                save_image(out/'models'/f'{refid}_{key}.png',design[key].astype(np.uint8)*255)
            save_image(out/'models'/f'{refid}_track_width.png',np.clip(design['width'],0,255).astype(np.uint8))
        design=designs[refid];cached=load(V2/'predictions'/f'{ident}.json');H=np.asarray(cached['homography'])
        original=cv2.imread(row['source_path'],0);image=cv2.warpPerspective(original,H,(1536,1536),borderValue=255)
        record=dict(image_id=ident,filename=Path(row['source_path']).name,label=row['label'],source_path=row['source_path'],
            status='UNPROCESSABLE',error='',reference_id=refid,candidates=0,covered=0,gt_polylines=len(entries[ident]['polylines']),
            supported_fragments=0,unsupported_fragments=0,event_pixels=0,generated_candidates=0)
        try:
            result=detect_trace_interruptions(image,H,design,config)
            evaluation=evaluate_localization(result,entries[ident],original.shape,12.)
            record.update(status='ANALYZED',candidates=len(result['detections']),covered=evaluation['detected_gt_polylines'],
                supported_fragments=evaluation['matched_predictions'],unsupported_fragments=evaluation['unsupported_predictions'],
                event_pixels=int(result['events']['event_mask'].sum()),generated_candidates=len(result['decisions']))
            for d in result['decisions']:reasons.update(d['reasons'])
            save_json(out/'decisions'/f'{ident}.json',result['decisions'])
            save_image(out/'frames'/f'{ident}_aligned.png',image)
            save_image(out/'frames'/f'{ident}_events.png',result['events']['event_mask'].astype(np.uint8)*255)
            save_image(out/'frames'/f'{ident}_accepted.png',result['accepted_mask']*255)
            visualize(image,design,result,entries[ident],out/'comparisons'/f'{ident}.png')
        except Exception as exc:
            record['error']=str(exc);result=dict(detections=[])
            evaluation=dict(gt_line_coverages=[0.]*record['gt_polylines'])
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],homography=H.tolist(),status=record['status'],
            error=record['error'],detections=result['detections'],evaluation=evaluation,scratch_verdict=None))
        for index,line in enumerate(entries[ident]['polylines']):
            points=sample_line(line['points']);xy=cv2.perspectiveTransform(points[None],H)[0]
            ix=np.clip(np.rint(xy[:,0]).astype(int),0,1535);iy=np.clip(np.rint(xy[:,1]).astype(int),0,1535)
            line_rows.append(dict(image_id=ident,polyline_index=index+1,
                length_original_px=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum()),
                v2_coverage=cached['evaluations'][2]['gt_line_coverages'][index],
                trace_reference_coverage=float(trace_lines[(ident,index+1)]['trace_reference_coverage']),
                continuity_coverage=evaluation['gt_line_coverages'][index],
                artwork_fraction=float(np.mean(design['artwork'][iy,ix]>0)),via_fraction=float(np.mean(design['via'][iy,ix]>0)),
                reference_track_fraction=float(np.mean(design['valid'][iy,ix])),original_gt_points=line['points']))
        records.append(record)
        print(f'{number}/66 {ident} {record["status"]} candidates={record["candidates"]} GT={record["covered"]}/{record["gt_polylines"]} events={record["event_pixels"]}',flush=True)
    for name,data in [('per_image.csv',records),('polyline_coverage.csv',line_rows)]:
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    neg=[r for r in records if r['label']=='NO_SCRATCH'];pos=[r for r in records if r['label']=='SCRATCH']
    summary=dict(images=66,scratch_images=8,no_scratch_images=58,gt_polylines=len(line_rows),
        analyzed_images=sum(r['status']=='ANALYZED' for r in records),
        unprocessable=[r['image_id'] for r in records if r['status']!='ANALYZED'],
        no_scratch_false_images=sum(r['candidates']>0 for r in neg),no_scratch_false_candidates=sum(r['candidates'] for r in neg),
        gt_lines_covered=sum(r['covered'] for r in pos),mean_gt_coverage=float(np.mean([r['continuity_coverage'] for r in line_rows])),
        length_weighted_gt_coverage=float(np.average([r['continuity_coverage'] for r in line_rows],weights=[r['length_original_px'] for r in line_rows])),
        supported_positive_fragments=sum(r['supported_fragments'] for r in pos),unsupported_positive_fragments=sum(r['unsupported_fragments'] for r in pos),
        gt_lines_intersecting_print_exclusion=sum(r['artwork_fraction']>0 for r in line_rows),
        gt_lines_majority_print_excluded=sum(r['artwork_fraction']>=.5 for r in line_rows),
        gt_lines_majority_outside_modeled_tracks=sum(r['reference_track_fraction']<.5 for r in line_rows),
        rejection_reasons=dict(reasons),excluded_alignment_failures=11,excluded_gt_polylines=25,
        no_dust_filter=True,no_clean_board_verdict=True,
        baselines=dict(v2=load(V2/'summary.json')['arms']['filtered'],trace_first=load(FIRST/'summary.json'),trace_multitone=load(TRACE/'summary.json')))
    save_json(out/'summary.json',summary)
    changed=[str(p) for p,v in protected.items() if not p.is_file() or sha(p)!=v]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected data changed')
    # Output examples are selected after evaluation; no feedback to thresholds.
    example_ids=['IMAGE_0001','IMAGE_0060','IMAGE_0075','IMAGE_0076','IMAGE_0077']
    found=[r for r in sorted(pos,key=lambda r:-r['covered']) if r['covered']]
    false=[r for r in sorted(neg,key=lambda r:-r['candidates']) if r['candidates']]
    example_ids=list(dict.fromkeys([r['image_id'] for r in found[:2]]+[r['image_id'] for r in false[:2]]+example_ids))
    sheets=[]
    for ident in example_ids:
        path=out/'comparisons'/f'{ident}.png'
        if path.exists():sheets.append(cv2.resize(cv2.imread(str(path)),(1536,410)))
    if sheets:save_image(out/'contact_sheet.png',np.vstack(sheets))
    metrics=[]
    for title,s in [('V2',summary['baselines']['v2']),('Trace reference first',summary['baselines']['trace_first']),
                    ('Trace reference multitone',summary['baselines']['trace_multitone']),('Trace continuity',summary)]:
        metrics.append(f'| {title} | {s["mean_gt_coverage"]:.2%} | {s["length_weighted_gt_coverage"]:.2%} | {s["gt_lines_covered"]}/71 | {s["no_scratch_false_images"]}/58 | {s["no_scratch_false_candidates"]} |')
    detail=[]
    for r in pos:detail.append(f'| {r["image_id"]} | {r["filename"]} | {r["candidates"]} | {r["covered"]}/{r["gt_polylines"]} | {r["event_pixels"]} |')
    covered=[r for r in line_rows if r['continuity_coverage']>=.5]
    report=f'''# Thử nghiệm phát hiện xước dựa trên tính liên tục đường mạch

Thư mục: `{out}`.

## Kết quả

Đã đánh giá {summary['analyzed_images']}/66 ảnh; chưa xử lý được: {summary['unprocessable']}. Bản mới đạt {summary['gt_lines_covered']}/71 nét phủ ít nhất50%; có {summary['no_scratch_false_candidates']} ứng viên sai trên {summary['no_scratch_false_images']}/58 ảnh NO_SCRATCH. Kết quả chỉ là ứng viên nghi ngờ, không kết luận lỗi hay PCB sạch.

| Phiên bản | Phủ trung bình nét | Phủ trọng số chiều dài | Nét ≥50% | Ảnh sạch báo sai | Tổng ứng viên sai |
|---|---:|---:|---:|---:|---:|
{chr(10).join(metrics)}

Không đánh đổi độ phủ thấp lấy kết luận độ chính xác cao. Bản continuity chỉ nhắm nét cắt ngang/làm gián đoạn đường mạch; xước song song, trên mặt đồng rộng hoặc ngoài đường mạch có thể không tạo dấu hiệu cần thiết. Cùng71 nét được giữ trong mẫu số, không loại nét khó để tăng điểm.

| ID | Ảnh | Ứng viên | Nét ≥50% | Pixel dấu hiệu gián đoạn |
|---|---|---:|---:|---:|
{chr(10).join(detail)}

Nét đạt50%: {[(r['image_id'],r['polyline_index'],round(r['continuity_coverage'],4)) for r in covered]}.

Trên ảnh SCRATCH có {summary['supported_positive_fragments']} đoạn được GT hỗ trợ và {summary['unsupported_positive_fragments']} đoạn chưa được GT hỗ trợ (≥50% centerline trong12pixel gốc). Chỉ các ứng viên trên NO_SCRATCH được coi chắc chắn là sai trong bảng.

## Cơ chế

1. Dùng median template sạch đã tồn tại theo đúng reference bank để xác định hình học thiết kế: phân vùng bề mặt, skeleton, khoảng cách tới biên để ước lượng chiều rộng, structure tensor để ước lượng hướng và độ tin cậy. Đây là giả thuyết hình học từ ảnh, không phải bản CAD/Gerber đã xác minh.
2. Không trừ ảnh kiểm tra với ảnh sạch. Template chỉ cung cấp hình học, vùng khe/via/chữ. Tín hiệu bất thường lấy từ ảnh kiểm tra chuẩn hóa: mức sáng giữa đoạn phải lệch cùng chiều so với hai phía dọc theo mạch, trong khi hai phía có độ tương phản mạch và chiều rộng phù hợp.
3. Flank ở ±max(12,0.75w) và ±max(24,1.5w), chiều rộng tham chiếu biến đổi ≤35%, tương phản ≥max(8,4MAD nhiễu), hướng đáng tin coherence≥0.4. Ngưỡng chọn trước khi đánh giá GT. Đơn vị làpixel trên hệ PCB1536, không phải mm. Không dùng annotation trong sinh ứng viên.
4. Lấy các đường ridge dài/mảnh trong ảnh kiểm tra, ghép với bằng chứng gián đoạn cắt mạch ít nhất30°. Hough trên các điểm gián đoạn cho phép nối các crossing rời rạc (gap≤40); yêu cầu ridge thực sự giữa các điểm ≥60%, khoảng mất bằng chứng≤17. Dài≥60, rộng≤10, dài/rộng≥12 kế thừa bộ lọc hình học. Không tạo đường xước giả ở nơi chỉ có khe thiết kế.
5. Một ứng viên cần ít nhất12 mẫu hỗ trợ, ≥12% chiều dài có dấu hiệu crossing trong dung sai4pixel canonical. Khe có sẵn không có vật liệu template ở giữa nên không phải điểm mất mạch mới; via/pad/lỗ tròn bình thường của template bị loại. Không xây dựng bộ lọc bụi và không học nhãn bụi.

## Chữ, logo và ký hiệu in

Trên reference đã quan sát, loại cả bounding box chữ L298N (460,685)-(1120,900), OUT hai bên và ký hiệu nguồn phía dưới, cộng biên8pixel. Loại toàn bộ vùng che khuất thay vì cố suy đoán đường đồng bên dưới. Các vùng nét sáng nhỏ gọn khác trong template được loại bảo thủ như giả thuyết in/logo, không phải OCR hoặc nhận dạng logo được xác minh. Không bảo đảm phân biệt mọi logo chưa thấy hoặc chữ tối. Chi tiết các box tự tìm có trong `models/*.json` và mask PNG.

Đánh đổi đo được: {summary['gt_lines_intersecting_print_exclusion']}/71 nét chạm vùng loại chữ; {summary['gt_lines_majority_print_excluded']}/71 nét bị vùng đó che ≥50%. Có {summary['gt_lines_majority_outside_modeled_tracks']}/71 nét nằm ngoài vùng mạch mô hình hóa ≥50%. Không xem vùng che là đã kiểm tra sạch. Đây là hạn chế cần giữ rõ khi so với nhánh không loại chữ.

## Đánh giá, kiểm tra và giới hạn

77 ảnh và annotation đã audit trước chạy, không sửa. Đúng66 ID alignment thành công của V2:8SCRATCH,58NO_SCRATCH,71polyline; tái sử dụng đúng H đã xác nhận để phép so sánh không bị đổi alignment.11ảnh lỗi alignment và25nét tương ứng không được tính sạch. Dung sai12pixel camera gốc, định nghĩa phủ giống V2.8ảnhSCRATCH không phải8PCB vật lý độc lập; nhiều ảnh GROUP_A cùngPCB. Đây là đánh giá phát triển lặp lại, chưa phải test độc lập.

5 kiểm tra tổng hợp: mạch nguyên vẹn, nét cắt ngang, chữ che mạch, via bình thường và khe thiết kế có sẵn. Kiểm tra tổng hợp xác minh cơ chế, không chứng minh hiệu quả trên ảnh thật. Các mask mô hình và ảnh dấu hiệu gián đoạn được lưu để kiểm tra việc loại nhầm.

Các lỗi có khả năng còn lại: nét rất mờ không làm gián đoạn profile; xước chạy dọc bị chủ ý loại bởi góc; reflection hẹp hoặc sai số alignment có thể tạo gián đoạn giả; graph giao nhau/đường cong làm hướng và chiều rộng thiếu tin cậy. Via detector từ template có thể nhầm cấu trúc tròn khác và loại nhầm vùng thật. Chữ che mạch tạo vùng không kiểm tra được, không phải đã chứng minh mạch liên tục ở bên dưới.

Ảnh `comparisons/` gồm4panel: giả thuyết mạch xanh, chữ cam/via vàng; dấu hiệu gián đoạn tím; GT xanh/dự đoán đỏ; ứng viên bị loại xanh dương. `contact_sheet.png` tập hợp ảnhSCRATCH và ảnh sạch nhiều ứng viên sai. `per_image.csv`, `polyline_coverage.csv`, `decisions/` cho số liệu/lý do từng mẫu.

SHA-256 sau chạy: {len(protected)} file bảo vệ không thay đổi, gồm ảnh, annotation, thuật toán cũ, checkpoint, camera/GUI và các kết quả baseline. Không huấn luyện, không tích hợp GUI.

## File mới và chạy lại

- `src/pcb_scratch_trace_continuity.py`: mô hình hình học, bằng chứng gián đoạn và lọc ứng viên.
- `src/evaluate_pcb_scratch_trace_continuity.py`: đánh giá66ảnh, ảnh minh họa và báo cáo.
- `src/test_pcb_scratch_trace_continuity.py`:5kiểm tra điều khiển.

```powershell
python src/evaluate_pcb_scratch_trace_continuity.py
```

Mỗi lượt tạo thư mục mới. Không tự thay thế V2 hoặc nhánh tham chiếu đường mạch. Cần xem cả độ phủ và falsepositive trước khi quyết định phát triển tiếp.
'''
    with (out/'BAO_CAO_LIEN_TUC_DUONG_MACH.md').open('x',encoding='utf-8') as f:f.write(report)
    print(json.dumps(dict(output=str(out),summary=summary),indent=2),flush=True)


if __name__=='__main__':main()
