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

from pcb_scratch_trace_continuity_unknown import ContinuityConfig,build_design_reference,detect_trace_interruptions
from evaluate_pcb_scratch_opencv import ROOT,DATASET,audit,read_csv,sha,save_json,save_image,evaluate_localization,sample_line

BASE=ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
V2=ROOT/'results/scratch_object_filter_v2_20261110_231941_228697_722a205f'
TRACE=ROOT/'results/scratch_trace_reference_multitone_20261111_003555_907551_2fdf5e76'
FIRST=ROOT/'results/scratch_trace_reference_20261111_002108_887265_b7671ef6'
PREVIOUS=ROOT/'results/scratch_trace_continuity_20261111_070926_613961_44947691'
MASTER=ROOT/'results/scratch_opencv_experiment_20261110_183003_096446_daf95ca1/protected_inputs.json'


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def evaluate_visible(result,entry,original_shape,unknown):
    evaluation=evaluate_localization(result,entry,original_shape,12.)
    if not entry['polylines']:return evaluation
    H=result['homography']
    predicted=cv2.warpPerspective(result['accepted_mask'],np.linalg.inv(H),
        (original_shape[1],original_shape[0]),flags=cv2.INTER_NEAREST)
    distance=cv2.distanceTransform((predicted==0).astype(np.uint8),cv2.DIST_L2,3)
    coverage=[]
    for line in entry['polylines']:
        original=sample_line(line['points']);xy=cv2.perspectiveTransform(original[None],H)[0]
        ix=np.clip(np.rint(xy[:,0]).astype(int),0,1535);iy=np.clip(np.rint(xy[:,1]).astype(int),0,1535)
        pixels=np.rint(original).astype(int)
        detected=(distance[pixels[:,1],pixels[:,0]]<=12.)&(~unknown[iy,ix])
        coverage.append(float(detected.mean()))
    evaluation.update(gt_line_coverages=coverage,detected_gt_polylines=sum(v>=.5 for v in coverage),
        unknown_gt_points_cannot_receive_detection_credit=True)
    return evaluation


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
    for title,panel in zip(['TRACKS; UNKNOWN ORANGE; VIA YELLOW','TRANSVERSE INTERRUPTION EVIDENCE','MANUAL GT GREEN / CANDIDATES RED','REJECTED CANDIDATES BLUE'],panels):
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
    for directory in [V2,TRACE,FIRST,PREVIOUS]:protected.update({p:sha(p) for p in directory.rglob('*') if p.is_file()})
    selected=read_csv(V2/'per_image.csv');base_rows={r['image_id']:r for r in read_csv(BASE/'per_image.csv')}
    if len(selected)!=66 or Counter(r['label'] for r in selected)!={'SCRATCH':8,'NO_SCRATCH':58}:raise ValueError('Scope differs')
    if any(base_rows[r['image_id']]['status']!='INSPECTED' for r in selected):raise ValueError('Alignment failure included')
    out=ROOT/'results'/f'scratch_trace_continuity_unknown_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False)
    for name in ['models','frames','predictions','decisions','comparisons','code_snapshot']:(out/name).mkdir()
    for p in (ROOT/'src').glob('*.py'):shutil.copy2(p,out/'code_snapshot'/p.name)
    config=ContinuityConfig()
    save_json(out/'config.json',dict(parameters=asdict(config),scope=str(V2),design_templates=str(BASE),
        alignment='same frozen verified H as V2 and trace branches; no new matching or threshold changes',
        geometry_from_clean_templates=True,query_minus_clean_subtraction=False,no_dust_classifier=True,
        artwork_policy='explicit UNKNOWN; compatible visible ends never determine hidden-track state; keep visible candidate fragments',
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
            for key in ['material','skeleton','artwork','via','valid','unknown']:
                save_image(out/'models'/f'{refid}_{key}.png',design[key].astype(np.uint8)*255)
            save_image(out/'models'/f'{refid}_track_width.png',np.clip(design['width'],0,255).astype(np.uint8))
        save_image(out/'models'/f'{refid}_observation_state.png',designs[refid]['observation_state']) if not (out/'models'/f'{refid}_observation_state.png').exists() else None
        design=designs[refid];cached=load(V2/'predictions'/f'{ident}.json');H=np.asarray(cached['homography'])
        original=cv2.imread(row['source_path'],0);image=cv2.warpPerspective(original,H,(1536,1536),borderValue=255)
        record=dict(image_id=ident,filename=Path(row['source_path']).name,label=row['label'],source_path=row['source_path'],
            status='UNPROCESSABLE',error='',reference_id=refid,candidates=0,covered=0,gt_polylines=len(entries[ident]['polylines']),
            supported_fragments=0,unsupported_fragments=0,event_pixels=0,generated_candidates=0,unknown_pixels=0,unknown_compatible_visible_context_pixels=0,visible_flank_search_pixels=0,unknown_prediction_pixels=0,accepted_parent_candidates=0)
        try:
            result=detect_trace_interruptions(image,H,design,config)
            evaluation=evaluate_visible(result,entries[ident],original.shape,design['unknown'])
            record.update(status='ANALYZED',candidates=len(result['detections']),covered=evaluation['detected_gt_polylines'],
                supported_fragments=evaluation['matched_predictions'],unsupported_fragments=evaluation['unsupported_predictions'],
                event_pixels=int(result['events']['event_mask'].sum()),generated_candidates=len(result['decisions']),unknown_pixels=int(design['unknown'].sum()),
                unknown_compatible_visible_context_pixels=int(np.sum(result['events']['unknown_context']==1)),
                visible_flank_search_pixels=int(np.sum(result['events']['visible_flank_search']&design['valid'])),
                unknown_prediction_pixels=int(np.sum(result['accepted_mask'][design['unknown']]>0)),
                accepted_parent_candidates=len({d['parent_candidate_id'] for d in result['detections']}))
            for d in result['decisions']:reasons.update(d['reasons'])
            save_json(out/'decisions'/f'{ident}.json',result['decisions'])
            save_image(out/'frames'/f'{ident}_aligned.png',image)
            save_image(out/'frames'/f'{ident}_events.png',result['events']['event_mask'].astype(np.uint8)*255)
            save_image(out/'frames'/f'{ident}_accepted.png',result['accepted_mask']*255)
            save_image(out/'frames'/f'{ident}_unknown_context.png',result['events']['unknown_context'])
            save_image(out/'frames'/f'{ident}_visible_flank_search.png',result['events']['visible_flank_search'].astype('uint8')*255)
            if record['unknown_prediction_pixels']:raise RuntimeError('Hidden pixels incorrectly predicted')
            visualize(image,design,result,entries[ident],out/'comparisons'/f'{ident}.png')
        except Exception as exc:
            record['error']=str(exc);result=dict(detections=[])
            evaluation=dict(gt_line_coverages=[0.]*record['gt_polylines'])
        save_json(out/'predictions'/f'{ident}.json',dict(source_path=row['source_path'],homography=H.tolist(),status=record['status'],
            error=record['error'],detections=result['detections'],evaluation=evaluation,scratch_verdict=None,
            unknown_context_map=str(out/'frames'/f'{ident}_unknown_context.png'),unknown_verdict=None))
        for index,line in enumerate(entries[ident]['polylines']):
            points=sample_line(line['points']);xy=cv2.perspectiveTransform(points[None],H)[0]
            ix=np.clip(np.rint(xy[:,0]).astype(int),0,1535);iy=np.clip(np.rint(xy[:,1]).astype(int),0,1535)
            line_rows.append(dict(image_id=ident,polyline_index=index+1,
                length_original_px=float(np.linalg.norm(np.diff(np.asarray(line['points']),axis=0),axis=1).sum()),
                v2_coverage=cached['evaluations'][2]['gt_line_coverages'][index],
                trace_reference_coverage=float(trace_lines[(ident,index+1)]['trace_reference_coverage']),
                continuity_coverage=evaluation['gt_line_coverages'][index],
                unknown_fraction=float(np.mean(design['unknown'][iy,ix]>0)),via_fraction=float(np.mean(design['via'][iy,ix]>0)),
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
        gt_lines_intersecting_print_exclusion=sum(r['unknown_fraction']>0 for r in line_rows),
        gt_lines_majority_print_excluded=sum(r['unknown_fraction']>=.5 for r in line_rows),
        gt_lines_majority_outside_modeled_tracks=sum(r['reference_track_fraction']<.5 for r in line_rows),
        rejection_reasons=dict(reasons),excluded_alignment_failures=11,excluded_gt_polylines=25,
        no_dust_filter=True,no_clean_board_verdict=True,
        baselines=dict(v2=load(V2/'summary.json')['arms']['filtered'],trace_first=load(FIRST/'summary.json'),trace_multitone=load(TRACE/'summary.json')))
    summary['baselines']['previous_continuity']=load(PREVIOUS/'summary.json')
    summary['unknown_prediction_pixels']=sum(r['unknown_prediction_pixels'] for r in records)
    summary['accepted_parent_candidates']=sum(r['accepted_parent_candidates'] for r in records)
    summary['unknown_compatible_visible_context_pixels']=sum(r['unknown_compatible_visible_context_pixels'] for r in records)
    summary['visible_flank_search_pixels']=sum(r['visible_flank_search_pixels'] for r in records)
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
    for title,s in [('V2',summary['baselines']['v2']),('Continuity previous',summary['baselines']['previous_continuity']),('Continuity UNKNOWN',summary)]:
        metrics.append(f'| {title} | {s["mean_gt_coverage"]:.2%} | {s["length_weighted_gt_coverage"]:.2%} | {s["gt_lines_covered"]}/71 | {s["no_scratch_false_images"]}/58 | {s["no_scratch_false_candidates"]} |')
    detail=[]
    for r in pos:detail.append(f'| {r["image_id"]} | {r["filename"]} | {r["candidates"]} | {r["covered"]}/{r["gt_polylines"]} | {r["visible_flank_search_pixels"]} |')
    text=f'''# Liên tục đường mạch với vùng UNKNOWN

Thư mục kết quả: `{out}`.

## Kết quả định lượng

Chạy {summary['analyzed_images']}/66 ảnh: 8 SCRATCH, 58 NO_SCRATCH, 71 polyline. Không xử lý được: {summary['unprocessable']}. Không xem ảnh không xử lý được là sạch.

| Phiên bản | Phủ trung bình nét | Phủ trọng số chiều dài | Nét ≥50% | Ảnh sạch báo sai | Ứng viên sai |
|---|---:|---:|---:|---:|---:|
{chr(10).join(metrics)}

Giữ nguyên mẫu số71, kể cả phần annotation trong UNKNOWN. Không dự đoán hay tính độ phủ vùng bị chữ che. Dung sai12pixel ảnh camera gốc, cùng hàm đánh giá V2. Chỉ số ứng viên tính theo các đoạn nhìn thấy thực sự xuất ra; đoạn bị ngắt bởi UNKNOWN có thể thành nhiều fragment. Tổng parent được giữ trên66ảnh: {summary['accepted_parent_candidates']}. Trên SCRATCH: {summary['supported_positive_fragments']} fragment được GT hỗ trợ, {summary['unsupported_positive_fragments']} fragment chưa được hỗ trợ; không tự gán nhãn vật lý cho các fragment này.

| ID | Ảnh | Fragment ứng viên | Nét đạt50% | Pixel nhìn thấy tìm lại flank |
|---|---|---:|---:|---:|
{chr(10).join(detail)}

## Thay đổi cơ chế

- Giữ nguyên hàm dựng hình học của bản cũ: phân vùng, skeleton, tensor hướng, width distance-transform, via và khe thiết kế. Bộ tham số cũ không bị nới. Các array hình học được đối chiếu trong kiểm tra điều khiển.
- Artwork giữ trong trạng thái2=UNKNOWN, không bị biến thành vùng sạch hoặc xước. 0=OTHER/UNMODELED,1=VISIBLE_MODELED_TRACK,3=NORMAL_VIA_PAD_HOLE. Các box chữ đã có chỉ là vị trí in của thiết kế này; không thêm OCR hoặc tự khẳng định mọi logo đều được nhận dạng.
- Nếu flank dự kiến rơi vào UNKNOWN, tìm tiếp dọc theo hướng mạch ở bước8pixel, tối đa320pixel, chỉ đến đoạn nhìn thấy có vật liệu, width sai khác≤35% và hướng tương hợp trong20°. Sau khi ra khỏi UNKNOWN chỉ tìm tiếp tối đa60pixel để vượt vùng sát biên thiếu ổn định; không tự tìm băng qua khe thiết kế bình thường. 320pixel là giới hạn thí nghiệm đủ bao vùng L298N cao khoảng215pixel cùng flank/margin, không phải threshold tối ưu theo GT.
- So hai phía nhìn thấy về profile mạch và mức sáng tương hợp. Dù tìm được hai phía phù hợp, phần bên trong chữ vẫn UNKNOWN; không suy ra mạch ẩn tốt hoặc đứt. Map context phân biệt UNKNOWN_WITH_COMPATIBLE_VISIBLE_ENDS với UNKNOWN_WITHOUT_CONFIRMED_VISIBLE_PAIR, cả hai đều không có kết luận phần ẩn.
- Chỉ pixel mạch nhìn thấy có dấu hiệu gián đoạn cùng chiều so hai phía, đủ tương phản và có góc cắt mạch≥30° mới tạo bằng chứng xước. Không lấy nét chữ làm ridge. Không tạo bộ lọc bụi.
- Không loại cả ứng viên chỉ vì chạm UNKNOWN. Chấm bằng chứng trên phần nhìn thấy, xuất các fragment nhìn thấy dài≥17pixel. Đường đề xuất có tối thiểu60pixel bằng chứng hình học nhìn thấy, giữ các giới hạn dài/rộng/ridge và mức support cũ. Hough có thể nối các neo cách nhau tối đa320pixel nhưng phần UNKNOWN không đóng góp ridge/support/độ phủ. Khe trống nhìn thấy vẫn phải thỏa giới hạn mất bằng chứng17pixel.
- Tất cả mask dự đoán bị cắt tại UNKNOWN và via, không vẽ đường kết luận xuyên chữ. Không tiếp tục tới kết luận PCB sạch.

## UNKNOWN và độ phủ

{summary['gt_lines_intersecting_print_exclusion']}/71 nét GT chạm vùng UNKNOWN; {summary['gt_lines_majority_print_excluded']}/71 nét có ít nhất50% chiều dài trong UNKNOWN. Đây là phần chưa đủ thông tin, không phải false negative vật lý đã được chứng minh. Tuy vậy mẫu số71 và điểm0 cho phần không phát hiện vẫn được giữ để so sánh công bằng. Có {summary['gt_lines_majority_outside_modeled_tracks']}/71 nét có phần lớn chiều dài ngoài vùng mạch nhìn thấy được mô hình hóa.

Pixel được dự đoán trong UNKNOWN: **{summary['unknown_prediction_pixels']}**. Tổng pixel UNKNOWN có cặp context nhìn thấy tương hợp qua66ảnh: {summary['unknown_compatible_visible_context_pixels']}; đây là lượt quan sát pixel theo ảnh, không phải số mạch vật lý hoặc kết luận tính liên tục bị che. Tổng pixel nhìn thấy có flank được tìm lại: {summary['visible_flank_search_pixels']}.

## Dữ liệu, kiểm tra và bảo toàn

Audit77ảnh/annotation đầy đủ trước chạy. Dùng đúng66ID alignment thành công và cùng H đã xác nhận của V2; không chạy lại hoặc nới SIFT.11ảnh alignment thất bại,25polyline của chúng không được tính sạch. 8ảnhSCRATCH có các ảnh cùng PCB GROUP_A, không phải8PCB độc lập. Đây là tập phát triển đã đánh giá lặp, chưa phải kiểm thử tổng quát hóa độc lập.

9 kiểm tra điều khiển gồm: mạch nguyên vẹn, xước cắt ngang, chữ che mạch, via, khe thiết kế, hình học giống bản cũ, UNKNOWN được giữ và không dự đoán, tách visible fragment, tìm flank phía sau chữ. Không tạo annotation giả cho dữ liệu thật.

Kiểm tra SHA-256 sau chạy: {len(protected)}file bảo vệ, không thay đổi. Không sửa ảnh gốc, annotation, dataset, V2, các bản cũ, MobileNet hoặc GUI. Mọi file nguồn mới và output được lưu riêng.

## File và ảnh minh họa

- `src/pcb_scratch_trace_continuity_unknown.py`: trạng tháiUNKNOWN, tìm flank nhìn thấy và outputfragment.
- `src/evaluate_pcb_scratch_trace_continuity_unknown.py`: đánh giá và báo cáo.
- `src/test_pcb_scratch_trace_continuity_unknown.py`: kiểm tra điều khiển.
- `models/`: maskUNKNOWN, observation_state, hình học và metadata.
- `frames/`: ảnh căn chỉnh, sự kiện, mask dự đoán, unknown_context và vùng tìm lại flank.
- `predictions/`, `decisions/`, `per_image.csv`, `polyline_coverage.csv`: kết quả và lý do chi tiết.
- `comparisons/`, `contact_sheet.png`: mạch xanh, UNKNOWNcam, via vàng; event tím; GTxanh/ứng viên đỏ; đoạn bị loại xanh dương. UNKNOWN không được đánh dấu là vùng sạch.

```powershell
python src/evaluate_pcb_scratch_trace_continuity_unknown.py
```

Mỗi lượt tạo thư mục mới. Chưa tích hợp GUI. Cần đọc đồng thời độ phủ, falsepositive và vùng UNKNOWN; không coi giảm báo nhầm do không quan sát được là cải thiện khả năng phát hiện.
'''
    with (out/'BAO_CAO_CONTINUITY_UNKNOWN.md').open('x',encoding='utf-8') as f:f.write(text)
    print(json.dumps(dict(output=str(out),summary=summary),indent=2),flush=True)


if __name__=='__main__':main()
