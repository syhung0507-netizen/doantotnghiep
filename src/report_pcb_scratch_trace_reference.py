"""Read-only comparison and illustration export for trace-reference experiments."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_pcb_scratch_opencv import ROOT, read_csv, sha, save_json, save_image

FIRST=ROOT/'results/scratch_trace_reference_20261111_002108_887265_b7671ef6'
MASTER=ROOT/'results/scratch_opencv_experiment_20261110_183003_096446_daf95ca1/protected_inputs.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result',type=Path)
    args=parser.parse_args();out=args.result.resolve();summary=load(out/'summary.json')
    baseline=Path(load(out/'config.json')['baseline']);v2=summary['previous_v2'];first=load(FIRST/'summary.json')
    records=read_csv(out/'per_image.csv');lines=read_csv(out/'polyline_coverage.csv')
    byid={r['image_id']:r for r in records}
    illustration=out/'illustrations';illustration.mkdir(exist_ok=False)
    cases=[]

    def case(ident,points,caption,name):
        pred=load(out/'predictions'/f'{ident}.json')
        H=np.asarray(pred['homography']);size=2304
        mapped=cv2.perspectiveTransform(np.float32(points)[None],H)[0]
        margin=90
        x0=max(0,int(mapped[:,0].min())-margin);y0=max(0,int(mapped[:,1].min())-margin)
        x1=min(size,int(mapped[:,0].max())+margin);y1=min(size,int(mapped[:,1].max())+margin)
        if x1<=x0 or y1<=y0:return None
        image=cv2.imread(str(out/'frames'/f'{ident}_aligned.png'))
        gt=image.copy();new=image.copy();old=image.copy()
        # Green manual polyline, red current candidates, blue V2 candidates.
        if name.startswith(('true','geometry','miss')):
            cv2.polylines(gt,[np.rint(mapped).astype(np.int32)],False,(0,220,0),4)
        for d in pred['detections']:
            cv2.polylines(new,[np.rint(d['polyline_canonical']).astype(np.int32)],False,(0,0,255),3)
        cached=load(baseline/'predictions'/f'{ident}.json')
        for d in cached['filtered']:
            if 'polyline_original' not in d:continue
            xy=cv2.perspectiveTransform(np.float32(d['polyline_original'])[None],H)[0]
            cv2.polylines(old,[np.rint(xy).astype(np.int32)],False,(255,120,0),3)
        panels=[]
        for title,im in zip(['QUERY + GT GREEN','V2 BLUE','TRACE REFERENCE RED'],[gt,old,new]):
            crop=im[y0:y1,x0:x1];h,w=crop.shape[:2];scale=min(490/w,390/h)
            resized=cv2.resize(crop,(max(1,round(w*scale)),max(1,round(h*scale))))
            tile=np.full((475,510,3),240,np.uint8)
            tile[70:70+resized.shape[0],10:10+resized.shape[1]]=resized
            cv2.putText(tile,title,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
            cv2.putText(tile,ident+' '+caption,(10,45),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,0,0),1)
            panels.append(tile)
        result=np.hstack(panels);save_image(illustration/f'{name}.png',result)
        center=np.mean(np.asarray(points),axis=0)
        cases.append(dict(case=name,image_id=ident,filename=byid[ident]['filename'],source_path=byid[ident]['source_path'],
            original_center_x=float(center[0]),original_center_y=float(center[1]),analysis_bbox=[x0,y0,x1,y1],caption=caption))
        return result

    true_panels=[]
    covered=sorted([r for r in lines if float(r['trace_reference_coverage'])>=.5],key=lambda r:-float(r['trace_reference_coverage']))
    for k,r in enumerate(covered[:6],1):
        caption=f'GT#{r["polyline_index"]} coverage={float(r["trace_reference_coverage"]):.0%}'
        true_panels.append(case(r['image_id'],json.loads(r['original_gt_points']),caption,f'true_{k}'))
    if true_panels:save_image(illustration/'true_examples.png',np.vstack(true_panels))
    false_panels=[]
    for k,ident in enumerate(['IMAGE_0001','IMAGE_0011','IMAGE_0023','IMAGE_0038','IMAGE_0045','IMAGE_0060'],1):
        if ident not in byid:continue
        detections=load(out/'predictions'/f'{ident}.json')['detections']
        if not detections:continue
        # Two examples from a clean frame: long and median-length evidence.
        ordered=sorted(detections,key=lambda d:-d['length_analysis_px'])
        chosen=ordered[len(ordered)//2] if k%2==0 else ordered[0]
        false_panels.append(case(ident,chosen['polyline_original'],chosen['candidate_id']+' FALSE',f'false_{k}'))
    if false_panels:save_image(illustration/'false_examples.png',np.vstack(false_panels))
    for ident,index in [('IMAGE_0075',10),('IMAGE_0077',2),('IMAGE_0076',4),('IMAGE_0076',9)]:
        row=next(r for r in lines if r['image_id']==ident and int(r['polyline_index'])==index)
        case(ident,json.loads(row['original_gt_points']),f'GT#{index} coverage={float(row["trace_reference_coverage"]):.0%}',f'geometry_{ident}_{index}')
    with (illustration/'cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    checks={}
    master=load(MASTER)
    changed=[name for name,value in master.items() if not Path(name).is_file() or sha(Path(name))!=value]
    checks.update(master_files_checked=len(master),changed=changed)
    snapshot_differences=[]
    for p in (out/'code_snapshot').glob('*.py'):
        if sha(p)!=sha(ROOT/'src'/p.name):snapshot_differences.append(p.name)
    checks['current_source_differs_from_snapshot']=snapshot_differences
    # First prototype must remain reproducible too.
    checks['first_prototype_source_changes']=[p.name for p in (FIRST/'code_snapshot').glob('*.py') if sha(p)!=sha(ROOT/'src'/p.name)]
    save_json(out/'preservation_verification.json',checks)
    if changed or snapshot_differences or checks['first_prototype_source_changes']:
        raise RuntimeError('Integrity verification failed; no report declaring success emitted')
    result_table=[]
    for title,s in [('V2 (object filter)',v2),('Trace reference - luot dau',first),('Trace reference - multitone',summary)]:
        result_table.append(f'| {title} | {s["mean_gt_coverage"]:.2%} | {s["length_weighted_gt_coverage"]:.2%} | {s["gt_lines_covered"]}/71 | {s["no_scratch_false_images"]}/58 | {s["no_scratch_false_candidates"]} |')
    image_table=[]
    for r in records:
        if r['label']=='SCRATCH':
            image_table.append(f'| {r["image_id"]} | {r["filename"]} | {r["v2_covered"]}/{r["gt_polylines"]} | {r["covered"]}/{r["gt_polylines"]} | {r["candidates"]} | {float(r["reference_context_fraction"]):.1%} |')
    gt_table=[]
    for r in covered:
        gt_table.append(f'| {r["image_id"]} | {r["polyline_index"]} | {float(r["v2_coverage"]):.2%} | {float(r["trace_reference_coverage"]):.2%} | {float(r["reliable_reference_fraction"]):.1%} |')
    losses=[f'{r["image_id"]} GT#{r["polyline_index"]}: V2 {float(r["v2_coverage"]):.2%}, mới {float(r["trace_reference_coverage"]):.2%}' for r in lines if float(r['v2_coverage'])>=.5 and float(r['trace_reference_coverage'])<.5]
    report=f'''# Thử nghiệm phát hiện xước lấy đường mạch làm tham chiếu

## Kết luận

Đã chạy đủ 66 ảnh của cùng phạm vi V2, không dùng ảnh PCB sạch để trừ ảnh. Bản multitone đạt {summary['gt_lines_covered']}/71 nét phủ ít nhất 50%, nhưng có {summary['no_scratch_false_candidates']} ứng viên sai trên {summary['no_scratch_false_images']}/58 ảnh NO_SCRATCH. Chưa phù hợp để tích hợp GUI hoặc thay thế V2. Không kết luận PCB sạch từ việc không có ứng viên.

Thư mục kết quả: `{out}`.

## Dữ liệu và phương pháp

Audit dataset 77 ảnh, 11 SCRATCH/66 NO_SCRATCH và annotation trước dự đoán. Chỉ đánh giá 66 ảnh đã alignment thành công: 8 SCRATCH/58 NO_SCRATCH, 71 polyline. Giữ nguyên ma trận homography của V2, không chạy lại SIFT hay nới ngưỡng. Phân tích ảnh gốc warp trực tiếp sang 2304×2304. Mười một ảnh alignment thất bại và 25 polyline của chúng nằm ngoài phạm vi, không được tính NO_SCRATCH.

Chỉ giải mã ảnh kiểm tra. Không tải PCB sạch, không trừ ảnh sạch và không gọi bộ so sánh ảnh tham chiếu. Hai bản mới dùng cấu trúc sáng rộng, cạnh dài và hình học kéo dài để tạo giả thuyết đường mạch. Context gồm bề mặt và lân cận 32 pixel trên hệ PCB1536. Profile median/MAD theo khoảng cách tới biên và hướng pháp tuyến mô tả cấu trúc bình thường từ chính ảnh. Bản multitone tách mức sáng của chữ/vùng sáng rộng và loại nền ngoài PCB khỏi phép ước lượng trường sáng. Không sử dụng annotation để sinh score hay chọn tham số từng ảnh.

Không có bộ lọc bụi, không cấm điểm gần hoặc cắt đường mạch, không áp structure mask loại bỏ bề mặt. Chỉ chọn ứng viên dài ≥60, rộng ≤10, dài/rộng ≥12 (đơn vị PCB1536); nối khoảng đứt ngắn và kiểm tra bằng chứng tương phản. Những ngưỡng hình học có sẵn được giữ; profile ít nhất128 mẫu, dải3 MAD và nhiễu4 MAD. Xem `config.json`, `models/` và tài liệu `docs/pcb_scratch_trace_reference.md` để tái lập. Chưa có hiệu chuẩn kích thước vật lý hoặc xác nhận tham số trên tập độc lập.

## So sánh định lượng

V2 được đối chiếu là `scratch_object_filter_v2_20261110_231941_228697_722a205f`, nhánh `filtered`, không phải nhánh thử trừ ảnh sạch.

| Phiên bản | Phủ trung bình nét | Phủ trọng số chiều dài | Nét ≥50% | Ảnh NO_SCRATCH báo sai | Ứng viên sai NO_SCRATCH |
|---|---:|---:|---:|---:|---:|
{chr(10).join(result_table)}

Lấy mẫu annotation trong tọa độ camera gốc; dung sai12 pixel gốc, cùng định nghĩa V2. Một nét đạt khi ít nhất50% điểm nằm gần mask dự đoán. Số ứng viên không tương đương số vết xước vật lý: một nét có thể bị tách nhiều đoạn.

So V2, {summary['gt_lines_coverage_improved_vs_v2']} nét tăng phủ, {summary['gt_lines_coverage_decreased_vs_v2']} nét giảm phủ; {summary['former_covered_lines_lost']} nét vốn đạt50% bị mất. Có {summary['gt_lines_with_less_than_half_reliable_context']}/71 nét nằm trong vùng tham chiếu tin cậy dưới50% chiều dài. Trạng thái xử lý: {summary['analyzed_images']}/66 tạo được tham chiếu; không xử lý được: {summary['uninspectable_scratch'] + summary['uninspectable_no_scratch']}.

Trên ảnh SCRATCH: {summary['supported_positive_fragments']} đoạn dự đoán có ≥50% centerline được annotation hỗ trợ; {summary['unsupported_positive_fragments']} đoạn chưa được hỗ trợ theo tiêu chí này. Chỉ ứng viên trên NO_SCRATCH mới được tính chắc chắn là sai trong bảng chính.

### Từng ảnh SCRATCH

| ID | Ảnh gốc | V2 nét đạt | Bản mới nét đạt | Ứng viên mới | Context tin cậy / PCB ROI |
|---|---|---:|---:|---:|---:|
{chr(10).join(image_table)}

### Các nét đạt50% của bản multitone

| ID | Polyline | Phủ V2 | Phủ mới | Nét trong context tin cậy |
|---|---:|---:|---:|---:|
{chr(10).join(gt_table)}

Các nét V2 đạt nhưng bản mới không đạt: {'; '.join(losses) or 'không có'}.

## Quan sát hình ảnh và nguyên nhân lỗi

- `illustrations/true_examples.png`: các nét phủ tốt nhất, có ảnh gốc phóng vùng, GT xanh, V2 xanh dương và bản mới đỏ. Đây là ví dụ cục bộ, không chứng minh phát hiện đầy đủ toàn bộ vết xước.
- `illustrations/false_examples.png`: ứng viên trên ảnh NO_SCRATCH; tên file, tọa độ tâm camera và bbox phóng vùng ở `illustrations/cases.csv`. Ứng viên dài trên nét chữ, đường mạch hẹp/biên và halo cho thấy hình học đường dài một mình không đủ phân biệt xước.
- `comparisons/IMAGE_0001.png` cho thấy L298N vẫn tạo nét đỏ ở cạnh chữ; một số đường mạch hẹp bên dưới chữ và cạnh pad/viền lỗ cũng bị báo. Tách vật liệu sáng rộng không giải quyết hết: nét chữ mảnh hoặc ranh giới sáng nhỏ không đủ diện tích/span để được mô hình hóa thành mức sáng riêng, trong khi lại đủ dài để qua bộ lọc đường.
- Bề mặt đường mạch, pad, chữ và ánh sáng phản xạ không tuân theo một profile median/MAD toàn cục. Chuẩn hóa theo vùng không giải thích hết halo phụ thuộc vị trí, hướng và độ bóng. Sai số phân vùng biên có thể tạo ridge giả.
- Nét xước sát/song song biên có thể bị profile bình thường hấp thụ, còn nét cắt nhiều vật liệu bị chia đoạn bởi context không tin cậy. Hai vùng không có cùng profile có thể làm tín hiệu đứt quá mức. Nét rất mờ bị dải MAD và nhiễu loại; không nới đồng loạt ngưỡng để đạt số lượng.
- `geometry_IMAGE_0075_10.png`, `geometry_IMAGE_0077_2.png`, `geometry_IMAGE_0076_4.png`, `geometry_IMAGE_0076_9.png`: ví dụ theo annotation để xem nét dọc sát đường mạch và nét cắt các nhánh. Hướng song song/nằm trên/cắt ngang không bị cấm trong mã; khả năng trên ảnh thật phải đọc đúng độ phủ, không suy từ kiểm tra tổng hợp.

## Kiểm tra và bảo toàn

7 kiểm tra điều khiển của bản multitone đã qua: sáng trên/sát/cắt đường mạch, tối trên đường mạch, bề mặt+lân cận, halo lặp lại, chữ trắng rộng, ảnh không đủ tham chiếu, tọa độ inverse homography. Kiểm tra tổng hợp chỉ xác minh cơ chế, không thay kết quả thực tế.

`integrity_check.json` của lượt chạy đối chiếu dữ liệu và V2. `preservation_verification.json` xác minh lại {len(master)} file bảo vệ gốc bằng SHA-256, không file nào thay đổi; code đang chạy khớp code snapshot và code prototype đầu không bị sửa. Không sửa ảnh, annotation, MobileNet, dataset hoặc GUI. Không huấn luyện.

8 ảnh SCRATCH không phải8 PCB độc lập: IMAGE_0067/68/70/71/72 thuộc cùng GROUP_A ở nhiều lần chụp. Không dùng kết quả này như đánh giá tổng quát hóa trên8 PCB độc lập. Không tự gán nhóm vật lý cho nguồn còn chưa xác minh.

## File mới và cách chạy

- `src/pcb_scratch_trace_reference.py`, `src/evaluate_pcb_scratch_trace_reference.py`: prototype đầu và đầu ra riêng.
- `src/pcb_scratch_trace_reference_multitone.py`, `src/evaluate_pcb_scratch_trace_reference_multitone.py`: bản tách vật liệu sáng rộng, đầu ra riêng.
- `src/test_pcb_scratch_trace_reference.py`, `src/test_pcb_scratch_trace_reference_multitone.py`: kiểm tra điều khiển.
- `src/report_pcb_scratch_trace_reference.py`: tạo báo cáo/ảnh ví dụ từ kết quả đã có, đọc dữ liệu gốc.
- `docs/pcb_scratch_trace_reference.md`: phương pháp, tham số và giới hạn.

```powershell
python src/evaluate_pcb_scratch_trace_reference_multitone.py
```

Lệnh luôn tạo thư mục mới. Báo cáo này, CSV từng ảnh/nét và ảnh minh họa được tạo từ lần chạy hiện tại. Không tự chọn hoặc thay thế thuật toán đang dùng.

## Đề xuất

Giữ nhánh này ở mức thử nghiệm. Ưu tiên cải thiện tính đúng của mô hình vật liệu và profile biên trong từng đoạn đường mạch, đánh giá riêng chữ trắng/pad/halo và đo ảnh hưởng đến nét đi qua đường mạch. Không cấm toàn bộ vùng gần mạch vì sẽ mất xước thật; không hạ ngưỡng toàn cục. Cần bộ dữ liệu PCB vật lý độc lập và nhóm ánh sáng được xác minh trước khi chọn cấu hình triển khai. Hiện tại chưa đạt mục tiêu giảm báo nhầm so với V2.
'''
    with (out/'BAO_CAO_THAM_CHIEU_DUONG_MACH.md').open('x',encoding='utf-8') as f:f.write(report)
    print(json.dumps(dict(report=str(out/'BAO_CAO_THAM_CHIEU_DUONG_MACH.md'),verification=checks,metrics=summary),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
