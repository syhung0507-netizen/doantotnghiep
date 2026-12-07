"""Report already computed L298 transforms without rerunning registration."""
import argparse
from collections import Counter
from pathlib import Path
import csv
import json
import cv2
import numpy as np

METHODS=('template','orb','ecc','text_plus_holes')


def analyze(out):
    out=Path(out)
    rows=[]
    for p in sorted(out.glob('PCB_*/*/report.json')):
        r=json.loads(p.read_bytes());rows.append((p,r))
    config=json.loads((out/'config.json').read_bytes())
    x,y,x1,y1=config['text_xyxy']
    for p,r in rows:
        original=p.parent/'roi_overlay.jpg'
        if not original.exists():continue
        view=cv2.imdecode(np.frombuffer(original.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        cv2.rectangle(view,(x,y),(x1,y1),(0,255,255),4)
        cv2.putText(view,'L298',(x,y-12),0,1.,(0,255,255),2)
        caption=('Corner marks: projected reference holes, NOT used for this fit'
                 if p.parent.name!='text_plus_holes' else 'Four validated holes define H; L298 verifies orientation')
        cv2.rectangle(view,(0,view.shape[0]-45),(view.shape[1],view.shape[0]),(20,20,20),-1)
        cv2.putText(view,caption,(12,view.shape[0]-14),0,.8,(255,255,255),2)
        ok,b=cv2.imencode('.jpg',view);assert ok
        with (p.parent/'roi_text_overlay.jpg').open('xb') as f:f.write(b.tobytes())
    summary=[]
    for method in METHODS:
        group=[r['summary'] for p,r in rows if p.parent.name==method]
        summary.append(dict(method=method,images=len(group),text_found=sum(r['text_found'] for r in group),
            quad_valid=sum(r['quad_pass'] for r in group),PASS=sum(r['status']=='PASS' for r in group),
            FAIL=sum(r['status']=='FAIL' for r in group),
            local_found_but_global_fail=sum(r['text_found'] and r['status']=='FAIL' for r in group),
            pass_where_holes_not_pass=sum(r['status']=='PASS' and r['saved_four_holes_status']!='PASS' for r in group),
            pass_where_gui_not_pass=sum(r['status']=='PASS' and not r['saved_sift_gui_success'] for r in group)))
    with (out/'method_summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    # Representative inspection sheets, never treated as new annotations.
    for status in ('PASS','FAIL'):
        selected=[]
        for method in METHODS:
            group=[(p,r) for p,r in rows if p.parent.name==method and r['summary']['status']==status]
            group.sort(key=lambda z:(not z[1]['summary']['text_found'],z[1]['summary']['image']))
            selected+=group[:2]
        if not selected:continue
        sheet=np.full((((len(selected)+1)//2)*692,1320,3),25,np.uint8)
        for i,(p,r) in enumerate(selected):
            view=p.parent/'roi_text_overlay.jpg'
            if view.exists():im=cv2.imdecode(np.frombuffer(view.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            else:
                im=cv2.imdecode(np.frombuffer((p.parent.parent/'methods_comparison.jpg').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                j=METHODS.index(p.parent.name);im=im[(j//2)*650:(j//2+1)*650,(j%2)*650:(j%2+1)*650]
            x=(i%2)*660+5;y=(i//2)*692
            cv2.putText(sheet,p.parent.name+' '+status,(x+3,y+21),0,.65,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(sheet,p.parent.parent.name,(x+3,y+39),0,.45,(255,255,255),1,cv2.LINE_AA)
            sheet[y+42:y+682,x:x+650]=cv2.resize(im,(650,640))
        ok,b=cv2.imencode('.jpg',sheet);assert ok
        with (out/(status.lower()+'_examples.jpg')).open('xb') as f:f.write(b.tobytes())
    lines=['','## Tổng hợp kết quả và khuyến nghị','',
        '| Phương án | PASS | FAIL | Tìm chữ đạt nhưng toàn PCB FAIL | PASS thêm so với bốn lỗ |',
        '|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["method"]} | {r["PASS"]} | {r["FAIL"]} | {r["local_found_but_global_fail"]} | '
                     f'{r["pass_where_holes_not_pass"]} |')
    lines+=['','Không đề xuất thay toàn bộ SIFT bằng chữ L298 trên cơ sở thí nghiệm này. '
        'Nên coi chữ là dấu hiệu hỗ trợ định hướng hoặc tạo khởi tạo. '
        'Template chỉ cho similarity, ORB có ghép sai nhưng không được dùng RANSAC để cứu, '
        'ECC khớp tốt trong chữ vẫn có thể ngoại suy sai ngoài vùng chữ. '
        'Các PASS cần người dùng duyệt overlay ở các chân xa chữ trước khi tích hợp.', '',
        'Không có ground truth tâm pad cho 29 ảnh nên PASS/FAIL là kết quả kiểm chứng tự động, '
        'không phải độ chính xác căn chỉnh đã được xác nhận vật lý. Không kết luận PCB đạt/không đạt chất lượng.', '',
        'Ảnh `roi_text_overlay.jpg` khoanh chữ L298 màu vàng. Trong ba nhánh độc lập, các dấu lỗ ở góc '
        'chỉ là vị trí lỗ chuẩn vẽ để đối chiếu, không phải điểm được dùng tính H. '
        'Chỉ nhánh kết hợp sử dụng bốn tâm lỗ đã đo.', '',
        '[CSV tổng hợp](method_summary.csv) · [Ví dụ PASS](pass_examples.jpg) · [Ví dụ FAIL](fail_examples.jpg)', '']
    with (out/'BAO_CAO.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines))
    print(json.dumps(summary,ensure_ascii=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('result_dir',type=Path)
    analyze(parser.parse_args().result_dir)
