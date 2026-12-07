"""Reference-versus-estimate ROI sheets for manual position review; no fitting."""
from pathlib import Path
import json
import csv
import cv2
import numpy as np


def create(out):
    out=Path(out)
    config=json.loads((out/'config.json').read_bytes())
    source_config=next(Path(p) for p in config['protected_sha256'] if p.endswith('reference.json') and 'experimental_' in p)
    ref_cfg=json.loads(source_config.read_bytes())
    def read(p):return cv2.imdecode(np.frombuffer(Path(p).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    ref=read(ref_cfg['file']);rois=json.loads((out/'reference.json').read_bytes())['rois']
    methods=['A_holes','B_boundary','C_holes_boundary','D_full']
    with (out/'per_image.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    audit=json.loads((out/'audit.json').read_bytes());sources={r['image']:r['source_path'] for r in audit['inputs']}
    index=[]
    for name in dict.fromkeys(r['image'] for r in rows):
        folder=out/Path(name).stem;raw=read(sources[name]);views=[ref];statuses=['REFERENCE']
        for method in methods:
            report=json.loads((folder/method/'report.json').read_bytes());H=report['H'];statuses.append(report['summary']['status'])
            views.append(cv2.warpPerspective(raw,np.array(H),ref.shape[::-1]) if H is not None else None)
        for page,start in enumerate(range(0,len(rois),20),1):
            group=rois[start:start+20];canvas=np.full((len(group)*142,1000,3),24,np.uint8)
            for row,r in enumerate(group):
                poly=np.array(r['polygon_xy']);lo=np.maximum(0,np.floor(poly.min(axis=0)-20)).astype(int)
                hi=np.minimum(np.array(ref.shape[::-1]),np.ceil(poly.max(axis=0)+21)).astype(int)
                for col,(v,status) in enumerate(zip(views,statuses)):
                    x=col*200;y=row*142;label=('REF' if col==0 else methods[col-1][:1])+':'+status
                    cv2.putText(canvas,r['id'].replace('BRIDGE_','B_').replace('JOINT_','J_'),(x+3,y+15),0,.4,(240,240,240),1)
                    cv2.putText(canvas,label,(x+3,y+31),0,.4,(80,220,80) if status in ('PASS','REFERENCE') else (0,150,255),1)
                    if v is None:continue
                    patch=cv2.cvtColor(v[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_GRAY2BGR)
                    if not patch.size:continue
                    cv2.polylines(patch,[np.rint(poly-lo).astype(np.int32)],True,(255,200,0),1)
                    scale=min(192/patch.shape[1],104/patch.shape[0]);patch=cv2.resize(patch,None,fx=scale,fy=scale)
                    canvas[y+35:y+35+patch.shape[0],x+4:x+4+patch.shape[1]]=patch
            path=folder/f'roi_review_page_{page}.jpg';ok,b=cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,92]);assert ok
            with path.open('xb') as f:f.write(b.tobytes())
            index.append(dict(image=name,page=page,path=str(path.relative_to(out))))
    with (out/'roi_review_index.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader();w.writerows(index)
    with (out/'BAO_CAO.md').open('a',encoding='utf-8') as f:
        f.write('\n## Duyệt vị trí ROI thực tế\n\nMỗi ảnh có 3 trang `roi_review_page_*.jpg`, '
                'mỗi hàng đối chiếu cùng ROI: Reference / A / B / C / D. Đây là hình minh họa kết quả, '
                'không phải crop mới cho dataset. Nhãn trạng thái là kết quả căn chỉnh, không phải nhãn lỗi sản phẩm. '
                'Chưa có tâm pad do người dùng xác nhận nên không tự kết luận ROI lệch là lỗi thiếu thiếc/cầu hàn.\n\n'
                '[Danh sách trang duyệt ROI](roi_review_index.csv)\n')
    print('ROI review sheets',len(index),flush=True)
