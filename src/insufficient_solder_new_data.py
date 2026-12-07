"""Private new-board solder-quantity workspace; no bridge references/ROI imports."""
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=ROOT/'datasets/pcb_insufficient_solder_new_board_v1'
APP_ID='independent_insufficient_solder_new_board_v1'
LABELS=('OK','INSUFFICIENT_SOLDER','UNCERTAIN')
FIELDS=['sample_id','capture_id','source_path','source_sha256','reference_path','roi_config_path',
        'roi_id','crop_path','crop_sha256','label','labeled_at']


def stamp():return datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def atomic_json(path,data):
    path=Path(path);temp=path.parent/(uuid4().hex+'.tmp');dump(temp,data);os.replace(temp,path)


def initialise(root=DEFAULT_ROOT):
    root=Path(root).resolve();marker=root/'project.json'
    if marker.exists():
        if load(marker).get('application')!=APP_ID:raise ValueError('Thư mục thuộc dữ liệu khác; không ghi vào.')
    else:
        if root.exists() and any(root.iterdir()):raise ValueError('Thư mục không rỗng và không có marker nhánh mới.')
        root.mkdir(parents=True,exist_ok=True)
        dump(marker,dict(application=APP_ID,created_at=datetime.now().isoformat(),labels=list(LABELS),
            description='New-board independent experiment; no PCB ID required; no inherited reference or ROI'))
    for name in ['sources','reference','roi_configs','batches','labels','reports']:(root/name).mkdir(exist_ok=True)
    if not (root/'workspace_state.json').exists():dump(root/'workspace_state.json',dict(reference=None,roi_config=None))
    return root


def owned(path,root):
    path=Path(path).resolve();root=Path(root).resolve()
    if not path.is_relative_to(root):raise ValueError('Đường dẫn nằm ngoài workspace thiếu thiếc mới: '+str(path))
    return path


def state(root):
    path=Path(root)/'workspace_state.json'
    return load(path) if path.exists() else dict(reference=None,roi_config=None)


def set_state(root,data):atomic_json(Path(root)/'workspace_state.json',data)


def capture_snapshot(snapshot,root=DEFAULT_ROOT):
    """Reuse SDK encoding; snapshot is already frozen by the click handler."""
    from mvs_capture import save_frame
    root=initialise(root);folder=root/'sources'/('capture_'+stamp());folder.mkdir(exist_ok=False)
    path=Path(save_frame(snapshot,folder)).resolve()
    try:
        image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if image is None:raise ValueError('Không đọc được BMP vừa chụp')
        dump(folder/'capture.json',dict(capture_id=folder.name,source_path=str(path),source_sha256=sha(path),
            pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),width=image.shape[1],height=image.shape[0],
            snapshot=dict(snapshot.metadata),origin='existing_hikrobot_click_time_snapshot',label=None))
    except Exception as e:raise RuntimeError(f'Ảnh đã lưu và giữ nguyên tại {path}; metadata thất bại: {e}') from e
    return path


def camera_source(path,root):
    path=owned(path,Path(root)/'sources')
    meta=load(path.parent/'capture.json')
    if Path(meta['source_path']).resolve()!=path or meta['origin']!='existing_hikrobot_click_time_snapshot' or sha(path)!=meta['source_sha256']:
        raise ValueError('Nguồn không khớp ảnh camera của nhánh mới.')
    image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if image is None or image.shape[1::-1]!=(meta['width'],meta['height']):raise ValueError('Ảnh camera không hợp lệ')
    return meta,image


def sources(root):
    result=[]
    for p in sorted((Path(root)/'sources').glob('capture_*/capture.json')):
        meta=load(p);path=owned(meta['source_path'],Path(root)/'sources')
        if path.exists():result.append(path)
    return result


def create_reference(source,root=DEFAULT_ROOT):
    root=initialise(root);meta,image=camera_source(source,root)
    folder=root/'reference'/('reference_'+stamp());folder.mkdir(exist_ok=False);path=folder/'reference.bmp'
    with path.open('xb') as f:f.write(Path(source).read_bytes())
    if sha(path)!=meta['source_sha256']:raise ValueError('Reference copy checksum mismatch')
    document=dict(reference_path=str(path),reference_sha256=sha(path),width=image.shape[1],height=image.shape[0],
        source_path=str(Path(source).resolve()),source_sha256=meta['source_sha256'],capture_id=meta['capture_id'],
        coordinate_system='original full-resolution reference image pixels',resized=False,label=None)
    dump(folder/'reference.json',document)
    set_state(root,dict(reference=str(folder/'reference.json'),roi_config=None))
    return folder/'reference.json'


def read_reference(path,root):
    path=owned(path,Path(root)/'reference');d=load(path);imagepath=owned(d['reference_path'],path.parent)
    if sha(imagepath)!=d['reference_sha256']:raise ValueError('Reference checksum changed')
    return d


def save_rois(reference_json,rectangles,root=DEFAULT_ROOT):
    root=initialise(root);ref=read_reference(reference_json,root)
    if not rectangles:raise ValueError('Chưa có ROI chân hàn')
    rois=[];seen=set()
    for i,box in enumerate(rectangles,1):
        x,y,w,h=[int(v) for v in box]
        if min(w,h)<8 or min(x,y)<0 or x+w>ref['width'] or y+h>ref['height']:raise ValueError('ROI ra ngoài ảnh hoặc quá nhỏ')
        key=(x,y,w,h)
        if key in seen:raise ValueError('ROI trùng tọa độ')
        seen.add(key)
        rois.append(dict(id=f'ROI_{i:03}',x=x,y=y,width=w,height=h,
            polygon_xy=[[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]]))
    folder=root/'roi_configs'/('roi_config_'+stamp());folder.mkdir(exist_ok=False)
    document=dict(reference_json=str(Path(reference_json).resolve()),reference_json_sha256=sha(reference_json),
        reference_path=ref['reference_path'],reference_sha256=ref['reference_sha256'],
        width=ref['width'],height=ref['height'],rois=rois,roi_count=len(rois),selection='manual individual solder rectangles')
    dump(folder/'rois.json',document)
    image=cv2.imread(ref['reference_path'])
    for r in rois:
        x,y,w,h=[r[k] for k in ['x','y','width','height']];cv2.rectangle(image,(x,y),(x+w-1,y+h-1),(0,200,255),3)
        cv2.putText(image,r['id'],(x,max(20,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,200,255),2)
    cv2.imwrite(str(folder/'reference_roi_overlay.jpg'),image)
    set_state(root,dict(reference=str(Path(reference_json).resolve()),roi_config=str(folder/'rois.json')))
    return folder/'rois.json'


def read_rois(path,root):
    path=owned(path,Path(root)/'roi_configs');d=load(path)
    ref=read_reference(d['reference_json'],root)
    if sha(d['reference_json'])!=d['reference_json_sha256'] or ref['reference_sha256']!=d['reference_sha256']:
        raise ValueError('ROI không khớp reference riêng')
    if len(d['rois'])!=d['roi_count'] or len({r['id'] for r in d['rois']})!=d['roi_count']:raise ValueError('ROI thiếu/trùng ID')
    return d


def point_homography(points):
    if len(points)!=4 or any(p.get('target') is None for p in points):raise ValueError('Cần 4 cặp điểm đầy đủ')
    a=np.float64([p['reference'] for p in points]);b=np.float64([p['target'] for p in points])
    for p in [a,b]:
        if not np.isfinite(p).all() or cv2.contourArea(cv2.convexHull(p.astype(np.float32)))<100:
            raise ValueError('Điểm suy biến/không phân bố thành vùng')
    cv2.setRNGSeed(42);H,mask=cv2.findHomography(a,b,cv2.RANSAC,5.,maxIters=10000,confidence=.999)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12 or int(mask.sum())<4:raise ValueError('Không có H đáng tin cậy về mặt số học')
    return H


def projected_rois(config,H,target_size):
    H=np.asarray(H,float)
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:raise ValueError('Homography không hợp lệ')
    w,h=target_size;result=[]
    for r in config['rois']:
        p=np.array(r['polygon_xy'],np.float64)
        den=np.column_stack([p,np.ones(4)])@H.T
        if np.min(den[:,2])*np.max(den[:,2])<=0:raise ValueError('Phép chiếu gấp qua ROI '+r['id'])
        q=cv2.perspectiveTransform(p[None],H)[0]
        if not cv2.isContourConvex(q.astype(np.float32)) or cv2.contourArea(q.astype(np.float32),oriented=True)<=0:
            raise ValueError('ROI đảo/gấp '+r['id'])
        if not np.all(q>=[0,0]) or not np.all(q<=[w-1,h-1]):raise ValueError('ROI ra ngoài ảnh '+r['id'])
        result.append(dict(id=r['id'],polygon_xy=q.tolist()))
    return result


def create_batch(source,config_path,H,alignment,root=DEFAULT_ROOT):
    root=initialise(root);meta,image=camera_source(source,root);config=read_rois(config_path,root)
    if alignment.get('operator_approved') is not True:raise ValueError('Chưa duyệt vị trí ROI; không tạo crop')
    projected=projected_rois(config,H,image.shape[1::-1]);inverse=np.linalg.inv(H)
    for oldpath in (root/'batches').glob('batch_*/manifest.json'):
        old=load(oldpath)
        if old.get('status')=='READY' and old['source']['source_sha256']==meta['source_sha256'] and old['roi_config_sha256']==sha(config_path) and np.allclose(old['H_reference_to_source'],H,rtol=0,atol=1e-9):
            raise ValueError('Ảnh/cấu hình/phép biến đổi đã có batch; không tạo crop trùng: '+str(oldpath.parent))
    folder=root/'batches'/('batch_'+stamp());folder.mkdir(exist_ok=False);(folder/'crops').mkdir()
    rows=[];valid=np.full(image.shape[:2],255,np.uint8);identical=bool(np.allclose(H,np.eye(3),rtol=0,atol=1e-10))
    for r in config['rois']:
        x,y,w,h=[r[k] for k in ['x','y','width','height']]
        transform=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])@inverse
        coverage=cv2.warpPerspective(valid,transform,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
        if not np.all(coverage==255):raise ValueError('ROI thiếu pixel nguồn '+r['id']+'; batch chưa READY')
        crop=image[y:y+h,x:x+w].copy() if identical else cv2.warpPerspective(image,transform,(w,h),flags=cv2.INTER_LINEAR)
        path=folder/'crops'/(r['id']+'.png')
        if not cv2.imwrite(str(path),crop):raise IOError('Không lưu được crop')
        rows.append(dict(sample_id=folder.name+'__'+r['id'],capture_id=meta['capture_id'],source_path=str(Path(source).resolve()),
            source_sha256=meta['source_sha256'],reference_path=config['reference_path'],roi_config_path=str(Path(config_path).resolve()),
            roi_id=r['id'],crop_path=str(path),crop_sha256=sha(path),label='',labeled_at=''))
    overlay=image.copy()
    for p in projected:
        q=np.rint(p['polygon_xy']).astype(np.int32);cv2.polylines(overlay,[q],True,(0,200,255),3)
        cv2.putText(overlay,p['id'],tuple(q[0]),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,200,255),2)
    cv2.imwrite(str(folder/'source_roi_overlay.jpg'),overlay)
    tiles=[]
    for row in rows:
        crop=cv2.imread(row['crop_path']);s=min(180/crop.shape[1],150/crop.shape[0]);small=cv2.resize(crop,None,fx=s,fy=s)
        tile=np.full((185,200,3),30,np.uint8);tile[30:30+small.shape[0],10:10+small.shape[1]]=small
        cv2.putText(tile,row['roi_id'],(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1);tiles.append(tile)
    while len(tiles)%5:tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(folder/'contact_sheet.jpg'),cv2.vconcat([cv2.hconcat(tiles[i:i+5]) for i in range(0,len(tiles),5)]))
    dump(folder/'manifest.json',dict(status='READY',source=meta,roi_config_path=str(Path(config_path).resolve()),roi_config_sha256=sha(config_path),
        H_reference_to_source=np.asarray(H).tolist(),alignment=alignment,rows=rows,projected_rois=projected,
        preprocessing='original pixel crop for identity; one perspective resampling otherwise; no resize'))
    return folder


class LabelStore:
    def __init__(self,root=DEFAULT_ROOT):
        self.root=initialise(root);self.path=self.root/'labels/labels.csv';existing={};self.needs_save=not self.path.exists()
        if self.path.exists():
            with self.path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                if reader.fieldnames!=FIELDS:raise ValueError('CSV nhãn không đúng cấu trúc')
                for row in reader:
                    if row['sample_id'] in existing or row['label'] not in ('',*LABELS):raise ValueError('CSV trùng ID/nhãn không hợp lệ')
                    existing[row['sample_id']]=row
        self.rows=[];seen=set();source_hashes={}
        for p in sorted((self.root/'batches').glob('batch_*/manifest.json')):
            document=load(p)
            if document['status']!='READY':continue
            if sha(document['roi_config_path'])!=document['roi_config_sha256']:raise ValueError('Cấu hình batch đã thay đổi')
            for initial in document['rows']:
                row=dict(initial);sample=row['sample_id']
                if sample in seen:raise ValueError('Trùng sample_id')
                seen.add(sample)
                owned(row['crop_path'],self.root/'batches')
                source=owned(row['source_path'],self.root/'sources')
                if str(source) not in source_hashes:source_hashes[str(source)]=sha(source)
                if sha(row['crop_path'])!=row['crop_sha256'] or source_hashes[str(source)]!=row['source_sha256']:raise ValueError('Crop/nguồn bị thay đổi')
                if sample in existing:
                    old=existing.pop(sample)
                    if any(old[k]!=row[k] for k in FIELDS[:-2]):raise ValueError('Metadata nhãn không khớp crop')
                    row=old
                else:self.needs_save=True
                self.rows.append(row)
        if existing:raise ValueError('Có nhãn không còn batch tương ứng; không tự loại')

    def save(self):
        if self.path.exists():
            backup=self.root/'labels/backups';backup.mkdir(exist_ok=True)
            with (backup/(stamp()+'.csv')).open('xb') as f:f.write(self.path.read_bytes())
        temp=self.path.parent/(uuid4().hex+'.tmp')
        with temp.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(self.rows)
        os.replace(temp,self.path)
        self.needs_save=False

    def label(self,index,label):
        if label not in LABELS:raise ValueError('Nhãn không hợp lệ')
        if self.rows[index]['label']==label:return
        self.rows[index]['label']=label;self.rows[index]['labeled_at']=datetime.now().isoformat();self.save()

    def counts(self):
        counts=Counter(row['label'] or 'UNLABELED' for row in self.rows)
        return {label:counts[label] for label in (*LABELS,'UNLABELED')}


def export_progress(root=DEFAULT_ROOT):
    store=LabelStore(root);folder=store.root/'reports'/('report_'+stamp());folder.mkdir()
    summary=dict(images=len(sources(store.root)),samples=len(store.rows),labels=store.counts(),
        active=state(store.root),training_executed=False)
    dump(folder/'summary.json',summary)
    (folder/'BAO_CAO.md').write_text('# Nhánh thiếu thiếc PCB mới\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\nKhông huấn luyện hoặc tích hợp GUI chính.\n',encoding='utf-8')
    return folder
