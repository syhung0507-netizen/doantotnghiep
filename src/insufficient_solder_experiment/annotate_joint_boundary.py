"""Manual solder/pad boundaries for area verification; never changes class labels."""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt,QPointF,QRectF,pyqtSignal,QLockFile
from PyQt5.QtGui import QPixmap,QPainter,QPen,QColor,QPolygonF,QKeySequence,QFont,QFontDatabase
from PyQt5.QtWidgets import (QApplication,QMainWindow,QWidget,QGraphicsView,QGraphicsScene,
    QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QMessageBox,QShortcut,QInputDialog)

from prepare_dataset import ROOT,DATA,read_csv,save_json,stamp

ANNOTATIONS=DATA/'area_annotations'
ANALYSIS=ROOT/'results/pcb_insufficient_solder_new_board_v1/joint_area_20261122_140338_006032_c19af470'
ADDITIONAL=DATA/'additional_candidates/candidates_20261122_132842_940935_2c9ba811/manifest.json'
EXTERNAL=ROOT/'results/pcb_insufficient_solder_new_board_v1/offline_20261122_135352_040109_d68becc3/summary.json'
ROI_IDS=('ROI_001','ROI_003','ROI_005','ROI_009','ROI_010','ROI_015','ROI_016','ROI_026')
SOURCES=('PCB_20261118_005718_342357.bmp','PCB_20261116_163405_719480.bmp',
         'PCB_20261106_173129_913932.bmp','PCB_20261106_173142_994199.bmp')
LAYERS=('solder','pad')


def configure_font(app):
    if not QFontDatabase().families():
        for name in ('segoeui.ttf','arial.ttf'):
            path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/name
            if path.is_file():
                font_id=QFontDatabase.addApplicationFont(str(path))
                if font_id>=0:
                    app.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0],10));break


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,data):
    path=Path(path);temp=path.parent/(stamp()+'.tmp')
    save_json(temp,data);os.replace(temp,path)


def mapped(points,H):
    pts=np.asarray(points,dtype=np.float64)
    if not len(pts):return []
    if pts.ndim!=2 or pts.shape[1]!=2 or not np.isfinite(pts).all():raise ValueError('Invalid points.')
    a=np.column_stack([pts,np.ones(len(pts))])@np.asarray(H,dtype=np.float64).T
    if np.any(np.abs(a[:,2])<1e-10):raise ValueError('Degenerate point mapping.')
    return (a[:,:2]/a[:,2:]).tolist()


def polygon_area(points):
    a=np.asarray(points,float)
    return float(abs(np.dot(a[:,0],np.roll(a[:,1],1))-np.dot(a[:,1],np.roll(a[:,0],1)))/2)


def valid_polygon(points,size):
    a=np.asarray(points,float)
    if len(a)<3 or a.shape!=(len(a),2) or not np.isfinite(a).all():raise ValueError('Cần ít nhất 3 điểm hợp lệ.')
    if len(set(map(tuple,a)))!=len(a):raise ValueError('Có điểm trùng; không cần bấm lại điểm đầu.')
    if np.any(a<0) or np.any(a>np.array(size)-1):raise ValueError('Điểm nằm ngoài ảnh.')
    def cross(x,y,z):
        u=y-x;v=z-x
        return float(u[0]*v[1]-u[1]*v[0])
    def on(x,y,z):return abs(cross(x,y,z))<1e-8 and np.all(z>=np.minimum(x,y)-1e-8) and np.all(z<=np.maximum(x,y)+1e-8)
    def intersects(x,y,z,t):
        c1,c2,c3,c4=cross(x,y,z),cross(x,y,t),cross(z,t,x),cross(z,t,y)
        return (c1*c2<0 and c3*c4<0) or on(x,y,z) or on(x,y,t) or on(z,t,x) or on(z,t,y)
    n=len(a)
    for i in range(n):
        for j in range(i+1,n):
            if j==i+1 or (i==0 and j==n-1):continue
            if intersects(a[i],a[(i+1)%n],a[j],a[(j+1)%n]):raise ValueError('Đường bao tự cắt nhau; hãy hoàn tác điểm sai.')
    if polygon_area(a)<1e-4:raise ValueError('Các điểm thẳng hàng hoặc diện tích bằng 0.')


def prepare_session():
    cv2.setNumThreads(4)
    measurements=read_csv(ANALYSIS/'measurements.csv')
    pool={(r['source_name'],r['roi_id']):r for r in measurements if r['same_fixed_config']=='True'}
    additional=load(ADDITIONAL);external=load(EXTERNAL)
    transforms={r['source_path']:r['H_reference_to_source'] for r in additional['source_reports'] if r.get('crop_count')==32}
    transforms.update({r['source_path']:r['H_reference_to_source'] for r in external['reports'] if r['success']})
    folder=ANNOTATIONS/('session_'+stamp());(folder/'contexts').mkdir(parents=True,exist_ok=False)
    (folder/'annotations').mkdir();records=[];images={};protected={}
    for roi_id in ROI_IDS:
        for source_name in SOURCES:
            r=pool[(source_name,roi_id)];source=Path(r['source_path']);config_path=Path(r['roi_config_path']);config=load(config_path)
            protected[str(config_path)]=sha(config_path)
            if str(source) not in images:
                images[str(source)]=cv2.imread(str(source),cv2.IMREAD_UNCHANGED)
                if images[str(source)] is None:raise ValueError('Cannot read '+str(source))
                protected[str(source)]=sha(source)
            image=images[str(source)]
            if str(source) not in transforms:
                batch=r['sample_id'].split('__')[0];doc=load(DATA/'batches'/batch/'manifest.json')
                transforms[str(source)]=doc['H_reference_to_source']
            roi=next(q for q in config['rois'] if q['id']==roi_id)
            x,y,w,h=[roi[k] for k in ('x','y','width','height')];px=round(w*.35);py=round(h*.35)
            context_to_reference=np.array([[1.,0,x-px],[0,1.,y-py],[0,0,1.]])
            context_to_source=np.asarray(transforms[str(source)])@context_to_reference
            size=(w+2*px,h+2*py)
            valid=cv2.warpPerspective(np.full(image.shape[:2],255,np.uint8),np.linalg.inv(context_to_source),size,flags=cv2.INTER_NEAREST)
            if not np.all(valid==255):raise ValueError('Context lacks source pixels: '+r['sample_id'])
            context=cv2.warpPerspective(image,np.linalg.inv(context_to_source),size,flags=cv2.INTER_LINEAR)
            context_path=folder/'contexts'/(r['sample_id']+'.png')
            if not cv2.imwrite(str(context_path),context):raise IOError('Cannot save context.')
            records.append(dict(sample_id=r['sample_id'],image_name=source_name,source_path=str(source),source_sha256=protected[str(source)],
                image_label=r['label'],label_origin=r['label_origin'],roi_id=roi_id,
                roi_group='large_ROI_001_009' if int(roi_id[-3:])<=9 else 'small_ROI_010_032',
                roi_config_path=str(config_path),original_crop_path=r['crop_path'],
                context_path=str(context_path.resolve()),context_sha256=sha(context_path),context_size=list(size),
                original_image_size=[image.shape[1],image.shape[0]],original_roi_in_context_xywh=[px,py,w,h],
                context_to_reference=context_to_reference.tolist(),context_to_original_image=context_to_source.tolist()))
    for p in (ANALYSIS/'measurements.csv',ADDITIONAL,EXTERNAL):protected[str(p)]=sha(p)
    manifest=dict(application='manual_solder_boundary_calibration_v1',records=records,sample_count=len(records),
        roi_ids=list(ROI_IDS),source_names=list(SOURCES),input_hashes=protected,
        purpose='Manual area calibration only; no training, no class-label edits, no automatic boundary annotations.',
        context_note='35% extra context from original full-resolution image via stored homography; original ROI unchanged.',
        drawing_note='Solder: visible outer joint footprint, not only bright highlight. Pad: optional, only if boundary visible; do not guess hidden material.',
        class_counts=dict(OK=sum(r['image_label']=='OK' for r in records),INSUFFICIENT_SOLDER=sum(r['image_label']=='INSUFFICIENT_SOLDER' for r in records)))
    save_json(folder/'manifest.json',manifest)
    assert all(sha(p)==h for p,h in protected.items())
    print('SESSION',folder.resolve(),flush=True)
    return folder


class BoundaryStore:
    def __init__(self,folder):
        self.folder=Path(folder).resolve();self.manifest=load(self.folder/'manifest.json');self.records=self.manifest['records']
        if self.manifest.get('application')!='manual_solder_boundary_calibration_v1':raise ValueError('Wrong annotation session.')
        self.lock=QLockFile(str(self.folder/'annotation.lock'))
        if not self.lock.tryLock(100):raise ValueError('Phiên annotation đang mở trong cửa sổ khác.')
        try:
            for path,digest in self.manifest.get('input_hashes',{}).items():
                if sha(path)!=digest:raise ValueError('Nguồn ảnh/cấu hình đã thay đổi: '+path)
            self.states={}
            for r in self.records:
                if sha(r['context_path'])!=r['context_sha256']:raise ValueError('Context image changed.')
                p=self.path(r);d=load(p) if p.exists() else dict(sample_id=r['sample_id'],status='PENDING',reason='',boundaries={},drafts={s:[] for s in LAYERS})
                if d['sample_id']!=r['sample_id']:raise ValueError('Annotation sample ID mismatch.')
                if p.exists() and any(d[k]!=r[k] for k in ('source_path','source_sha256','image_label','roi_id','context_sha256')):raise ValueError('Annotation identity changed.')
                for layer,b in d['boundaries'].items():
                    if layer not in LAYERS:raise ValueError('Unknown boundary layer.')
                    valid_polygon(b['points_context_xy'],r['context_size'])
                self.states[r['sample_id']]=d
        except Exception:self.close();raise
    def path(self,r):return self.folder/'annotations'/(r['sample_id']+'.json')
    def state(self,index):return self.states[self.records[index]['sample_id']]
    def save(self,index):
        r=self.records[index];d=self.state(index)
        d.update({k:r[k] for k in r});d['updated_at']=datetime.now().isoformat()
        d['coordinate_system']='points_original_image_xy use original BMP pixel coordinates, independent of zoom/pan'
        atomic_json(self.path(r),d)
    def point(self,index,layer,xy):
        r=self.records[index];x,y=map(float,xy)
        if not (0<=x<=r['context_size'][0]-1 and 0<=y<=r['context_size'][1]-1):return
        d=self.state(index)
        if layer in d['boundaries']:raise ValueError('Đã có đường bao. Bấm Xóa đường bao của lớp này để vẽ lại.')
        if d['drafts'][layer] and np.linalg.norm(np.array(d['drafts'][layer][-1])-[x,y])<.1:return
        d['drafts'][layer].append([x,y]);self.save(index)
    def finish(self,index,layer):
        r=self.records[index];d=self.state(index);points=d['drafts'][layer]
        valid_polygon(points,r['context_size'])
        source=mapped(points,r['context_to_original_image']);valid_polygon(source,r['original_image_size'])
        reference=mapped(points,r['context_to_reference'])
        d['boundaries'][layer]=dict(points_context_xy=list(points),points_reference_xy=reference,points_original_image_xy=source,
            area_reference_px2=polygon_area(reference),area_original_image_px2=polygon_area(source),closed=True,annotation_method='manual_polygon')
        d['drafts'][layer]=[]
        if layer=='solder':d['status']='ANNOTATED';d['reason']=''
        self.save(index)
    def undo(self,index,layer):
        d=self.state(index)
        if d['drafts'][layer]:d['drafts'][layer].pop()
        elif layer in d['boundaries']:
            d['drafts'][layer]=d['boundaries'].pop(layer)['points_context_xy']
            if layer=='solder':d['status']='PENDING'
        self.save(index)
    def clear(self,index,layer):
        d=self.state(index);d['boundaries'].pop(layer,None);d['drafts'][layer]=[]
        if layer=='solder':d['status']='PENDING';d['reason']=''
        self.save(index)
    def unknown(self,index,reason):
        d=self.state(index);d['boundaries'].pop('solder',None);d['drafts']['solder']=[]
        d['status']='UNMEASURABLE';d['reason']=reason;self.save(index)
    def export(self):
        rows=[]
        for i,r in enumerate(self.records):
            d=self.state(i)
            rows.append(dict(sample_id=r['sample_id'],source_path=r['source_path'],roi_id=r['roi_id'],image_label=r['image_label'],
                annotation_status=d['status'],reason=d['reason'],
                solder_area_reference_px2=d['boundaries'].get('solder',{}).get('area_reference_px2',''),
                pad_area_reference_px2=d['boundaries'].get('pad',{}).get('area_reference_px2','')))
        path=self.folder/('areas_'+stamp()+'.csv')
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return path
    def close(self):
        if hasattr(self,'lock'):self.lock.unlock()


class BoundaryView(QGraphicsView):
    clicked=pyqtSignal(object)
    def __init__(self):
        super().__init__();self.setScene(QGraphicsScene(self));self.pan=None;self.overlays=[];self.fit_mode=True
        self.setRenderHint(QPainter.Antialiasing);self.setBackgroundBrush(Qt.darkGray)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse);self.setMinimumSize(650,450)
    def image(self,path,size):
        self.scene().clear();self.overlays=[];pixmap=QPixmap(str(path))
        if pixmap.isNull():raise ValueError('Cannot display context image.')
        self.scene().addPixmap(pixmap);self.size_original=size;self.setSceneRect(QRectF(0,0,*size));self.fit()
    def fit(self):self.fit_mode=True;self.resetTransform();self.fitInView(self.sceneRect(),Qt.KeepAspectRatio)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fit_mode:self.fit()
    def wheelEvent(self,event):
        factor=1.25 if event.angleDelta().y()>0 else .8
        if .05<=self.transform().m11()*factor<=64:self.fit_mode=False;self.scale(factor,factor)
        event.accept()
    def mousePressEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):self.pan=event.pos();self.fit_mode=False;self.setCursor(Qt.ClosedHandCursor);return
        if event.button()==Qt.LeftButton:
            p=self.mapToScene(event.pos());self.clicked.emit([p.x(),p.y()]);return
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        if self.pan is not None:
            delta=event.pos()-self.pan;self.pan=event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y());return
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):self.pan=None;self.unsetCursor();return
        super().mouseReleaseEvent(event)
    def draw(self,r,d):
        for item in self.overlays:self.scene().removeItem(item)
        self.overlays=[]
        pen=QPen(QColor('#ffcc00'),1,Qt.DashLine);pen.setCosmetic(True)
        self.overlays.append(self.scene().addRect(QRectF(*r['original_roi_in_context_xywh']),pen))
        for layer,color in [('solder','#00ffff'),('pad','#70ff60')]:
            pen=QPen(QColor(color),2);pen.setCosmetic(True)
            boundary=d['boundaries'].get(layer)
            if boundary:self.overlays.append(self.scene().addPolygon(QPolygonF([QPointF(*p) for p in boundary['points_context_xy']]),pen))
            points=d['drafts'][layer]
            for i,p in enumerate(points):
                if i:self.overlays.append(self.scene().addLine(*points[i-1],*p,pen))
                point=self.scene().addEllipse(-2,-2,4,4,pen);point.setPos(*p);self.overlays.append(point)


class Window(QMainWindow):
    def __init__(self,store):
        super().__init__();self.store=store;self.index=next((i for i in range(len(store.records)) if store.state(i)['status']=='PENDING'),0)
        self.setWindowTitle('Khoanh đường bao mối hàn — kiểm chứng diện tích, không đổi nhãn');self.resize(1200,950)
        widget=QWidget();layout=QVBoxLayout(widget);self.heading=QLabel();self.heading.setWordWrap(True);layout.addWidget(self.heading)
        instruction=QLabel('Nhấp từng điểm quanh ĐƯỜNG BAO NGOÀI vùng mối hàn, không chỉ khoanh đốm sáng. Enter: khép kín. Backspace: hoàn tác.\nCon lăn: zoom; giữ chuột phải/giữa: di chuyển. Pad là tùy chọn, chỉ vẽ khi thấy ranh giới; không đoán phần bị che.')
        instruction.setWordWrap(True);layout.addWidget(instruction)
        row=QHBoxLayout();self.layer=QComboBox();self.layer.addItems(['Vùng mối hàn (bắt buộc)','Vùng pad (tùy chọn)']);row.addWidget(self.layer)
        layout.addLayout(row);self.view=BoundaryView();layout.addWidget(self.view,1);self.view.clicked.connect(self.click)
        self.info=QLabel();self.info.setWordWrap(True);layout.addWidget(self.info)
        controls=QHBoxLayout()
        for title,fn in [('Hoàn tác điểm',self.undo),('Khép đường bao (Enter)',self.finish),('Xóa đường bao lớp này',self.clear),('Không thấy rõ đường bao',self.unknown),('Vừa ảnh',self.view.fit)]:
            b=QPushButton(title);b.clicked.connect(fn);controls.addWidget(b)
        layout.addLayout(controls);nav=QHBoxLayout();self.previous=QPushButton('Ảnh trước');self.next=QPushButton('Ảnh tiếp')
        self.previous.clicked.connect(lambda:self.move(-1));self.next.clicked.connect(lambda:self.move(1));nav.addWidget(self.previous);nav.addWidget(self.next)
        save=QPushButton('Lưu / xuất CSV diện tích');save.clicked.connect(self.export);nav.addWidget(save);layout.addLayout(nav)
        self.setCentralWidget(widget)
        for key,fn in [('Return',self.finish),('Enter',self.finish),('Backspace',self.undo)]:QShortcut(QKeySequence(key),self,activated=fn)
        self.render(True)
    def current_layer(self):return LAYERS[self.layer.currentIndex()]
    def guarded(self,fn):
        try:fn();self.render()
        except Exception as e:QMessageBox.warning(self,'Chưa lưu được đường bao',str(e))
    def click(self,xy):self.guarded(lambda:self.store.point(self.index,self.current_layer(),xy))
    def finish(self):self.guarded(lambda:self.store.finish(self.index,self.current_layer()))
    def undo(self):self.guarded(lambda:self.store.undo(self.index,self.current_layer()))
    def clear(self):
        if QMessageBox.question(self,'Xóa đường bao','Xóa đường bao/draft của lớp đang chọn? Nhãn ảnh giữ nguyên.')==QMessageBox.Yes:
            self.guarded(lambda:self.store.clear(self.index,self.current_layer()))
    def unknown(self):
        reason,ok=QInputDialog.getText(self,'Không đo được','Lý do (phản sáng, bị che, biên không rõ...):')
        if ok and reason.strip():self.guarded(lambda:self.store.unknown(self.index,reason.strip()))
    def move(self,delta):
        self.index=max(0,min(len(self.store.records)-1,self.index+delta));self.render(True)
    def render(self,new=False):
        r=self.store.records[self.index];d=self.store.state(self.index)
        if new:self.view.image(r['context_path'],r['context_size'])
        self.view.draw(r,d)
        done=sum(self.store.state(i)['status']=='ANNOTATED' for i in range(len(self.store.records)))
        unknown=sum(self.store.state(i)['status']=='UNMEASURABLE' for i in range(len(self.store.records)))
        self.heading.setText(f"{self.index+1}/{len(self.store.records)} | {r['image_name']} | {r['roi_id']} | Nhãn gốc: {r['image_label']}\nNhóm: {r['roi_group']} | Đã khoanh {done}, không đo được {unknown}, còn lại {len(self.store.records)-done-unknown}")
        areas=' | '.join(f"{k}: {v['area_reference_px2']:.1f} px² trên hệ reference" for k,v in d['boundaries'].items())
        self.info.setText(f"Trạng thái annotation: {d['status']} {d['reason']}\n{areas}\nTự lưu từng điểm; tọa độ ảnh BMP gốc {r['original_image_size'][0]}×{r['original_image_size'][1]}. Không dùng dữ liệu này để tự đổi nhãn.")
        self.previous.setEnabled(self.index>0);self.next.setEnabled(self.index<len(self.store.records)-1)
    def export(self):
        try:QMessageBox.information(self,'Đã lưu CSV riêng',str(self.store.export()))
        except Exception as e:QMessageBox.warning(self,'Chưa xuất được',str(e))
    def closeEvent(self,event):
        self.store.close();event.accept()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--session',type=Path)
    args=p.parse_args()
    if args.prepare and args.session:p.error('Choose --prepare or --session.')
    if args.prepare:prepare_session();return
    if args.session:folder=args.session
    else:
        existing=sorted(ANNOTATIONS.glob('session_*/manifest.json'))
        folder=existing[-1].parent if existing else prepare_session()
    app=QApplication(sys.argv[:1]);configure_font(app);store=BoundaryStore(folder)
    try:window=Window(store);window.show();app.exec_()
    finally:store.close()


if __name__=='__main__':main()
