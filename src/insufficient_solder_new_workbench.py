"""Independent camera-data, new reference, individual ROI and label workbench."""
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt,QPointF,QRectF,QProcess,QThread,pyqtSignal,QLockFile
from PyQt5.QtGui import QPixmap,QPainter,QPen,QColor,QPolygonF,QKeySequence
from PyQt5.QtWidgets import (QApplication,QMainWindow,QWidget,QDialog,QLabel,QPushButton,
    QVBoxLayout,QHBoxLayout,QGraphicsScene,QGraphicsView,QListWidget,QMessageBox,QFileDialog,
    QShortcut,QSplitter,QGraphicsItem)

from label_bridge_candidates import configure_font,CropView
from insufficient_solder_new_data import (ROOT,DEFAULT_ROOT,LABELS,initialise,state,create_reference,
    read_reference,save_rois,read_rois,camera_source,point_homography,projected_rois,create_batch,
    LabelStore,export_progress)


class Canvas(QGraphicsView):
    rectangle=pyqtSignal(object);point=pyqtSignal(object)
    def __init__(self,path,mode):
        super().__init__();self.mode=mode;self.start=None;self.draft=None;self.pan=None;self.items=[];self.fit_mode=True
        self.setScene(QGraphicsScene(self));pixmap=QPixmap(str(path))
        if pixmap.isNull():raise ValueError('Không đọc được ảnh '+str(path))
        self.scene().addPixmap(pixmap);self.size_original=(pixmap.width(),pixmap.height())
        self.setSceneRect(QRectF(0,0,*self.size_original));self.setMinimumSize(350,350)
        self.setBackgroundBrush(Qt.darkGray);self.setRenderHint(QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def fit(self):self.fit_mode=True;self.resetTransform();self.fitInView(self.sceneRect(),Qt.KeepAspectRatio)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fit_mode:self.fit()
    def wheelEvent(self,event):
        factor=1.25 if event.angleDelta().y()>0 else .8
        if .03<=self.transform().m11()*factor<=32:self.fit_mode=False;self.scale(factor,factor)
        event.accept()
    def bounded(self,pos):
        p=self.mapToScene(pos);w,h=self.size_original
        return QPointF(float(np.clip(p.x(),0,w-1)),float(np.clip(p.y(),0,h-1)))
    def mousePressEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):self.pan=event.pos();self.fit_mode=False;self.setCursor(Qt.ClosedHandCursor);return
        if event.button()==Qt.LeftButton:
            p=self.bounded(event.pos())
            if self.mode=='point':self.point.emit([p.x(),p.y()]);return
            self.start=p
            if self.draft:self.scene().removeItem(self.draft)
            pen=QPen(QColor('#ffff00'),2,Qt.DashLine);pen.setCosmetic(True)
            self.draft=self.scene().addRect(QRectF(p,p),pen);return
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        if self.pan is not None:
            d=event.pos()-self.pan;self.pan=event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-d.y());return
        if self.start is not None and self.draft:self.draft.setRect(QRectF(self.start,self.bounded(event.pos())).normalized());return
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):self.pan=None;self.unsetCursor();return
        if event.button()==Qt.LeftButton and self.start is not None:
            p=self.bounded(event.pos());a=self.start;self.start=None
            if self.draft:self.scene().removeItem(self.draft);self.draft=None
            x,y=np.floor([min(a.x(),p.x()),min(a.y(),p.y())]).astype(int)
            xx,yy=np.ceil([max(a.x(),p.x()),max(a.y(),p.y())]).astype(int)
            if min(xx-x,yy-y)>=8:self.rectangle.emit([int(x),int(y),int(xx-x),int(yy-y)])
            return
        super().mouseReleaseEvent(event)
    def decorate(self,polygons,points=None):
        for item in self.items:self.scene().removeItem(item)
        self.items=[]
        pen=QPen(QColor('#00ddff'),2);pen.setCosmetic(True)
        for name,poly in polygons:
            self.items.append(self.scene().addPolygon(QPolygonF([QPointF(*p) for p in poly]),pen))
            label=self.scene().addSimpleText(name);label.setBrush(QColor('#ffff00'));label.setFlag(QGraphicsItem.ItemIgnoresTransformations,True)
            label.setPos(*map(float,poly[0]));self.items.append(label)
        for i,xy in enumerate(points or []):
            if xy is None:continue
            item=self.scene().addEllipse(-5,-5,10,10,pen);item.setFlag(QGraphicsItem.ItemIgnoresTransformations,True);item.setPos(*xy)
            label=self.scene().addSimpleText(str(i+1));label.setBrush(QColor('#ffff00'));label.setFlag(QGraphicsItem.ItemIgnoresTransformations,True);label.setPos(*xy)
            self.items.extend([item,label])


class ROIEditor(QDialog):
    def __init__(self,root,reference_json,parent=None):
        super().__init__(parent);self.root=root;self.reference_json=reference_json;ref=read_reference(reference_json,root)
        self.boxes=[];self.history=[];self.saved_path=None
        current=state(root).get('roi_config')
        if current:
            config=read_rois(current,root)
            if config['reference_sha256']==ref['reference_sha256']:self.boxes=[[r[k] for k in ['x','y','width','height']] for r in config['rois']]
        self.setWindowTitle('ROI từng chân hàn — reference RIÊNG PCB mới');self.resize(1250,900)
        self.view=Canvas(ref['reference_path'],'rect');self.view.rectangle.connect(self.add)
        self.list=QListWidget();self.list.setMaximumWidth(300)
        self.info=QLabel('Kéo chuột trái khoanh MỘT chân/mối hàn và bề mặt thiếc quanh nó. Lăn zoom; chuột phải/giữa pan. Tọa độ lưu theo ảnh gốc.')
        self.info.setWordWrap(True)
        layout=QVBoxLayout(self);layout.addWidget(self.info);row=QHBoxLayout();row.addWidget(self.view,1);row.addWidget(self.list);layout.addLayout(row)
        controls=QHBoxLayout()
        for text,callback in [('Xóa ROI chọn',self.remove),('Hoàn tác',self.undo),('Vừa ảnh',self.view.fit),('Lưu phiên bản ROI mới',self.save),('Hủy',self.reject)]:
            button=QPushButton(text);button.clicked.connect(callback);controls.addWidget(button)
        layout.addLayout(controls);self.redraw()
    def add(self,box):self.history.append(copy.deepcopy(self.boxes));self.boxes.append(box);self.redraw()
    def remove(self):
        i=self.list.currentRow()
        if i>=0:self.history.append(copy.deepcopy(self.boxes));self.boxes.pop(i);self.redraw()
    def undo(self):
        if self.history:self.boxes=self.history.pop();self.redraw()
    def redraw(self):
        self.list.clear();polygons=[]
        for i,(x,y,w,h) in enumerate(self.boxes,1):
            self.list.addItem(f'ROI_{i:03}: ({x}, {y}), {w}×{h}')
            polygons.append((f'ROI_{i:03}',[[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]]))
        self.view.decorate(polygons)
    def save(self):
        try:self.saved_path=save_rois(self.reference_json,self.boxes,self.root);self.accept()
        except Exception as e:QMessageBox.warning(self,'Chưa lưu ROI',str(e))


class AlignmentDialog(QDialog):
    def __init__(self,root,config_path,source,parent=None):
        super().__init__(parent);self.root=root;self.config=read_rois(config_path,root);self.source=source
        meta,_=camera_source(source,root);self.points=[];self.H=None;self.alignment={};self.setWindowTitle('Duyệt vị trí ROI trước khi tạo crop');self.resize(1450,900)
        self.left=Canvas(self.config['reference_path'],'point');self.right=Canvas(source,'point')
        self.left.point.connect(lambda p:self.clicked('reference',p));self.right.point.connect(lambda p:self.clicked('target',p))
        self.info=QLabel();self.info.setWordWrap(True)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('Trái: reference mới. Phải: ảnh camera mới. Chọn 4 điểm cố định tương ứng trái → phải nếu ảnh khác vị trí. Không dùng mối hàn/tem/phản sáng.'))
        views=QSplitter();views.addWidget(self.left);views.addWidget(self.right);layout.addWidget(views,1);layout.addWidget(self.info)
        controls=QHBoxLayout();self.approve=QPushButton('Đã kiểm tra đúng vị trí — tạo crop');self.approve.clicked.connect(self.approved)
        for text,callback in [('Hoàn tác điểm',self.undo),('Tính H / xem ROI',self.compute),('Vừa ảnh',lambda:(self.left.fit(),self.right.fit())),('Hủy',self.reject)]:
            button=QPushButton(text);button.clicked.connect(callback);controls.addWidget(button)
        controls.addWidget(self.approve);layout.addLayout(controls)
        if meta['source_sha256']==self.config['reference_sha256']:
            self.H=np.eye(3);self.alignment=dict(method='exact_reference_file_sha256',points=[])
        self.redraw()
    def clicked(self,side,point):
        pending=bool(self.points and self.points[-1].get('target') is None)
        if side!=('target' if pending else 'reference'):self.info.setText('Chọn lần lượt trái → phải cho cùng chi tiết.');return
        if not pending and len(self.points)>=4:return
        self.H=None
        if pending:self.points[-1]['target']=point
        else:self.points.append(dict(reference=point,target=None))
        self.redraw()
    def undo(self):
        if self.points:
            if self.points[-1].get('target') is None:self.points.pop()
            else:self.points[-1]['target']=None
        self.H=None;self.redraw()
    def compute(self):
        try:
            self.H=point_homography(self.points)
            projected_rois(self.config,self.H,self.right.size_original)
            self.alignment=dict(method='manual_four_correspondences_ransac_5px',points=copy.deepcopy(self.points),
                warning='Four-point fit is not independent evidence; operator must review all ROI positions')
            self.redraw()
        except Exception as e:self.H=None;self.redraw();QMessageBox.warning(self,'Chưa căn chỉnh được',str(e))
    def redraw(self):
        self.left.decorate([(r['id'],r['polygon_xy']) for r in self.config['rois']],[p['reference'] for p in self.points])
        right=[]
        if self.H is not None:
            try:right=[(r['id'],r['polygon_xy']) for r in projected_rois(self.config,self.H,self.right.size_original)]
            except Exception as e:self.H=None;self.info.setText(str(e))
        self.right.decorate(right,[p.get('target') for p in self.points]);self.approve.setEnabled(self.H is not None)
        self.info.setText(f"{sum(p.get('target') is not None for p in self.points)}/4 cặp điểm. "+
            ('Đã có đề xuất ROI. Kiểm tra TẤT CẢ khung đúng chân hàn trước khi tạo crop; không tự kết luận đủ/thiếu thiếc.' if self.H is not None else 'Chưa có căn chỉnh hợp lệ; chưa tạo crop.'))
    def approved(self):
        if self.H is None:return
        if QMessageBox.question(self,'Duyệt vị trí thủ công','Bạn đã kiểm tra mọi ROI trên ảnh mới nằm đúng chân/mối hàn cần gán nhãn?')!=QMessageBox.Yes:return
        self.alignment['operator_approved']=True;self.accept()


class CropWorker(QThread):
    ready=pyqtSignal(object);failed=pyqtSignal(str)
    def __init__(self,root,source,config,H,alignment,parent=None):
        super().__init__(parent);self.args=(source,config,np.array(H,copy=True),copy.deepcopy(alignment),root)
    def run(self):
        try:self.ready.emit(create_batch(*self.args))
        except Exception as e:self.failed.emit(str(e))


class Workbench(QMainWindow):
    def __init__(self,root=DEFAULT_ROOT):
        super().__init__();self.root=initialise(root);self.index=None;self.worker=None;self.busy=False;self.camera_process=None
        self.setWindowTitle('THỬ NGHIỆM RIÊNG — Dữ liệu thiếu thiếc PCB mới');self.resize(1280,900)
        central=QWidget();layout=QVBoxLayout(central);self.info=QLabel();self.info.setWordWrap(True);layout.addWidget(self.info)
        actions=QHBoxLayout()
        for text,callback in [('1. Chụp ảnh camera',self.open_camera),('2. Chọn reference mới',self.reference),('3. Khoanh ROI chân hàn',self.rois),('4. Thêm ảnh / tạo crop',self.collect),('Làm mới',self.refresh),('Xuất báo cáo',self.report)]:
            button=QPushButton(text);button.clicked.connect(callback);actions.addWidget(button)
        layout.addLayout(actions)
        self.heading=QLabel();self.heading.setWordWrap(True);layout.addWidget(self.heading)
        self.view=CropView();layout.addWidget(self.view,1)
        buttons=QHBoxLayout()
        for text,callback in [('Ảnh trước',lambda:self.move(-1)),('1 — OK',lambda:self.label('OK')),('2 — INSUFFICIENT_SOLDER',lambda:self.label('INSUFFICIENT_SOLDER')),
            ('3 — UNCERTAIN',lambda:self.label('UNCERTAIN')),('Ảnh tiếp',lambda:self.move(1))]:
            b=QPushButton(text);b.clicked.connect(callback);buttons.addWidget(b)
        layout.addLayout(buttons);self.counts=QLabel();layout.addWidget(self.counts);self.setCentralWidget(central)
        self.shortcuts=[]
        for key,label in [('1','OK'),('2','INSUFFICIENT_SOLDER'),('3','UNCERTAIN')]:
            s=QShortcut(QKeySequence(key),self);s.activated.connect(lambda value=label:self.label(value));self.shortcuts.append(s)
        self.refresh()
    def error(self,e):QMessageBox.warning(self,'Chưa thực hiện được',str(e))
    def refresh(self):
        try:
            self.store=LabelStore(self.root)
            if self.store.needs_save:self.store.save()
            active=state(self.root);ref=active.get('reference');config=active.get('roi_config')
            n=len(read_rois(config,self.root)['rois']) if config else 0
            self.info.setText(f"Workspace riêng: {self.root}\nReference: {ref or 'CHƯA CHỌN — cần chụp PCB mới'}\nROI: {config or 'CHƯA TẠO'} | {n} chân hàn. Không có dữ liệu/ROI cầu hàn được dùng.")
            self.index=next((i for i,r in enumerate(self.store.rows) if not r['label']),0) if self.index is None else min(self.index,max(0,len(self.store.rows)-1))
            self.show_current()
        except Exception as e:self.error(e)
    def choose_source(self,title):
        path,_=QFileDialog.getOpenFileName(self,title,str(self.root/'sources'),'Camera BMP (*.bmp)')
        if not path:return None
        camera_source(path,self.root);return Path(path)
    def open_camera(self):
        if self.camera_process and self.camera_process.state()!=QProcess.NotRunning:
            QMessageBox.information(self,'Camera đang mở','Dùng cửa sổ chụp ảnh hiện có của nhánh mới.');return
        self.camera_process=QProcess(self);self.camera_process.setWorkingDirectory(str(ROOT))
        self.camera_process.errorOccurred.connect(lambda _:self.error('Không mở được công cụ camera. Chạy python src/capture_insufficient_solder_new.py để xem lỗi SDK.'))
        self.camera_process.finished.connect(self.camera_finished)
        self.camera_process.start(sys.executable,[str(ROOT/'src/capture_insufficient_solder_new.py'),'--root',str(self.root)])
    def camera_finished(self,code,*args):
        self.refresh()
        if code:self.error(bytes(self.camera_process.readAllStandardError()).decode('utf-8',errors='replace')[-2500:] or 'Công cụ camera kết thúc với lỗi SDK.')
    def reference(self):
        try:
            source=self.choose_source('Chọn ảnh camera PCB mới làm reference riêng')
            if source is None:return
            if QMessageBox.question(self,'Reference riêng','Tạo reference mới từ ảnh này? ROI phiên bản cũ vẫn giữ nguyên; cần vẽ ROI cho reference mới. Không tự gán nhãn OK.')!=QMessageBox.Yes:return
            create_reference(source,self.root);self.refresh()
        except Exception as e:self.error(e)
    def rois(self):
        try:
            ref=state(self.root).get('reference')
            if not ref:raise ValueError('Chọn reference mới trước')
            dialog=ROIEditor(self.root,ref,self);dialog.exec_();self.refresh()
        except Exception as e:self.error(e)
    def collect(self):
        try:
            config=state(self.root).get('roi_config')
            if not config:raise ValueError('Vẽ và lưu ROI trước khi tạo crop')
            source=self.choose_source('Chọn ảnh camera mới để tạo crop gán nhãn')
            if source is None:return
            dialog=AlignmentDialog(self.root,config,source,self)
            if dialog.exec_()!=QDialog.Accepted:return
            self.busy=True;self.centralWidget().setEnabled(False)
            self.worker=CropWorker(self.root,source,config,dialog.H,dialog.alignment,self)
            self.worker.ready.connect(self.cropped);self.worker.failed.connect(self.crop_failed);self.worker.start()
        except Exception as e:
            self.busy=False;self.centralWidget().setEnabled(True);self.error(e)
    def cropped(self,folder):
        self.worker.wait();self.busy=False;self.centralWidget().setEnabled(True);self.refresh()
        self.index=next((i for i,r in enumerate(self.store.rows) if not r['label']),0);self.show_current()
        QMessageBox.information(self,'Đã tạo batch chưa gán nhãn',str(folder)+'\nContact sheet: contact_sheet.jpg')
    def crop_failed(self,message):
        self.worker.wait();self.busy=False;self.centralWidget().setEnabled(True);self.error(message)
    def show_current(self):
        self.counts.setText(f"Tổng {len(self.store.rows)} crop | {self.store.counts()} | CSV: {self.store.path}")
        if not self.store.rows:self.heading.setText('Chưa có crop. Chụp ảnh → chọn reference → khoanh ROI → thêm ảnh/tạo crop.');return
        row=self.store.rows[self.index];self.view.show_crop(row['crop_path'])
        self.heading.setText(f"{self.index+1}/{len(self.store.rows)} | {Path(row['source_path']).name} | {row['roi_id']} | Nhãn: {row['label'] or 'CHƯA GÁN'}\n{row['crop_path']}")
    def move(self,delta):
        if self.store.rows:self.index=max(0,min(len(self.store.rows)-1,self.index+delta));self.show_current()
    def label(self,value):
        if self.busy or not self.store.rows:return
        try:self.store.label(self.index,value);self.move(1)
        except Exception as e:self.error(e)
    def report(self):
        try:QMessageBox.information(self,'Báo cáo',str(export_progress(self.root)))
        except Exception as e:self.error(e)
    def closeEvent(self,event):
        if self.busy:event.ignore();return
        if self.camera_process and self.camera_process.state()!=QProcess.NotRunning:
            QMessageBox.information(self,'Đóng camera trước','Đóng cửa sổ chụp ảnh của nhánh mới trước khi đóng workbench.');event.ignore();return
        event.accept()


def main():
    app=QApplication(sys.argv);configure_font(app);root=initialise()
    lock=QLockFile(str(root/'workbench.lock'));lock.setStaleLockTime(30000)
    if not lock.tryLock(100):raise RuntimeError('Workbench nhánh này đang mở')
    try:window=Workbench(root);window.show();app.exec_()
    finally:lock.unlock()


if __name__=='__main__':main()
