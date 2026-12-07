"""PyQt front end for roi_pad_geometry_review; never imports the camera GUI."""
import sys
from collections import Counter

import numpy as np
from PyQt5.QtCore import Qt, QPointF, QRectF, QLockFile
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF, QKeySequence
from PyQt5.QtWidgets import (QApplication, QComboBox, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QShortcut,
    QSplitter, QVBoxLayout, QWidget)

from roi_pad_geometry_review import ReviewStore, valid_pad
from label_bridge_candidates import configure_font


class PadView(QGraphicsView):
    """Pixmap is placed at its aligned-image origin; no display-coordinate writes."""
    def __init__(self, owner=None, editable=True):
        super().__init__()
        self.owner = owner
        self.editable = editable
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QColor('#222222'))
        self.setMinimumSize(340,300)
        self.setMouseTracking(True)
        self.panning = None
        self.box = QRectF()
        self.items = []

    def set_image(self, path, box):
        self.scene().clear()
        self.items = []
        pix = QPixmap(str(path))
        if pix.isNull():raise ValueError('Cannot read '+str(path))
        x,y,xx,yy = box
        self.box = QRectF(x,y,xx-x,yy-y)
        item = self.scene().addPixmap(pix)
        item.setPos(x,y)
        self.setSceneRect(self.box)
        self.resetTransform()
        self.fitInView(self.box,Qt.KeepAspectRatio)

    def redraw(self, roi, pads, draft=None, active=None):
        for item in self.items:self.scene().removeItem(item)
        self.items = []
        def polygon(points,color,width=1.5):
            pen = QPen(QColor(color),width)
            pen.setCosmetic(True)
            self.items.append(self.scene().addPolygon(QPolygonF([QPointF(*p) for p in points]),pen))
        polygon(roi['polygon_xy'],'#00ddff')
        for pid, nominal in zip(roi['pad_ids'],roi['pad_centers_xy']):
            x,y = nominal
            pen=QPen(QColor('#00ddff'));pen.setCosmetic(True)
            self.items.append(self.scene().addEllipse(x-3,y-3,6,6,pen))
            text=self.scene().addSimpleText(pid)
            text.setBrush(QColor('#00ddff'));text.setPos(x+5,y+5)
            self.items.append(text)
            pad=pads.get(pid,{})
            color='#00ff55' if pid!=active else '#ffff00'
            if pad.get('polygon_xy'):polygon(pad['polygon_xy'],color,2)
            if pad.get('center_xy'):
                x,y=pad['center_xy'];pen=QPen(QColor(color),2);pen.setCosmetic(True)
                self.items.append(self.scene().addLine(x-6,y,x+6,y,pen))
                self.items.append(self.scene().addLine(x,y-6,x,y+6,pen))
        if draft:
            pen=QPen(QColor('#ff55ff'),2);pen.setCosmetic(True)
            for a,b in zip(draft,draft[1:]):
                self.items.append(self.scene().addLine(*a,*b,pen))
            for x,y in draft:self.items.append(self.scene().addEllipse(x-2,y-2,4,4,pen))

    def wheelEvent(self,event):
        factor=1.25 if event.angleDelta().y()>0 else .8
        proposed=self.transform().m11()*factor
        if .05<=proposed<=40:self.scale(factor,factor)
        event.accept()

    def mousePressEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):
            self.panning=event.pos();self.setCursor(Qt.ClosedHandCursor);event.accept();return
        if event.button()==Qt.LeftButton and self.editable:
            point=self.mapToScene(event.pos())
            if self.box.contains(point):self.owner.clicked([point.x(),point.y()])
            event.accept();return
        super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self.panning is not None:
            delta=event.pos()-self.panning;self.panning=event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y())
            event.accept();return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):
            self.panning=None;self.unsetCursor();event.accept();return
        super().mouseReleaseEvent(event)


class ReviewWindow(QMainWindow):
    def __init__(self,store):
        super().__init__()
        self.store=store;self.draft=[];self.pad_index=0;self.mode='center'
        self.setWindowTitle('Rà soát hình học 43 ROI — KHÔNG gán nhãn cầu hàn')
        self.resize(1450,900)
        self.image_select=QComboBox()
        for im in store.images:self.image_select.addItem(im['id'])
        self.roi_select=QComboBox()
        for r in store.rois:self.roi_select.addItem(r['id']+(' — margin 2 px' if r['id'] in ('ROI_032','ROI_033') else ''))
        self.pad_select=QComboBox();self.pad_select.setMinimumWidth(145)
        self.mode_select=QComboBox();self.mode_select.addItems(['Đặt tâm: nhấp trái','Vẽ đường bao: nhấp các đỉnh, Enter để lưu'])
        self.header=QLabel();self.header.setWordWrap(True)
        self.state_label=QLabel();self.state_label.setWordWrap(True)
        self.query=PadView(self)
        self.reference=PadView(editable=False)
        left=QWidget();lv=QVBoxLayout(left);lv.addWidget(QLabel('REFERENCE — tâm/khung danh nghĩa cyan'));lv.addWidget(self.reference)
        right=QWidget();rv=QVBoxLayout(right);rv.addWidget(QLabel('ẢNH CẦN DUYỆT — vẽ tâm và toàn bộ đường bao pad thực tế'));rv.addWidget(self.query)
        splitter=QSplitter();splitter.addWidget(left);splitter.addWidget(right)
        content=QWidget();layout=QVBoxLayout(content)
        top=QHBoxLayout();top.addWidget(self.image_select,2);top.addWidget(self.roi_select);top.addWidget(self.pad_select);top.addWidget(self.mode_select,2)
        layout.addLayout(top);layout.addWidget(self.header);layout.addWidget(splitter,1);layout.addWidget(self.state_label)
        controls=QHBoxLayout()
        for label,callback in [
            ('Ảnh/ROI trước',lambda:self.navigate(-1)),('Ảnh/ROI tiếp',lambda:self.navigate(1)),
            ('Bỏ nét đang vẽ (Esc)',self.cancel_draft),('Lưu đường bao (Enter)',self.finish_polygon),
            ('Xóa pad đang chọn',self.clear_pad),('Xác nhận hai pad',self.confirm),
            ('UNKNOWN / không rõ',self.unknown),('Xuất báo cáo',self.export),
        ]:
            button=QPushButton(label);button.clicked.connect(callback);controls.addWidget(button)
        layout.addLayout(controls)
        layout.addWidget(QLabel('Lăn chuột: zoom. Giữ chuột phải/giữa: pan. Chọn pad → đặt tâm → nhấp từng đỉnh đường bao → Enter. '
                               'Không cần kéo chuột để vẽ thẳng. Cyan là ROI gốc; vàng/xanh là đánh dấu của bạn. Tự lưu sau mỗi thao tác hoàn tất.'))
        self.setCentralWidget(content)
        self.shortcuts=[]
        for key,cb in [('Return',self.finish_polygon),('Enter',self.finish_polygon),('Escape',self.cancel_draft)]:
            s=QShortcut(QKeySequence(key),self);s.activated.connect(cb);self.shortcuts.append(s)
        self.image_select.currentIndexChanged.connect(self.change)
        self.roi_select.currentIndexChanged.connect(self.change)
        self.pad_select.currentIndexChanged.connect(self.select_pad)
        self.mode_select.currentIndexChanged.connect(self.select_mode)
        self.load()

    def current(self):
        im=self.store.images[self.image_select.currentIndex()]
        roi=self.store.rois[self.roi_select.currentIndex()]
        state=self.store.data['images'][im['id']]
        return im,roi,state

    def change(self):
        # Draft points are saved separately to recover unfinished work per ROI/pad.
        self.load()

    def load(self):
        im,roi,state=self.current()
        self.pad_select.blockSignals(True);self.pad_select.clear();self.pad_select.addItems(roi['pad_ids'])
        self.pad_select.setCurrentIndex(min(self.pad_index,1));self.pad_select.blockSignals(False)
        self.pad_index=self.pad_select.currentIndex()
        context=im['contexts'][roi['id']];box=context['box_xyxy']
        self.query.set_image(self.store.batch/context['path'],box)
        # Extract reference display in memory; source image is never modified.
        pix=QPixmap(self.store.manifest['reference_path'])
        x,y,xx,yy=box
        self.reference.scene().clear();self.reference.items=[]
        item=self.reference.scene().addPixmap(pix.copy(x,y,xx-x,yy-y));item.setPos(x,y)
        self.reference.box=QRectF(x,y,xx-x,yy-y);self.reference.setSceneRect(self.reference.box)
        self.reference.resetTransform();self.reference.fitInView(self.reference.box,Qt.KeepAspectRatio)
        self.restore_draft();self.redraw()

    def select_pad(self,index):
        if index<0:return
        self.pad_index=index;self.restore_draft();self.redraw()

    def select_mode(self,index):
        self.mode='center' if index==0 else 'polygon';self.redraw()

    def restore_draft(self):
        _,roi,state=self.current()
        self.draft=list(state.get('drafts',{}).get(roi['pad_ids'][self.pad_index],[]))

    def save_draft(self):
        _,roi,state=self.current()
        state.setdefault('drafts',{})[roi['pad_ids'][self.pad_index]]=self.draft
        self.store.save()

    def clicked(self,point):
        im,roi,_=self.current();pid=roi['pad_ids'][self.pad_index]
        if self.mode=='center':self.store.set_pad(im['id'],pid,'center_xy',point)
        else:
            self.draft.append(point);self.save_draft()
        self.redraw()

    def finish_polygon(self):
        if not self.draft:return
        im,roi,state=self.current();pid=roi['pad_ids'][self.pad_index]
        pad=dict(state['pads'].get(pid,{}),polygon_xy=self.draft)
        if not valid_pad(pad,self.store.manifest['aligned_size']):
            QMessageBox.warning(self,'Chưa lưu đường bao','Đặt tâm trước; đường bao cần ít nhất 3 đỉnh, không tự cắt và phải bao quanh tâm.');return
        self.store.set_pad(im['id'],pid,'polygon_xy',list(self.draft))
        self.draft=[];self.save_draft();self.redraw()

    def cancel_draft(self):
        self.draft=[];self.save_draft();self.redraw()

    def clear_pad(self):
        im,roi,_=self.current();pid=roi['pad_ids'][self.pad_index]
        if QMessageBox.question(self,'Xóa annotation mới',f'Xóa tâm/đường bao {pid} trên ảnh này? Pad dùng chung trong các ROI liên quan.')!=QMessageBox.Yes:return
        self.store.set_pad(im['id'],pid,'center_xy',None)
        self.store.set_pad(im['id'],pid,'polygon_xy',[])
        self.cancel_draft()

    def confirm(self):
        im,roi,state=self.current()
        if any(state.get('drafts',{}).get(pid) for pid in roi['pad_ids']):
            QMessageBox.warning(self,'Còn đường bao chưa hoàn tất','Lưu đường bao bằng Enter hoặc bỏ nét đang vẽ trước khi xác nhận.');return
        try:self.store.status(im['id'],roi,'CONFIRMED')
        except ValueError as e:QMessageBox.warning(self,'Chưa đủ thông tin',str(e))
        self.redraw()

    def unknown(self):
        im,roi,_=self.current();self.store.status(im['id'],roi,'UNKNOWN','User cannot reliably determine pad geometry')
        self.redraw()

    def navigate(self,delta):
        index=self.image_select.currentIndex()*len(self.store.rois)+self.roi_select.currentIndex()+delta
        if not 0<=index<len(self.store.images)*len(self.store.rois):return
        self.image_select.blockSignals(True);self.roi_select.blockSignals(True)
        self.image_select.setCurrentIndex(index//len(self.store.rois));self.roi_select.setCurrentIndex(index%len(self.store.rois))
        self.image_select.blockSignals(False);self.roi_select.blockSignals(False);self.load()

    def redraw(self):
        im,roi,state=self.current();pid=roi['pad_ids'][self.pad_index]
        self.query.redraw(roi,state['pads'],self.draft,pid)
        self.reference.redraw(roi,{})
        counts=Counter(x['status'] for x in state['rois'].values())
        self.header.setText(f"{im['id']} | {im['role']} | SIFT {im['sift']['support_fraction']:.2%} (chỉ chẩn đoán)\n"
                            f"{roi['id']} | {', '.join(roi['pad_ids'])} | margin danh nghĩa {roi['context_margin_px']} px | "
                            f"tọa độ ảnh aligned {self.store.manifest['aligned_size']} | 64 px ngữ cảnh quanh ROI")
        complete=[p for p in roi['pad_ids'] if valid_pad(state['pads'].get(p,{}),self.store.manifest['aligned_size'])]
        self.state_label.setText(f"Hình học ROI: {state['rois'][roi['id']]['status']} | Pad đủ tâm + đường bao: {', '.join(complete) or 'chưa có'} | "
                                 f"Ảnh này: {counts['CONFIRMED']}/43 xác nhận, {counts['UNKNOWN']} UNKNOWN, {counts['UNREVIEWED']} chưa duyệt. "
                                 f"{len(self.draft)} đỉnh nháp đã lưu. Không suy ra OK/BRIDGE.")

    def export(self):
        try:
            folder=self.store.export();QMessageBox.information(self,'Đã xuất báo cáo',str(folder))
        except Exception as e:QMessageBox.critical(self,'Xuất báo cáo thất bại',str(e))

    def closeEvent(self,event):
        try:
            self.store.save();self.store.export();event.accept()
        except Exception as e:
            QMessageBox.critical(self,'Chưa thể lưu',str(e));event.ignore()


def launch(batch):
    app=QApplication.instance() or QApplication(sys.argv)
    configure_font(app)
    # One editor per batch prevents two annotation sessions overwriting one another.
    lock=QLockFile(str(batch/'review.lock'));lock.setStaleLockTime(30000)
    if not lock.tryLock(100):raise RuntimeError('Batch đang mở trong một công cụ khác')
    store=ReviewStore(batch)
    window=ReviewWindow(store)
    window.show()
    # Resume at first unreviewed ROI rather than always starting over.
    for i,im in enumerate(store.images):
        pending=next((j for j,r in enumerate(store.rois) if store.data['images'][im['id']]['rois'][r['id']]['status']=='UNREVIEWED'),None)
        if pending is not None:
            window.image_select.setCurrentIndex(i);window.roi_select.setCurrentIndex(pending);break
    app.exec_()
    lock.unlock()
