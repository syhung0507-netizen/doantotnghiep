"""Standalone manual correspondence GUI. Default resumes the latest session.

python src/align_pcb_manual_points.py
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QPointF, QRectF, QEvent, QLockFile,QThread,pyqtSignal
from PyQt5.QtGui import QColor,QPainter,QPen,QPixmap,QPolygonF,QKeySequence,QImage
from PyQt5.QtWidgets import (QApplication,QCheckBox,QGraphicsItem,QGraphicsScene,QGraphicsView,
    QHBoxLayout,QHeaderView,QLabel,QMainWindow,QMessageBox,QPushButton,QShortcut,QSplitter,
    QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget,QDialog,QDialogButtonBox)

from pcb_manual_correspondence import PointStore,SESSIONS,new_session,solve,export_result
from label_bridge_candidates import configure_font
from pcb_manual_hole_snap import snap_hole,HoleSnapError
from pcb_manual_independent_verification import solve_four_holes,check_store,attach

COLORS=['#ffff00','#ff66ff','#00ffff','#66ff66','#ff9933','#88aaff']


class ImageView(QGraphicsView):
    def __init__(self,owner,side,path):
        super().__init__();self.owner=owner;self.side=side;self.pan=None;self.decorations=[]
        self.setScene(QGraphicsScene(self));pixmap=QPixmap(path)
        if pixmap.isNull():raise ValueError('Cannot load '+path)
        self.scene().addPixmap(pixmap);self.image_size=(pixmap.width(),pixmap.height())
        self.setSceneRect(QRectF(0,0,*self.image_size));self.setMinimumSize(380,340)
        self.setBackgroundBrush(QColor('#222222'));self.setRenderHint(QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.horizontalScrollBar().valueChanged.connect(lambda _:owner.update_links())
        self.verticalScrollBar().valueChanged.connect(lambda _:owner.update_links())

    def fit(self):self.resetTransform();self.fitInView(self.sceneRect(),Qt.KeepAspectRatio)

    def wheelEvent(self,event):
        factor=1.25 if event.angleDelta().y()>0 else .8
        if .03<=self.transform().m11()*factor<=32:self.scale(factor,factor)
        self.owner.update_links();event.accept()

    def mousePressEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):
            self.pan=event.pos();self.setCursor(Qt.ClosedHandCursor);event.accept();return
        if event.button()==Qt.LeftButton:
            point=self.mapToScene(event.pos());x,y=point.x(),point.y();w,h=self.image_size
            if 0<=x<=w-1 and 0<=y<=h-1:self.owner.selected(self.side,[x,y])
            event.accept();return
        super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self.pan is not None:
            delta=event.pos()-self.pan;self.pan=event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y())
            event.accept();return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if event.button() in (Qt.RightButton,Qt.MiddleButton):self.pan=None;self.unsetCursor();event.accept();return
        super().mouseReleaseEvent(event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.owner.update_links()

    def redraw(self,points,rois,result,show_rois):
        for item in self.decorations:self.scene().removeItem(item)
        self.decorations=[]
        if show_rois:
            for roi in rois:
                if self.side=='reference':polygon=roi['polygon_xy'];color=QColor('#00bbdd')
                elif result is not None:
                    row=next(r for r in result['rois'] if r['roi_id']==roi['id'])
                    polygon=row['polygon_target_xy'];color=QColor('#33cc55') if row['status']=='INDEPENDENT_GEOMETRY_CONFIRMED' else QColor('#ffaa00') if row['all_corners_inside_target'] else QColor('#ff3333')
                else:continue
                pen=QPen(color,1.5);pen.setCosmetic(True)
                item=self.scene().addPolygon(QPolygonF([QPointF(*p) for p in polygon]),pen)
                self.decorations.append(item)
                label=self.scene().addSimpleText(roi['id'].split('_')[1]);label.setBrush(color)
                label.setFlag(QGraphicsItem.ItemIgnoresTransformations,True)
                center=np.mean(polygon,axis=0);label.setPos(float(center[0]),float(center[1]));self.decorations.append(label)
        independent=result.get('independent_verification') if result else None
        if independent and self.owner.show_verification.isChecked():
            from pcb_manual_correspondence import project
            for region in independent['regions']:
                x,y,xx,yy=region['box_reference_xyxy'];polygon=np.array([[x,y],[xx,y],[xx,yy],[x,yy]],float)
                if self.side=='target':polygon=project(polygon,np.asarray(result['H_reference_to_target']))
                color=QColor({'PASS':'#33dd55','FAIL':'#ff3333','UNCERTAIN':'#ffbb44'}[region['status']])
                pen=QPen(color,1.5,Qt.DashLine);pen.setCosmetic(True)
                self.decorations.append(self.scene().addPolygon(QPolygonF([QPointF(*p) for p in polygon]),pen))
                label=self.scene().addSimpleText(region['id']+' '+region['status']);label.setBrush(color)
                label.setFlag(QGraphicsItem.ItemIgnoresTransformations,True);label.setPos(*polygon[0]);self.decorations.append(label)
        for i,pair in enumerate(points):
            xy=pair.get(self.side)
            if xy is None:continue
            color=QColor(COLORS[i]);pen=QPen(color,2);pen.setCosmetic(True)
            evidence=pair.get(self.side+'_selection',{}).get('fit')
            if evidence:
                angles=np.linspace(0,2*np.pi,73);radii=np.array(evidence['radius_axes_xy'])
                theta=np.deg2rad(evidence['ellipse_angle_deg']);R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                ring=(np.column_stack([np.cos(angles),np.sin(angles)])*radii)@R.T+xy
                boundary=self.scene().addPolygon(QPolygonF([QPointF(*p) for p in ring]),pen)
                self.decorations.append(boundary)
                clicked=evidence['click_xy'];guide=QPen(QColor('#bbbbbb'),1,Qt.DashLine);guide.setCosmetic(True)
                self.decorations.append(self.scene().addLine(*clicked,*xy,guide))
            item=self.scene().addEllipse(-6,-6,12,12,pen)
            item.setFlag(QGraphicsItem.ItemIgnoresTransformations,True);item.setPos(*xy);item.setZValue(10)
            text=self.scene().addSimpleText(str(i+1));text.setBrush(color)
            text.setFlag(QGraphicsItem.ItemIgnoresTransformations,True);text.setPos(*xy);text.setZValue(11)
            self.decorations.extend([item,text])


class PairLinks(QWidget):
    def __init__(self,owner,parent):
        super().__init__(parent);self.owner=owner
        self.setAttribute(Qt.WA_TransparentForMouseEvents,True)
        self.setAttribute(Qt.WA_NoSystemBackground,True)

    def paintEvent(self,event):
        if not self.owner.show_links.isChecked():return
        painter=QPainter(self);painter.setRenderHint(QPainter.Antialiasing)
        for i,p in enumerate(self.owner.store.points):
            endpoints=[]
            for side,view in [('reference',self.owner.left),('target',self.owner.right)]:
                xy=p.get(side)
                if xy is None:break
                position=view.mapFromScene(QPointF(*xy))
                if not view.viewport().rect().contains(position):break
                endpoints.append(self.mapFromGlobal(view.viewport().mapToGlobal(position)))
            if len(endpoints)==2:
                color=QColor(COLORS[i]);color.setAlpha(140)
                painter.setPen(QPen(color,1.2,Qt.DashLine));painter.drawLine(*endpoints)


class HoleConfirmDialog(QDialog):
    def __init__(self,gray,fit,parent=None):
        super().__init__(parent);self.setWindowTitle('Kiểm tra tâm lỗ — chỉ dùng khi đúng lỗ mong muốn')
        x,y,xx,yy=fit['local_box_xyxy'];preview=cv2.cvtColor(gray[y:yy,x:xx],cv2.COLOR_GRAY2BGR)
        center=np.asarray(fit['center_xy'])-[x,y];clicked=np.asarray(fit['click_xy'])-[x,y]
        ellipse=(tuple(map(float,center)),tuple(float(v*2) for v in fit['radius_axes_xy']),fit['ellipse_angle_deg'])
        cv2.ellipse(preview,ellipse,(0,230,0),2)
        cv2.drawMarker(preview,tuple(np.rint(center).astype(int)),(0,255,0),cv2.MARKER_CROSS,22,2)
        cv2.drawMarker(preview,tuple(np.rint(clicked).astype(int)),(0,255,255),cv2.MARKER_TILTED_CROSS,16,2)
        rgb=cv2.cvtColor(preview,cv2.COLOR_BGR2RGB)
        qimage=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format_RGB888).copy()
        label=QLabel();label.setPixmap(QPixmap.fromImage(qimage).scaled(580,580,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        text=QLabel(f"Xanh: biên/tâm fit. Vàng: chỗ bạn nhấp.\nTâm ảnh gốc ({fit['center_xy'][0]:.2f}, {fit['center_xy'][1]:.2f}); "
            f"lệch lần nhấp {fit['click_to_center_distance_px']:.2f} px.\n{fit['threshold_count']} ngưỡng hỗ trợ; "
            f"tâm dao động tối đa {fit['max_center_spread_px']:.2f} px.\n"
            'Chỉ nhận nếu đúng lỗ và tâm nằm đúng giữa vòng. Ổn định fit không phải bảo đảm chính xác tuyệt đối.')
        text.setWordWrap(True)
        buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText('Dùng tâm này');buttons.button(QDialogButtonBox.Cancel).setText('Chọn lại')
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject)
        layout=QVBoxLayout(self);layout.addWidget(label);layout.addWidget(text);layout.addWidget(buttons)


class IndependentWorker(QThread):
    ready=pyqtSignal(object,object)
    failed=pyqtSignal(str)
    def __init__(self,store,result,parent=None):
        super().__init__(parent);self.store=copy.copy(store);self.store.points=copy.deepcopy(store.points);self.result=copy.deepcopy(result)
    def run(self):
        try:
            cv2.setNumThreads(4);report,assets=check_store(self.store,self.result);self.ready.emit(report,assets)
        except Exception as e:self.failed.emit(str(e))


class ManualWindow(QMainWindow):
    def __init__(self,store):
        super().__init__();self.store=store;self.result=None;self.edit=None;self.history=[];self.links=None
        self.verification_assets=None;self.busy=False;self.worker=None
        self.setWindowTitle('Căn chỉnh PCB bằng điểm tương ứng — OFFLINE / KIỂM CHỨNG HÌNH HỌC ROI')
        self.resize(1540,1000)
        self.status=QLabel();self.status.setWordWrap(True)
        self.gray_images={}
        self.snap_holes=QCheckBox('Tìm và xác nhận tâm lỗ quanh lần nhấp (4 cặp)')
        self.snap_holes.setChecked(not store.points or any(p.get('reference_selection',{}).get('mode')=='verified_local_hole' for p in store.points))
        self.help=QLabel('Nhấp TRÁI ảnh chuẩn → nhấp TRÁI ảnh mới cho cùng chi tiết. Chọn 4–6 cặp phân bố khắp PCB. '
            'Tránh mối hàn, tem, vùng phản sáng. Lăn chuột zoom; giữ chuột phải/giữa để pan. Ưu tiên 6 cặp.')
        self.help.setWordWrap(True)
        self.left=ImageView(self,'reference',store.manifest['reference_path'])
        self.right=ImageView(self,'target',store.manifest['target_path'])
        self.split=QSplitter()
        for title,view in [('Ảnh CHUẨN — 2467×2467, 43 ROI cố định',self.left),
                           ('Ảnh MỚI — '+Path(store.manifest['target_path']).name,self.right)]:
            widget=QWidget();layout=QVBoxLayout(widget);layout.addWidget(QLabel(title));layout.addWidget(view);self.split.addWidget(widget)
        self.show_rois=QCheckBox('Hiện 43 ROI');self.show_rois.setChecked(True)
        self.show_links=QCheckBox('Nối cặp điểm');self.show_links.setChecked(True)
        self.show_verification=QCheckBox('Vùng kiểm chứng');self.show_verification.setChecked(True)
        self.table=QTableWidget(0,5);self.table.setHorizontalHeaderLabels(['Cặp','Ảnh chuẩn (x,y)','Ảnh mới (x,y)','RANSAC','Sai số ảnh mới (px)'])
        self.table.setSelectionBehavior(QTableWidget.SelectRows);self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMaximumHeight(175)
        self.table.setStyleSheet('QTableWidget { background:#242424; color:white; gridline-color:#555; }')
        central=QWidget();layout=QVBoxLayout(central);layout.addWidget(self.help);layout.addWidget(self.status)
        layout.addWidget(self.split,1);layout.addWidget(self.table)
        buttons=QHBoxLayout()
        for title,callback in [('Chọn lại điểm CHUẨN',lambda:self.begin_edit('reference')),('Chọn lại điểm MỚI',lambda:self.begin_edit('target')),
            ('Xóa cặp đang chọn',self.delete_pair),('Hoàn tác (Ctrl+Z)',self.undo),('Xóa tất cả',self.clear),
            ('Vừa ảnh',self.fit),('Tính H / xem overlay',self.compute),('Xuất kết quả và đóng',self.export)]:
            button=QPushButton(title);button.clicked.connect(callback);buttons.addWidget(button)
        layout.addLayout(buttons)
        toggles=QHBoxLayout();toggles.addWidget(self.snap_holes);toggles.addWidget(self.show_rois);toggles.addWidget(self.show_links);toggles.addWidget(self.show_verification)
        toggles.addWidget(QLabel('Cam = chưa xác nhận; xanh = đủ bằng chứng hình học. Không phải nhãn cầu hàn.'))
        layout.addLayout(toggles);self.setCentralWidget(central)
        # A QWidget parented directly to QSplitter becomes another pane. Keep
        # the transparent link layer on the central widget instead.
        self.links=PairLinks(self,central);self.split.installEventFilter(self)
        self.show_rois.toggled.connect(self.refresh);self.show_links.toggled.connect(self.update_links)
        self.show_verification.toggled.connect(self.refresh)
        self.snap_holes.toggled.connect(self.update_mode)
        self.shortcut=QShortcut(QKeySequence('Ctrl+Z'),self);self.shortcut.activated.connect(self.undo)
        self.update_mode();self.refresh()

    def update_links(self,*args):
        if self.links is not None:
            self.links.setGeometry(self.split.geometry());self.links.raise_();self.links.update()

    def eventFilter(self,obj,event):
        if obj is self.split and event.type() in (QEvent.Resize,QEvent.Move):self.update_links()
        return super().eventFilter(obj,event)

    def fit(self):self.left.fit();self.right.fit();self.update_links()

    def checkpoint(self):
        self.history.append(copy.deepcopy(self.store.points));self.result=None

    def changed(self):self.result=None;self.verification_assets=None;self.store.save();self.refresh()

    def update_mode(self,*args):
        if self.snap_holes.isChecked():
            self.help.setText('Nhấp GẦN tâm lỗ trên ảnh chuẩn → kiểm tra biên/tâm xanh và bấm Dùng tâm này → chọn cùng lỗ trên ảnh mới. '
                'Lặp đủ 4 cặp lỗ; nếu không chắc, Chọn lại. Tắt chế độ này để chọn thêm 2 góc đường mạch thủ công. '
                'Lăn chuột zoom; giữ chuột phải/giữa để pan.')
        else:
            self.help.setText('Chế độ điểm thủ công: ảnh chuẩn → cùng chi tiết trên ảnh mới, tối đa 6 cặp. '
                'Tránh mối hàn, tem, phản sáng. Các điểm cũ được giữ nguyên, không tự gắn nhãn là tâm lỗ đã xác nhận.')
        self.refresh()

    def confirm_hole(self,side,fit):
        return HoleConfirmDialog(self.gray_images[side],fit,self).exec_()==QDialog.Accepted

    def prepare_selection(self,side,xy):
        if not self.snap_holes.isChecked():return xy,dict(mode='manual')
        if side not in self.gray_images:
            self.gray_images[side]=cv2.imread(self.store.manifest[side+'_path'],0)
        try:
            fit=snap_hole(self.gray_images[side],xy)
        except (HoleSnapError,ValueError,cv2.error) as e:
            self.status.setText('Không nhận điểm: '+str(e))
            QMessageBox.warning(self,'Chọn lại gần lỗ vít',str(e));return None,None
        if not self.confirm_hole(side,fit):
            self.status.setText('Chưa nhận tâm. Hãy nhấp lại gần đúng lỗ.');return None,None
        fit['operator_confirmed']=True
        return fit['center_xy'],dict(mode='verified_local_hole',fit=fit)

    def selected(self,side,xy):
        if self.busy:return
        points=self.store.points
        if self.edit is not None:
            row,expected=self.edit
            if side!=expected:self.status.setText('Đang chọn lại điểm bên '+expected+'.');return
            xy,selection=self.prepare_selection(side,xy)
            if xy is None:return
            for i,p in enumerate(points):
                if i!=row and p.get(side) is not None and np.linalg.norm(np.asarray(p[side])-xy)<8:
                    self.status.setText('Tâm này trùng điểm đã chọn. Hãy chọn đúng lỗ khác.');return
            self.checkpoint();points[row][side]=xy;points[row][side+'_selection']=selection;self.edit=None;self.changed();return
        pending=bool(points and points[-1].get('target') is None)
        expected='target' if pending else 'reference'
        if side!=expected:
            self.status.setText('Hãy nhấp '+('ảnh MỚI bên phải để hoàn tất cặp.' if pending else 'ảnh CHUẨN bên trái trước.'));return
        if not pending and len(points)>=6:
            self.status.setText('Đã đủ 6 cặp; chọn hàng và dùng nút chọn lại/xóa để sửa.');return
        xy,selection=self.prepare_selection(side,xy)
        if xy is None:return
        for p in points:
            if p.get(side) is not None and np.linalg.norm(np.asarray(p[side])-xy)<8:
                self.status.setText('Điểm quá gần điểm đã chọn (<8 px ảnh gốc); hãy chọn chi tiết khác.');return
        self.checkpoint()
        if pending:points[-1]['target']=xy;points[-1]['target_selection']=selection
        else:points.append(dict(reference=xy,target=None,reference_selection=selection))
        self.changed()

    def begin_edit(self,side):
        row=self.table.currentRow()
        if row<0:self.status.setText('Chọn một hàng trong bảng điểm trước.');return
        self.edit=(row,side)
        self.status.setText(f'Chọn lại điểm {row+1} trên '+('ảnh CHUẨN.' if side=='reference' else 'ảnh MỚI.'))

    def delete_pair(self):
        row=self.table.currentRow()
        if row<0:return
        self.checkpoint();self.store.points.pop(row);self.edit=None;self.changed()

    def undo(self):
        if self.busy:return
        if self.history:self.store.points=self.history.pop();self.edit=None;self.changed()

    def clear(self):
        if QMessageBox.question(self,'Xóa các điểm của phiên này','Xóa tất cả cặp điểm? Ảnh gốc không bị thay đổi.')!=QMessageBox.Yes:return
        self.checkpoint();self.store.points=[];self.edit=None;self.changed()

    def refresh(self,*args):
        points=self.store.points;self.table.setRowCount(len(points))
        for i,p in enumerate(points):
            metrics=next((p for p in self.result['points'] if p['id']==i+1),None) if self.result else None
            values=[str(i+1),', '.join(f'{v:.2f}' for v in p['reference']),
                ', '.join(f'{v:.2f}' for v in p['target']) if p.get('target') else 'CHỜ CHỌN',
                ('INLIER' if metrics['ransac_inlier'] else 'LOẠI') if metrics else ('KHÔNG FIT' if self.result else ''),
                f"{metrics['forward_error_target_px']:.3f}" if metrics else '']
            for j,value in enumerate(values):
                item=QTableWidgetItem(value);item.setForeground(QColor(COLORS[i]));self.table.setItem(i,j,item)
        for view in [self.left,self.right]:view.redraw(points,self.store.document['rois'],self.result,self.show_rois.isChecked())
        count=sum(p.get('target') is not None for p in points)
        if self.result:
            r=self.result
            independent=r.get('independent_verification');extra=''
            if independent:
                fmt=lambda v:'N/A' if v is None else f'{v:.2f}'
                extra=f" Kiểm chứng {independent['counts']}; median/max {fmt(independent['median_error_reference_px'])}/{fmt(independent['max_error_reference_px'])} px reference. "
            self.status.setText(f"{r['inlier_count']}/{r['point_count']} điểm fit inlier; sai số tại điểm fit {r['median_inlier_error_target_px']:.3f} px (không phải kiểm chứng). "+
                ('43 ROI có bằng chứng hình học độc lập. ' if independent and independent['all_43_independently_confirmed'] else 'ROI CHƯA XÁC NHẬN. ')+extra+(' | '.join(r['warnings']) or 'Vẫn cần duyệt overlay từng vùng.'))
        else:
            progress=(f'{self.verified_hole_pair_count()}/4 cặp lỗ xác nhận; {count}/6 tổng cặp. ' if self.snap_holes.isChecked() else f'{count}/6 cặp đầy đủ. ')
            self.status.setText(progress+('Chọn điểm ảnh MỚI cho cặp cuối.' if points and points[-1].get('target') is None else 'Chọn điểm tiếp theo trên ảnh CHUẨN.'))
        self.update_links()

    def compute(self):
        if self.busy:return
        try:
            self.edit=None
            self.check_hole_pairs()
            self.result=solve_four_holes(self.store) if self.snap_holes.isChecked() else solve(self.store.points,self.store.manifest['sizes']['reference'],self.store.manifest['sizes']['target'],self.store.document['rois'])
            self.verification_assets=None
            self.refresh()
            self.busy=True;self.centralWidget().setEnabled(False)
            self.status.setText('Đang kiểm chứng cấu trúc độc lập — giữ nguyên H từ điểm fit, không dùng sai số 0 px để xác nhận ROI…')
            self.worker=IndependentWorker(self.store,self.result,self)
            self.worker.ready.connect(self.verification_ready);self.worker.failed.connect(self.verification_failed);self.worker.start()
        except Exception as e:
            self.busy=False;self.centralWidget().setEnabled(True)
            self.result=None;self.verification_assets=None;self.refresh();QMessageBox.warning(self,'Chưa tính được homography',str(e))

    def verification_ready(self,report,assets):
        self.worker.wait();self.busy=False;self.centralWidget().setEnabled(True)
        try:attach(self.result,report);self.verification_assets=assets;self.refresh()
        except Exception as e:self.verification_failed(str(e))

    def verification_failed(self,message):
        if self.worker:self.worker.wait()
        self.busy=False;self.centralWidget().setEnabled(True);self.verification_assets=None
        if self.result:self.result['independent_verification_error']=message
        self.refresh();self.status.setText('Kiểm chứng độc lập thất bại; ROI CHƯA XÁC NHẬN. '+message)

    def export(self):
        if self.result is None:
            QMessageBox.warning(self,'Chưa có phép biến đổi','Hoàn tất điểm và bấm Tính H / xem overlay trước.');return
        try:
            self.check_hole_pairs()
            self.store.save();folder=export_result(self.store,self.result,self.verification_assets)
            QMessageBox.information(self,'Đã xuất — dừng để kiểm tra',str(folder)+'\n\nROI vẫn CHƯA XÁC NHẬN. Công cụ sẽ đóng.');self.close()
        except Exception as e:QMessageBox.critical(self,'Không thể xuất',str(e))

    def check_hole_pairs(self):
        if not self.snap_holes.isChecked():return
        if self.verified_hole_pair_count()<4:raise ValueError('Cần đủ 4 cặp tâm lỗ đã fit và được bạn xác nhận trên CẢ HAI ảnh. Điểm thủ công cũ không tự được coi là tâm lỗ.')

    def verified_hole_pair_count(self):
        return sum(all(p.get(side+'_selection',{}).get('mode')=='verified_local_hole'
                         and p.get(side+'_selection',{}).get('fit',{}).get('operator_confirmed')
                         and p.get(side+'_selection',{}).get('fit',{}).get('fitted_center_verified')
                         and not p.get(side+'_selection',{}).get('fit',{}).get('raw_hough_fallback',True)
                         and p.get(side) is not None
                         and np.allclose(p[side],p[side+'_selection']['fit']['center_xy'],atol=1e-6)
                         for side in ['reference','target']) for p in self.store.points)

    def closeEvent(self,event):
        if self.busy:
            self.status.setText('Đang kiểm chứng, vui lòng chờ hoàn tất trước khi đóng.');event.ignore();return
        try:self.store.save();event.accept()
        except Exception as e:QMessageBox.critical(self,'Lưu điểm thất bại',str(e));event.ignore()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path);parser.add_argument('--new',action='store_true')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    if args.session and args.new:parser.error('--session and --new cannot be combined')
    sessions=sorted(p.parent for p in SESSIONS.glob('session_*/manifest.json'))
    folder=args.session.resolve() if args.session else new_session() if args.new or not sessions else sessions[-1]
    if args.verify_only:
        cv2.setNumThreads(4);store=PointStore(folder);result=solve_four_holes(store)
        report,assets=check_store(store,result);attach(result,report)
        output=export_result(store,result,assets)
        print('OUTPUT',output);print('REGIONS',report['counts']);print('MEDIAN/MAX REF',report['median_error_reference_px'],report['max_error_reference_px'])
        print('43 CONFIRMED',report['all_43_independently_confirmed']);return
    if args.prepare_only:
        store=PointStore(folder);store.save();print(folder);return
    app=QApplication.instance() or QApplication(sys.argv);configure_font(app)
    lock=QLockFile(str(folder/'manual_points.lock'));lock.setStaleLockTime(30000)
    if not lock.tryLock(100):raise RuntimeError('Phiên này đang mở trong một cửa sổ khác.')
    try:
        store=PointStore(folder);window=ManualWindow(store);window.show();app.processEvents();window.fit();app.exec_()
    finally:lock.unlock()


if __name__=='__main__':main()
