"""Mark the individual pad centers of the 25 Template Matching ROI pairs."""
import argparse
import csv
import io
from pathlib import Path
import sys

import cv2
import numpy as np
from PyQt5.QtCore import QIODevice, QPointF, QProcess, QRectF, QSaveFile, Qt
from PyQt5.QtGui import QColor, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QListWidget, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from bridge_alignment_4holes_4pads import frame
from experiment_pcb_direct_sift import bridge_rois, points
from experiment_template_matching import annotations
from pcb_sift_reference_experiment import APPROVED_ROI_SHA, NEW, ROI_FILE, ROOT, load, sha


RESULTS = ROOT/'results/template_matching_experiment'


def latest_run():
    for cfg in sorted(RESULTS.glob('rotation_templates_*/config.json'), reverse=True):
        if load(cfg).get('manual_centers') is None:
            return cfg.parent
    raise ValueError('Chưa có lượt Template Matching theo hướng để đánh dấu.')


class Canvas(QGraphicsView):
    def __init__(self, mark):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.mark = mark
        self.items = []
        self.pan = None

    def show_bmp(self, source, size):
        pixmap = QPixmap(str(source))
        if pixmap.isNull() or (pixmap.width(),pixmap.height()) != size:
            raise ValueError(f'Qt không mở được đúng kích thước BMP: {source.name}')
        self.scene().clear()
        self.items.clear()
        self.scene().addPixmap(pixmap)
        self.setSceneRect(0,0,*size)
        self.fit()

    def fit(self):
        self.fitInView(self.sceneRect(),Qt.KeepAspectRatio)

    def focus(self, polygon):
        if polygon is None:
            self.fit()
        else:
            lo=polygon.min(axis=0)-110
            hi=polygon.max(axis=0)+110
            rect=QRectF(QPointF(*lo),QPointF(*hi)).intersected(self.sceneRect())
            if not rect.isEmpty():
                self.fitInView(rect,Qt.KeepAspectRatio)

    def update_marks(self, recorded, polygon, hints, active):
        for item in self.items:
            self.scene().removeItem(item)
        self.items=[]
        if polygon is not None:
            pen=QPen(QColor('#ffba46'),2,Qt.DashLine)
            pen.setCosmetic(True)
            for a,b in zip(polygon,np.roll(polygon,-1,axis=0),strict=True):
                self.items.append(self.scene().addLine(*a,*b,pen))
            for pad,(x,y) in hints.items():
                if pad in recorded:
                    continue
                self.items.append(self.scene().addEllipse(x-15,y-15,30,30,pen))
                label=self.scene().addSimpleText(pad)
                label.setBrush(QColor('#ffba46'))
                label.setFlag(label.ItemIgnoresTransformations)
                label.setPos(x+18,y+15)
                self.items.append(label)
        for pad,xy in recorded.items():
            x,y=xy
            color=QColor('#ffba46' if pad==active else '#51ef73')
            pen=QPen(color,2)
            pen.setCosmetic(True)
            self.items.append(self.scene().addLine(x-12,y,x+12,y,pen))
            self.items.append(self.scene().addLine(x,y-12,x,y+12,pen))
            label=self.scene().addSimpleText(pad)
            label.setBrush(color)
            label.setFlag(label.ItemIgnoresTransformations)
            label.setPos(x+15,y-12)
            self.items.append(label)

    def wheelEvent(self,event):
        factor=1.22 if event.angleDelta().y()>0 else 1/1.22
        if .02<self.transform().m11()*factor<20:
            self.scale(factor,factor)
        event.accept()

    def mousePressEvent(self,event):
        if event.button()==Qt.MiddleButton:
            self.pan=event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button()==Qt.LeftButton:
            p=self.mapToScene(event.pos())
            if self.sceneRect().contains(p):
                self.mark(p)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self.pan is not None:
            delta=event.pos()-self.pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y())
            self.pan=event.pos()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MiddleButton:
            self.pan=None
            self.unsetCursor()
        else:
            super().mouseReleaseEvent(event)


class Window(QMainWindow):
    def __init__(self,run,csv_path):
        super().__init__()
        self.run=run
        self.csv_path=csv_path
        config=load(run/'config.json')
        if config['roi_sha256']!=APPROVED_ROI_SHA or sha(ROI_FILE.read_bytes())!=APPROVED_ROI_SHA:
            raise ValueError('Bộ tọa độ ROI không khớp thí nghiệm.')
        self.rois=bridge_rois(load(ROI_FILE))
        if [r['id'] for r in self.rois]!=config['roi_ids']:
            raise ValueError('Thứ tự 25 ROI không khớp thí nghiệm.')
        self.paths=[Path(p).resolve(strict=True) for p in config['sources']]
        self.ids=list(dict.fromkeys(p for r in self.rois for p in r['pad_ids']))
        self.points=annotations(csv_path,{p.name for p in self.paths},set(self.ids)) if csv_path.exists() else {}
        self.process=None
        self.slot=0
        self.guide=None
        self.setWindowTitle('Đánh dấu tâm pad · 25 ROI cầu hàn')
        self.resize(1320,850)
        layout=QVBoxLayout()
        frame_widget=QWidget()
        frame_widget.setLayout(layout)
        self.setCentralWidget(frame_widget)
        self.images=QComboBox()
        self.images.addItems([p.name for p in self.paths])
        layout.addWidget(self.images)
        hint=QLabel('Cuộn để zoom · Giữ chuột giữa để di chuyển · Chọn pad rồi bấm tâm trên BMP. '
                    'Khung vàng là vị trí chiếu gợi ý. Mỗi lần bấm sẽ lưu CSV.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        body=QHBoxLayout()
        self.list=QListWidget()
        self.list.setMinimumWidth(305)
        self.canvas=Canvas(self.mark)
        body.addWidget(self.list)
        body.addWidget(self.canvas,1)
        layout.addLayout(body,1)
        bar=QHBoxLayout()
        self.pad_buttons=[]
        for i in range(2):
            btn=QPushButton()
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked,index=i:self.choose_pad(index))
            self.pad_buttons.append(btn)
            bar.addWidget(btn)
        for label,callback in [('Xóa tâm đang chọn',self.erase),('Vừa ảnh',self.canvas.fit),
                               ('Zoom tới ROI',self.focus_roi),('ROI trước',lambda:self.move_roi(-1)),
                               ('ROI tiếp',lambda:self.move_roi(1))]:
            btn=QPushButton(label)
            btn.clicked.connect(callback)
            bar.addWidget(btn)
        self.evaluate_btn=QPushButton('Lưu và chạy đánh giá')
        self.evaluate_btn.clicked.connect(self.evaluate)
        bar.addWidget(self.evaluate_btn)
        layout.addLayout(bar)
        self.status=QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.images.currentIndexChanged.connect(self.change_image)
        self.list.currentRowChanged.connect(self.change_roi)
        self.change_image(0)

    @property
    def source(self):
        return self.paths[self.images.currentIndex()]

    @property
    def roi(self):
        return self.rois[max(0,self.list.currentRow())]

    def change_image(self,index):
        source=self.paths[index]
        gray,_=frame(source)
        self.size=gray.shape[::-1]
        for (name,pad),xy in self.points.items():
            if name==source.name and ((xy<0).any() or (xy>=self.size).any()):
                raise ValueError(f'Tọa độ {pad} nằm ngoài {name}.')
        self.canvas.show_bmp(source,self.size)
        self.guide=None
        report_path=self.run/source.stem/'rotation_000/report.json'
        if report_path.is_file():
            report=load(report_path)
            matrix=report.get('homography_to_reference')
            if report['status']=='PASS' and matrix is not None:
                # The SIFT transfer is only a visual hint. Never save its coordinates as labels.
                from pcb_sift_reference_experiment import reference_assets
                self.guide=np.linalg.solve(np.asarray(matrix),reference_assets()[4])
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems([r['id'] for r in self.rois])
        first=next((i for i,r in enumerate(self.rois)
                    if any((source.name,p) not in self.points for p in r['pad_ids'])),0)
        self.list.setCurrentRow(first)
        self.list.blockSignals(False)
        self.change_roi(first)
        if self.guide is None:
            self.status.setText(self.status.text()+' · Ảnh chưa có phép chiếu đáng tin cậy. Hãy định vị pad bằng mắt.')

    def polygon(self):
        return points(self.guide,self.roi['polygon_xy']) if self.guide is not None else None

    def focus_roi(self):
        self.canvas.focus(self.polygon())

    def change_roi(self,index):
        if index<0:
            return
        self.slot=next((i for i,p in enumerate(self.roi['pad_ids']) if (self.source.name,p) not in self.points),0)
        self.focus_roi()
        self.refresh()

    def move_roi(self,direction):
        self.list.setCurrentRow(min(24,max(0,self.list.currentRow()+direction)))

    def choose_pad(self,index):
        self.slot=index
        self.refresh()

    def refresh(self):
        name=self.source.name
        marked={pad:xy for (image,pad),xy in self.points.items() if image==name}
        for i,r in enumerate(self.rois):
            n=sum(p in marked for p in r['pad_ids'])
            self.list.item(i).setText(f'{i+1:02}/25   {r["id"]}   {"/".join(r["pad_ids"])}   {n}/2')
        for i,(btn,p) in enumerate(zip(self.pad_buttons,self.roi['pad_ids'],strict=True)):
            xy=marked.get(p)
            suffix=f'({xy[0]:.2f}, {xy[1]:.2f})' if xy is not None else 'chưa đánh dấu'
            btn.setText(f'{p}  {suffix}')
            btn.setChecked(i==self.slot)
        hints=({p:xy for p,xy in zip(self.roi['pad_ids'],points(self.guide,self.roi['pad_centers_xy']),strict=True)}
               if self.guide is not None else {})
        self.canvas.update_marks(marked,self.polygon(),hints,self.roi['pad_ids'][self.slot])
        done=sum(all(p in marked for p in r['pad_ids']) for r in self.rois)
        self.status.setText(f'{name} · {done}/25 cặp, {len(marked)}/{len(self.ids)} pad · '
                            f'Tổng {len(self.points)}/{len(self.paths)*len(self.ids)} pad · {self.csv_path}')
        self.evaluate_btn.setEnabled(bool(self.points) and self.process is None)

    def save(self):
        output=io.StringIO(newline='')
        writer=csv.DictWriter(output,fieldnames=['image','pad_id','x','y'])
        writer.writeheader()
        for source in self.paths:
            for p in self.ids:
                xy=self.points.get((source.name,p))
                writer.writerow(dict(image=source.name,pad_id=p,x=f'{xy[0]:.3f}' if xy is not None else '',
                                     y=f'{xy[1]:.3f}' if xy is not None else ''))
        self.csv_path.parent.mkdir(parents=True,exist_ok=True)
        payload=output.getvalue().encode('utf-8-sig')
        file=QSaveFile(str(self.csv_path))
        if not file.open(QIODevice.WriteOnly) or file.write(payload)!=len(payload) or not file.commit():
            raise OSError(file.errorString())

    def mark(self,point):
        if self.process is not None:
            return
        key=self.source.name,self.roi['pad_ids'][self.slot]
        previous=self.points.get(key)
        self.points[key]=np.array([min(point.x(),self.size[0]-1),min(point.y(),self.size[1]-1)])
        try:
            self.save()
        except OSError as exc:
            if previous is None:
                self.points.pop(key)
            else:
                self.points[key]=previous
            QMessageBox.warning(self,'Lỗi lưu CSV',str(exc))
            return
        if (self.source.name,self.roi['pad_ids'][1-self.slot]) not in self.points:
            self.slot=1-self.slot
        self.refresh()

    def erase(self):
        if self.process is not None:
            return
        key=self.source.name,self.roi['pad_ids'][self.slot]
        previous=self.points.pop(key,None)
        if previous is not None:
            try:
                self.save()
            except OSError as exc:
                self.points[key]=previous
                QMessageBox.warning(self,'Lỗi lưu CSV',str(exc))
        self.refresh()

    def evaluate(self):
        try:
            self.save()
        except OSError as exc:
            QMessageBox.warning(self,'Lỗi lưu CSV',str(exc))
            return
        process=QProcess(self)
        process.setWorkingDirectory(str(ROOT))
        process.setProgram(sys.executable)
        process.setArguments(['-B','-X','utf8',str(Path(__file__).with_name('experiment_template_matching.py')),
                              '--manual-centers',str(self.csv_path),*(str(p) for p in self.paths)])
        process.finished.connect(self.evaluation_done)
        process.errorOccurred.connect(self.evaluation_error)
        self.process=process
        self.refresh()
        self.status.setText('Đang chạy đánh giá offline…')
        process.start()

    def evaluation_error(self,error):
        if error==QProcess.FailedToStart and self.process is not None:
            message=self.process.errorString()
            self.process.deleteLater()
            self.process=None
            self.refresh()
            QMessageBox.warning(self,'Không chạy được đánh giá',message)

    def evaluation_done(self,code,exit_status):
        process=self.process
        stdout=bytes(process.readAllStandardOutput()).decode('utf-8','replace').splitlines()
        stderr=bytes(process.readAllStandardError()).decode('utf-8','replace')
        self.process=None
        process.deleteLater()
        self.refresh()
        if code==0 and exit_status==QProcess.NormalExit and stdout:
            self.status.setText(f'Đã lưu báo cáo đánh giá tại {stdout[0]}')
        else:
            QMessageBox.warning(self,'Đánh giá thất bại',stderr[-1600:] or '\n'.join(stdout[-4:]))

    def closeEvent(self,event):
        if self.process is not None:
            event.ignore()
            return
        super().closeEvent(event)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    app=QApplication(sys.argv[:1])
    run=(args.run or latest_run()).resolve(strict=True)
    output=(args.csv or run/'manual_centers.csv').resolve()
    if output==run/'manual_centers_blank.csv':
        parser.error('Hãy lưu nhãn riêng với CSV mẫu.')
    window=Window(run,output)
    window.show()
    window.focus_roi()
    sys.exit(app.exec_())


if __name__=='__main__':
    main()
