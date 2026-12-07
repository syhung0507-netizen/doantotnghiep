"""Standalone manual crop labeler. No camera, inference, image writes or moves."""

import argparse
import csv
import hashlib
import io
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PyQt5.QtCore import Qt, QLockFile
from PyQt5.QtGui import QFont, QFontDatabase, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QButtonGroup, QGraphicsScene, QGraphicsView, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QShortcut, QSizePolicy, QVBoxLayout, QWidget,
)

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_IMAGES=ROOT/'datasets/pcb_pairs_v2/crops/BRIDGE_candidates/bridge_candidates_20261030_203735_941265_121dd8ab'
NEW_IMAGES=ROOT/'datasets/pcb_pairs_v2/crops/BRIDGE_candidates/bridge_candidates_20261103_003845_616264_b57bb797'
BATCHES={'old':DEFAULT_IMAGES,'new':NEW_IMAGES}
LABEL_ROOT=ROOT/'datasets/pcb_pairs_v2/annotations/manual_labels'
LABELS=('OK','BRIDGE','UNCERTAIN')
FIELDS=('sample_id','pcb','roi_id','crop_path','crop_sha256','label','labeled_at')


def configure_font(app):
    # Qt's offscreen backend on Windows may not enumerate system fonts.
    # Load an installed font explicitly so both previews and desktop text render.
    if not QFontDatabase().families():
        fonts=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
        for name in ('segoeui.ttf','arial.ttf'):
            path=fonts/name
            if path.is_file():
                font_id=QFontDatabase.addApplicationFont(str(path))
                if font_id>=0:
                    app.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0],10))
                    break


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_inputs(batch=None,images=None,labels=None):
    if batch is not None and images is not None:
        raise ValueError('Choose --batch or --images, not both.')
    images=Path(images) if images is not None else BATCHES[batch or 'old']
    labels=Path(labels) if labels is not None else LABEL_ROOT/images.name/'labels.csv'
    return images,labels


class LabelStore:
    """A locked, atomic CSV; image files are only ever read."""

    def __init__(self, images, csv_path):
        self.images=Path(images).resolve(strict=True)
        self.csv_path=Path(csv_path).resolve()
        if self.csv_path.suffix.lower()!='.csv' or self.csv_path.is_relative_to(self.images):
            raise ValueError('CSV must be outside the image directory and have a .csv extension.')
        files=sorted(self.images.glob('PCB_*/ROI_*.png'))
        if not files:
            raise ValueError('No PCB_*/ROI_*.png crops found.')
        expected={DEFAULT_IMAGES.resolve():129,NEW_IMAGES.resolve():172}.get(self.images)
        if expected is not None and len(files)!=expected:
            raise ValueError(f'Expected {expected} crops, found {len(files)}.')
        self.rows=[]
        self.paths=[]
        for path in files:
            try:
                display_path=str(path.relative_to(ROOT))
            except ValueError:
                display_path=str(path)
            self.paths.append(path)
            self.rows.append(dict(sample_id=f'{path.parent.name}__{path.stem}',
                pcb=path.parent.name,roi_id=path.stem,crop_path=display_path,
                crop_sha256=digest(path),label='',labeled_at=''))
        self.csv_path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=QLockFile(str(self.csv_path)+'.lock')
        self.lock.setStaleLockTime(0)
        if not self.lock.tryLock(0):
            raise RuntimeError('CSV đang được mở bởi một phiên gán nhãn khác. Hãy đóng phiên đó trước.')
        self._last_hash=None
        self._backed_up=False
        try:
            if self.csv_path.exists():
                self._load()
            else:
                self._write(self.rows)
        except Exception:
            self.close()
            raise

    def close(self):
        self.lock.unlock()

    def _load(self):
        raw=self.csv_path.read_bytes()
        reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''))
        if reader.fieldnames!=list(FIELDS):
            raise ValueError('CSV không đúng cấu trúc của công cụ này; chưa thay đổi file.')
        stored=list(reader)
        lookup={row['sample_id']:row for row in stored}
        if len(stored)!=len(self.rows) or len(lookup)!=len(stored) or set(lookup)!={r['sample_id'] for r in self.rows}:
            raise ValueError('Danh sách ảnh trong CSV không khớp thư mục ảnh; chưa thay đổi file.')
        for row in self.rows:
            old=lookup[row['sample_id']]
            for field in ('pcb','roi_id','crop_path','crop_sha256'):
                if old[field]!=row[field]:
                    raise ValueError(f'Ảnh hoặc thông tin CSV đã thay đổi: {row["sample_id"]}')
            if old['label'] not in ('',*LABELS):
                raise ValueError(f'Nhãn không hợp lệ: {old["label"]}')
            row['label']=old['label']
            row['labeled_at']=old['labeled_at']
        self._last_hash=hashlib.sha256(raw).hexdigest()

    def _write(self, rows):
        if self.csv_path.exists():
            if self._last_hash is None or digest(self.csv_path)!=self._last_hash:
                raise RuntimeError('CSV đã bị sửa bên ngoài. Đóng rồi mở lại công cụ để đọc bản mới; chưa ghi đè.')
            if not self._backed_up:
                folder=self.csv_path.parent/'backups'
                folder.mkdir(exist_ok=True)
                backup=folder/f'labels_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.csv'
                with backup.open('xb') as stream:
                    stream.write(self.csv_path.read_bytes())
                self._backed_up=True
        temp_path=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8-sig',newline='',
                    dir=self.csv_path.parent,prefix='.labels_',suffix='.tmp',delete=False) as stream:
                temp_path=Path(stream.name)
                writer=csv.DictWriter(stream,fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path,self.csv_path)
            self._last_hash=digest(self.csv_path)
        finally:
            # Only remove this operation's own temporary file, never an image.
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def assign(self,index,label):
        if label not in LABELS:
            raise ValueError('Select OK, BRIDGE or UNCERTAIN.')
        if self.rows[index]['label']==label:
            return
        if digest(self.paths[index])!=self.rows[index]['crop_sha256']:
            raise RuntimeError('Ảnh đang xem đã thay đổi trên đĩa. Chưa lưu nhãn.')
        changed=[dict(row) for row in self.rows]
        changed[index]['label']=label
        changed[index]['labeled_at']=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()
        self._write(changed)
        self.rows=changed

    def first_unlabeled(self):
        return next((i for i,row in enumerate(self.rows) if not row['label']),0)


class CropView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item=None
        self.fit_mode=True
        self.setMinimumSize(700,350)
        self.setBackgroundBrush(Qt.darkGray)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def show_crop(self,path):
        pixmap=QPixmap(str(path))
        if pixmap.isNull():
            raise ValueError(f'Không đọc được ảnh: {path}')
        self.scene().clear()
        self.item=self.scene().addPixmap(pixmap)
        self.scene().setSceneRect(self.item.boundingRect())
        self.fit_image()
        return pixmap.width(),pixmap.height()

    def fit_image(self):
        self.fit_mode=True
        if self.item is not None:
            self.fitInView(self.item,Qt.KeepAspectRatio)

    def zoom(self,factor):
        scale=self.transform().m11()*factor
        if .1<=scale<=24:
            self.fit_mode=False
            self.scale(factor,factor)

    def wheelEvent(self,event):
        self.zoom(1.2 if event.angleDelta().y()>0 else 1/1.2)
        event.accept()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit_image()


class LabelWindow(QMainWindow):
    def __init__(self,store):
        super().__init__()
        self.store=store
        self.index=store.first_unlabeled()
        self.setWindowTitle('Gán nhãn crop PCB v2 — thủ công')
        self.resize(1100,720)
        container=QWidget()
        layout=QVBoxLayout(container)
        self.heading=QLabel()
        self.heading.setStyleSheet('font-size:19px;font-weight:bold;padding:8px;')
        layout.addWidget(self.heading)
        self.file_info=QLabel()
        self.file_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.file_info.setWordWrap(True)
        self.file_info.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        layout.addWidget(self.file_info)
        self.view=CropView()
        layout.addWidget(self.view,1)
        zoom_row=QHBoxLayout()
        for text,callback in [('Thu nhỏ −',lambda:self.view.zoom(1/1.2)),
                              ('Phóng to +',lambda:self.view.zoom(1.2)),
                              ('Vừa khung (F)',self.view.fit_image)]:
            button=QPushButton(text)
            button.clicked.connect(callback)
            zoom_row.addWidget(button)
        zoom_row.addStretch()
        zoom_row.addWidget(QLabel('Cuộn chuột để zoom; kéo để di chuyển ảnh'))
        layout.addLayout(zoom_row)
        choices=QHBoxLayout()
        self.label_group=QButtonGroup(self)
        self.buttons={}
        for number,label in enumerate(LABELS,1):
            button=QPushButton(f'{label} ({number})')
            button.setCheckable(True)
            button.setMinimumHeight(48)
            button.setStyleSheet('QPushButton:checked { background:#285e8e;color:white;font-weight:bold; }')
            self.label_group.addButton(button)
            self.buttons[label]=button
            button.clicked.connect(lambda checked,name=label:self.assign_label(name))
            choices.addWidget(button)
            QShortcut(QKeySequence(str(number)),self,activated=lambda name=label:self.assign_label(name))
        layout.addLayout(choices)
        self.selection=QLabel()
        layout.addWidget(self.selection)
        nav=QHBoxLayout()
        self.previous=QPushButton('← Ảnh trước')
        self.next=QPushButton('Ảnh tiếp theo →')
        self.previous.clicked.connect(lambda:self.navigate(-1))
        self.next.clicked.connect(lambda:self.navigate(1))
        nav.addWidget(self.previous)
        nav.addStretch()
        nav.addWidget(self.next)
        layout.addLayout(nav)
        self.progress=QLabel()
        layout.addWidget(self.progress)
        save_info=QLabel(f'Tự lưu sau mỗi lựa chọn. CSV: {store.csv_path}')
        save_info.setWordWrap(True)
        save_info.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        save_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(save_info)
        self.setCentralWidget(container)
        QShortcut(QKeySequence(Qt.Key_Left),self,activated=lambda:self.navigate(-1))
        QShortcut(QKeySequence(Qt.Key_Right),self,activated=lambda:self.navigate(1))
        QShortcut(QKeySequence('F'),self,activated=self.view.fit_image)
        self.render()

    def update_selection(self):
        row=self.store.rows[self.index]
        self.label_group.setExclusive(False)
        for label,button in self.buttons.items():
            button.setChecked(row['label']==label)
        self.label_group.setExclusive(True)
        self.selection.setText('Nhãn đã lưu: '+(row['label'] or 'CHƯA GÁN NHÃN'))
        done=sum(bool(row['label']) for row in self.store.rows)
        counts=' | '.join(f'{label}: {sum(row["label"]==label for row in self.store.rows)}' for label in LABELS)
        self.progress.setText(f'Đã lưu {done}/{len(self.store.rows)} | {counts}')

    def render(self):
        row=self.store.rows[self.index]
        self.heading.setText(f'{self.index+1}/{len(self.store.rows)} — {row["pcb"]} — {row["roi_id"]}')
        try:
            width,height=self.view.show_crop(self.store.paths[self.index])
            self.file_info.setText(f'{width} × {height} px | {self.store.paths[self.index]}')
            for button in self.buttons.values():
                button.setEnabled(True)
        except ValueError as exc:
            self.view.scene().clear()
            self.view.item=None
            self.file_info.setText(str(exc))
            for button in self.buttons.values():
                button.setEnabled(False)
        self.previous.setEnabled(self.index>0)
        self.next.setEnabled(self.index<len(self.store.rows)-1)
        self.update_selection()

    def navigate(self,step):
        index=self.index+step
        if 0<=index<len(self.store.rows):
            self.index=index
            self.render()

    def assign_label(self,label):
        if not self.buttons[label].isEnabled():
            return
        try:
            self.store.assign(self.index,label)
            self.statusBar().showMessage(f'Đã lưu {self.store.rows[self.index]["roi_id"]}: {label}',5000)
        except (OSError,ValueError,RuntimeError) as exc:
            QMessageBox.critical(self,'Chưa lưu được nhãn',str(exc))
        self.update_selection()

    def closeEvent(self,event):
        self.store.close()
        event.accept()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--batch',choices=list(BATCHES),help='old: original 129 crops (default); new: 172 new crops. Each has its own resumable CSV.')
    selection.add_argument('--images',type=Path)
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--init-only',action='store_true',help='Create/validate an empty-label CSV without opening a window.')
    args=parser.parse_args()
    images,labels=resolve_inputs(args.batch,args.images,args.labels)
    app=None if args.init_only else QApplication(sys.argv[:1])
    if app is not None:
        configure_font(app)
    store=None
    try:
        store=LabelStore(images,labels)
        if args.init_only:
            print(f'CSV: {store.csv_path}\nCrops: {len(store.rows)}\nLabeled: {sum(bool(r["label"]) for r in store.rows)}')
            return 0
        window=LabelWindow(store)
        window.show()
        return app.exec_()
    except (OSError,ValueError,RuntimeError) as exc:
        if app is None:
            print(str(exc),file=sys.stderr)
        else:
            QMessageBox.critical(None,'Không mở được công cụ gán nhãn',str(exc))
        return 1
    finally:
        if store is not None:
            store.close()


if __name__=='__main__':
    sys.exit(main())
