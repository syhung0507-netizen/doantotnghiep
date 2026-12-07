"""Offline bounding-box editor and YOLO dataset export for PCB solder pins."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from shutil import copyfile
import sys
from uuid import uuid4

from prepare import BRANCH, load, output, read_bmp, sha, table


def validate_box(box, size):
    if len(box)!=4 or any(type(v) is not int for v in box):
        raise ValueError('Box phải gồm bốn số nguyên x,y,w,h.')
    x,y,w,h=box
    if min(x,y)<0 or min(w,h)<8 or x+w>size[0] or y+h>size[1]:
        raise ValueError('Box nhỏ hơn 8 px hoặc nằm ngoài ảnh gốc.')


def label_text(boxes, size):
    rows=[]
    for box in boxes:
        validate_box(box,size)
        x,y,w,h=box
        rows.append(f'0 {(x+w/2)/size[0]:.9f} {(y+h/2)/size[1]:.9f} {w/size[0]:.9f} {h/size[1]:.9f}')
    return '\n'.join(rows)+'\n'


def check_image(record):
    path=Path(record['path'])
    raw,image=read_bmp(path)
    if (sha(raw)!=record['file_sha256'] or sha(image.tobytes())!=record['pixel_sha256']
            or image.shape[::-1]!=(record['width'],record['height'])):
        raise ValueError(f'Ảnh đã thay đổi kể từ lúc kiểm kê: {path.name}')
    return path


def draft_path(root, record):
    return root/'annotations'/f'{record["image_id"]}.json'


def read_draft(path, record, ids):
    if not path.is_file():
        return {},False
    item=load(path)
    if item['image_id']!=record['image_id'] or item['pixel_sha256']!=record['pixel_sha256']:
        raise ValueError('Nhãn nháp không thuộc ảnh đang chọn.')
    boxes=item['boxes_xywh']
    if not set(boxes)<=set(ids):
        raise ValueError('Nhãn chứa pin ID ngoài sơ đồ.')
    for box in boxes.values():
        validate_box(box,(record['width'],record['height']))
    confirmed=item['confirmed']
    if type(confirmed) is not bool or (confirmed and
            (len(boxes)!=len(ids) or len({tuple(b) for b in boxes.values()})!=len(ids))):
        raise ValueError('Ảnh đã duyệt phải có đủ 34 box riêng biệt.')
    return boxes,confirmed


def export(root, split_csv):
    ids=[p['pin_id'] for p in load(root/'pin_mapping.json')['pins']]
    records={r['image_id']:r for r in load(root/'camera_inventory.json')['images']}
    group_splits={}
    entries=[]
    seen=set()
    pixels=set()
    with split_csv.open(encoding='utf-8-sig',newline='') as stream:
        for plan in csv.DictReader(stream):
            image_id,group,split=(plan[k].strip() for k in ('image_id','physical_pcb_id','split'))
            if not group and not split:continue
            if (not group or group.upper()=='UNKNOWN' or split not in ('train','val','test')
                    or image_id not in records or image_id in seen):
                raise ValueError(f'Dòng chia tập không hợp lệ: {plan}')
            if group_splits.setdefault(group,split)!=split:
                raise ValueError(f'PCB {group} xuất hiện ở hai tập.')
            seen.add(image_id)
            rec=records[image_id]
            if rec['pixel_sha256'] in pixels:
                raise ValueError(f'{image_id}: trùng pixel trong tập xuất.')
            pixels.add(rec['pixel_sha256'])
            boxes,confirmed=read_draft(draft_path(root,rec),rec,ids)
            if not confirmed:
                raise ValueError(f'{image_id}: chưa duyệt đủ 34 box.')
            entries.append((image_id,group,split,rec,check_image(rec),boxes))
    if set(group_splits.values())!={'train','val','test'}:
        raise ValueError('Cần đủ ảnh đã duyệt và nhóm PCB cho train, val, test.')
    dest=root/'exports'/f'dataset_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    dest.mkdir(parents=True)
    for split in ('train','val','test'):
        for kind in ('images','labels'):(dest/kind/split).mkdir(parents=True)
    manifest=[]
    for image_id,group,split,rec,source,boxes in entries:
        img=dest/'images'/split/f'{image_id}.bmp'
        label=dest/'labels'/split/f'{image_id}.txt'
        copyfile(source,img)
        if sha(img.read_bytes())!=rec['file_sha256']:
            raise RuntimeError('Checksum ảnh sau sao chép không khớp.')
        label.write_text(label_text([boxes[id_] for id_ in ids],(rec['width'],rec['height'])),encoding='ascii')
        manifest.append(dict(image_id=image_id,physical_pcb_id=group,split=split,source=str(source),
            source_sha256=rec['file_sha256'],image=str(img.relative_to(dest)),
            label=str(label.relative_to(dest)),label_sha256=sha(label.read_bytes())))
    (dest/'data.yaml').write_text(f'path: {json.dumps(dest.as_posix(),ensure_ascii=False)}\n'
        'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solder_pin\n',encoding='utf-8')
    output(dest/'label_row_order.json',dict(pin_ids=ids))
    table(dest/'manifest.csv',manifest)
    print(dest)


def build_window(root):
    from PyQt5.QtCore import QIODevice,QSaveFile,QUrl
    from PyQt5.QtGui import QDesktopServices
    from PyQt5.QtWidgets import (QComboBox,QHBoxLayout,QLabel,QListWidget,QMainWindow,
                               QMessageBox,QPushButton,QVBoxLayout,QWidget)
    from insufficient_solder_new_workbench import Canvas

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.records=load(root/'camera_inventory.json')['images']
            self.pins=load(root/'pin_mapping.json')['pins']
            self.ids=[r['pin_id'] for r in self.pins]
            if len(self.ids)!=34 or len(set(self.ids))!=34 or not self.records:
                raise ValueError('Cần danh sách BMP và đủ 34 pin ID.')
            self.canvas=None
            self.setWindowTitle('Gán nhãn PCB YOLO · 34 chân hàn')
            self.resize(1400,900)
            view=QWidget()
            self.setCentralWidget(view)
            layout=QVBoxLayout(view)
            self.images=QComboBox()
            self.images.addItems([Path(r['path']).name for r in self.records])
            layout.addWidget(self.images)
            hint=QLabel('Chọn ID ở danh sách rồi kéo chuột trái quanh một chân hàn. Kéo lại để sửa box. '
                        'Cuộn để zoom, giữ chuột giữa hoặc phải để di chuyển. Mỗi thay đổi được lưu nháp.')
            hint.setWordWrap(True)
            layout.addWidget(hint)
            body=QHBoxLayout()
            layout.addLayout(body,1)
            self.canvas_slot=QVBoxLayout()
            body.addLayout(self.canvas_slot,1)
            self.list=QListWidget()
            self.list.setMinimumWidth(240)
            body.addWidget(self.list)
            bar=QHBoxLayout()
            layout.addLayout(bar)
            for title,action in [('Vừa ảnh',lambda:self.canvas.fit()),
                                 ('Sơ đồ 34 chân',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(
                                     str(root/'pin_pair_diagram.jpg')))),
                                 ('Xóa box đang chọn',self.erase),
                                 ('Duyệt đủ 34 box',self.confirm)]:
                button=QPushButton(title)
                button.clicked.connect(action)
                bar.addWidget(button)
            self.status=QLabel()
            self.status.setWordWrap(True)
            layout.addWidget(self.status)
            self.images.currentIndexChanged.connect(self.open_image)
            self.list.currentRowChanged.connect(self.redraw)
            self.open_image(0)

        def open_image(self,index):
            rec=self.records[index]
            try:
                path=check_image(rec)
                boxes,confirmed=read_draft(draft_path(root,rec),rec,self.ids)
                canvas=Canvas(path,'rect')
            except (ValueError,OSError,KeyError,TypeError) as exc:
                QMessageBox.warning(self,'Không mở được ảnh hoặc nhãn',str(exc))
                if self.canvas is not None:
                    self.images.blockSignals(True)
                    self.images.setCurrentIndex(self.index)
                    self.images.blockSignals(False)
                return
            if self.canvas is not None:
                self.canvas_slot.removeWidget(self.canvas)
                self.canvas.deleteLater()
            self.index=index
            self.record,self.boxes,self.confirmed=rec,boxes,confirmed
            self.canvas=canvas
            self.canvas_slot.addWidget(canvas)
            canvas.rectangle.connect(self.place)
            self.list.blockSignals(True)
            self.list.clear()
            self.list.addItems(self.ids)
            self.list.setCurrentRow(next((i for i,k in enumerate(self.ids) if k not in self.boxes),0))
            self.list.blockSignals(False)
            self.redraw()
            canvas.fit()

        def redraw(self):
            lines=[]
            for i,pin in enumerate(self.pins):
                pid=pin['pin_id']
                b=self.boxes.get(pid)
                self.list.item(i).setText(f'{pin["legacy_roi"]} · {pid}'+(f' · {tuple(b)}' if b else ''))
                if b:
                    x,y,w,h=b
                    lines.append((pid,[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]))
            self.canvas.decorate(lines)
            self.status.setText(f'{len(self.boxes)}/34 box · '+('Đã duyệt' if self.confirmed else 'Đang gán nhãn')
                                +' · '+str(draft_path(root,self.record)))

        def persist(self,boxes,confirmed):
            file_path=draft_path(root,self.record)
            file_path.parent.mkdir(exist_ok=True)
            file=QSaveFile(str(file_path))
            raw=json.dumps(dict(image_id=self.record['image_id'],pixel_sha256=self.record['pixel_sha256'],
                                boxes_xywh=boxes,confirmed=confirmed),ensure_ascii=False,indent=2).encode('utf-8')
            if not file.open(QIODevice.WriteOnly) or file.write(raw)!=len(raw) or not file.commit():
                raise OSError(file.errorString())
            self.boxes,self.confirmed=boxes,confirmed

        def place(self,box):
            i=self.list.currentRow()
            if i<0:return
            key=self.ids[i]
            try:
                validate_box(box,(self.record['width'],self.record['height']))
                self.persist(dict(self.boxes,**{key:box}),False)
            except (OSError,ValueError) as exc:
                QMessageBox.warning(self,'Chưa lưu ô',str(exc))
                return
            next_empty=next((j for j in range(i+1,len(self.ids)) if self.ids[j] not in self.boxes),i)
            self.list.setCurrentRow(next_empty)
            self.redraw()

        def erase(self):
            i=self.list.currentRow()
            if i>=0 and self.ids[i] in self.boxes:
                boxes=self.boxes.copy()
                del boxes[self.ids[i]]
                try:self.persist(boxes,False)
                except OSError as exc:QMessageBox.warning(self,'Chưa xóa ô',str(exc))
                self.redraw()

        def confirm(self):
            if len(self.boxes)!=34 or len({tuple(b) for b in self.boxes.values()})!=34:
                QMessageBox.warning(self,'Chưa đủ nhãn','Cần đúng 34 box riêng biệt.')
                return
            if QMessageBox.question(self,'Duyệt ảnh','Xác nhận các ID và 34 box đã được đối chiếu?')!=QMessageBox.Yes:
                return
            try:self.persist(self.boxes,True)
            except OSError as exc:QMessageBox.warning(self,'Chưa lưu trạng thái',str(exc))
            self.redraw()

    return Window()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=BRANCH)
    parser.add_argument('--export',type=Path,metavar='SPLIT_CSV')
    args=parser.parse_args()
    root=args.root.resolve(strict=True)
    if args.export:
        export(root,args.export.resolve(strict=True))
    else:
        from PyQt5.QtWidgets import QApplication

        app=QApplication(sys.argv[:1])
        window=build_window(root)
        window.show()
        sys.exit(app.exec_())


if __name__=='__main__':
    main()
