"""Review projected PCB trace boundaries and label scratches across a capture batch."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
from PyQt5.QtCore import QIODevice, QLockFile, QPointF, QRectF, QSaveFile, Qt
from PyQt5.QtGui import QColor, QFont, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QGraphicsItem, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from annotate_region_scratches import INITIAL_WIDTH, ScratchStore, ScratchView, check_width, configure_font
from trace_batch_geometry import OUTPUT, REGIONS, build_manifest, load, sha, validate_regions


def write_json(path, data):
    target = QSaveFile(str(path))
    payload = (json.dumps(data, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
    if not target.open(QIODevice.WriteOnly):
        raise OSError(target.errorString())
    if target.write(payload) != len(payload):
        target.cancelWriting()
        raise OSError('Không ghi đủ dữ liệu.')
    if not target.commit():
        raise OSError(target.errorString())


class BatchStore:
    def __init__(self, root):
        self.root = root
        manifest = root/'manifest.json'
        if not manifest.exists():
            build_manifest(manifest)
        doc = load(manifest)
        if doc['schema'] != 'pcb_trace_batch_manifest_v1':
            raise ValueError('Sai định dạng manifest.')
        self.images = doc['images']
        self.skipped = doc['skipped']
        self.digest = sha(manifest.read_bytes())
        self.folder = root/'labels'
        self.folder.mkdir(exist_ok=True)
        exclusions = root/'excluded_images.json'
        if exclusions.exists():
            extra = load(exclusions)['images']
            by_name = {r['filename']: r for r in self.images}
            excluded = {r['filename'] for r in extra}
            if len(excluded) != len(extra) or not excluded <= by_name.keys():
                raise ValueError('Danh sách loại ảnh không khớp manifest.')
            if any(self.path(by_name[name]).exists() for name in excluded):
                raise ValueError('Có ảnh cần loại đã có file nhãn. Kiểm tra trước khi tiếp tục.')
            self.images = [r for r in self.images if r['filename'] not in excluded]
            self.skipped = [*self.skipped, *extra]
        self.states = {r['filename']: self.load_state(r) for r in self.images}

    def path(self, row):
        return self.folder/(Path(row['filename']).stem+'.json')

    def identity(self, row):
        return dict(manifest_sha256=self.digest, filename=row['filename'], source_path=row['path'],
                    image_sha256=row.get('sha256'), width=row.get('width'), height=row.get('height'))

    def load_state(self, row):
        path = self.path(row)
        identity = self.identity(row)
        if not path.exists():
            return dict(**identity, geometry_approved=row.get('geometry_preapproved', False),
                        regions={n: dict(label=None, scratches=[]) for n in REGIONS})
        state = load(path)
        if any(state.get(k) != v for k, v in identity.items()) or set(state['regions']) != set(REGIONS):
            raise ValueError(f'Nhãn không khớp manifest: {path.name}')
        if not state['geometry_approved'] and any(r['label'] is not None for r in state['regions'].values()):
            raise ValueError(f'Có nhãn trên biên chưa duyệt: {path.name}')
        for entry in state['regions'].values():
            if (entry['label'] not in (None, 'NO_SCRATCH', 'SCRATCH')
                    or bool(entry['scratches']) != (entry['label'] == 'SCRATCH')):
                raise ValueError(f'Nhãn và nét xước không khớp: {path.name}')
            for line in entry['scratches']:
                check_width(line['width_px'])
        return state

    def put(self, row, state):
        write_json(self.path(row), state)
        self.states[row['filename']] = state


class Window(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.view = ScratchView()
        self.view.stroke_finished.connect(self.add_line)
        self.boundaries = []
        self.geometry = {}
        self.allowed = False
        self.image_selector = QComboBox()
        self.image_selector.addItems([r['filename'] for r in store.images])
        self.region = QComboBox()
        self.region.addItems(REGIONS)
        self.width = QSpinBox()
        self.width.setRange(1, 512)
        self.width.setValue(INITIAL_WIDTH)
        self.width.setSuffix(' px')
        self.width.valueChanged.connect(lambda value: setattr(self.view, 'brush_width', value))
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.details = QLabel()
        self.details.setWordWrap(True)
        panel = QVBoxLayout()
        panel.addWidget(self.image_selector)
        nav = QHBoxLayout()
        for title, offset in (('Ảnh trước', -1), ('Ảnh tiếp', 1)):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, n=offset: self.move(n))
            nav.addWidget(button)
        panel.addLayout(nav)
        panel.addWidget(self.info)
        self.approve_button = QPushButton('Xác nhận 8 đường biên khớp')
        self.approve_button.clicked.connect(self.approve)
        panel.addWidget(self.approve_button)
        panel.addWidget(QLabel('Vùng mạch'))
        panel.addWidget(self.region)
        panel.addWidget(QLabel('Độ rộng nét xước'))
        panel.addWidget(self.width)
        self.label_buttons = []
        for title, action in (
            ('Phóng vào vùng', self.focus_region), ('Xem toàn ảnh', self.view.fit_image),
            ('OK / NO_SCRATCH', self.mark_ok), ('Hoàn tác nét cuối', self.undo),
            ('Áp độ rộng cho nét cuối', self.resize_last),
        ):
            button = QPushButton(title)
            button.clicked.connect(action)
            panel.addWidget(button)
            if action in (self.mark_ok, self.undo, self.resize_last):
                self.label_buttons.append(button)
        panel.addWidget(self.details)
        help_text = QLabel('Vẽ trực tiếp lên vết xước để gán SCRATCH. Shift + kéo chuột trái để vẽ thẳng hoặc chéo.\n'
                           'Cuộn để zoom. Giữ chuột giữa để kéo ảnh.\nCác thao tác được lưu ngay.')
        help_text.setWordWrap(True)
        panel.addWidget(help_text)
        panel.addStretch()
        side = QWidget()
        side.setFixedWidth(335)
        side.setLayout(panel)
        body = QWidget()
        layout = QHBoxLayout(body)
        layout.addWidget(self.view, 1)
        layout.addWidget(side)
        self.setCentralWidget(body)
        self.setWindowTitle('Gán nhãn xước theo 8 vùng mạch')
        self.resize(1320, 850)
        first = next((i for i, row in enumerate(store.images)
                      if row['regions'] and any(v['label'] is None for v in
                                                store.states[row['filename']]['regions'].values())), 0)
        self.image_selector.setCurrentIndex(first)
        self.image_selector.currentIndexChanged.connect(self.open_image)
        self.region.currentTextChanged.connect(self.refresh)
        self.open_image()

    def current(self):
        return self.store.images[self.image_selector.currentIndex()]

    def state(self):
        return self.store.states[self.current()['filename']]

    def move(self, offset):
        pos = self.image_selector.currentIndex()+offset
        if 0 <= pos < self.image_selector.count():
            self.image_selector.setCurrentIndex(pos)

    def open_image(self, *_):
        row = self.current()
        self.geometry = {}
        self.allowed = False
        self.view.scene().clear()
        self.view.image_item = self.view.draft_item = None
        self.view.line_items = []
        self.boundaries = []
        try:
            path = Path(row['path'])
            if sha(path.read_bytes()) != row.get('sha256'):
                raise ValueError('Checksum ảnh gốc khác manifest.')
            self.view.show_image(path, row['width'], row['height'], [])
            if row['regions']:
                validate_regions(row['regions'], row['width'], row['height'])
                self.geometry = {n: np.rint(r['points']).astype(np.int32) for n, r in row['regions'].items()}
                self.allowed = True
        except (OSError, ValueError, KeyError, cv2.error) as error:
            self.statusBar().showMessage(str(error))
        self.refresh()

    def refresh(self, *_):
        state = self.state()
        current = self.region.currentText()
        for item in self.boundaries:
            self.view.scene().removeItem(item)
        self.boundaries.clear()
        self.view.drawing_enabled = self.allowed and state['geometry_approved']
        self.approve_button.setEnabled(self.allowed and not state['geometry_approved'])
        for button in self.label_buttons:
            button.setEnabled(self.view.drawing_enabled)
        if self.allowed:
            for num, points in self.geometry.items():
                path = QPainterPath(QPointF(*map(float, points[0])))
                for point in points[1:]:
                    path.lineTo(QPointF(*map(float, point)))
                path.closeSubpath()
                label = state['regions'][num]['label']
                color = ('#ffac43' if num == current or not state['geometry_approved'] else
                         '#ff6a70' if label == 'SCRATCH' else '#43d36e')
                pen = QPen(QColor(color), 2, Qt.SolidLine if state['geometry_approved'] else Qt.DashLine)
                pen.setCosmetic(True)
                self.boundaries.append(self.view.scene().addPath(path, pen))
                tag = self.view.scene().addSimpleText(num, QFont('Segoe UI', 10, QFont.Bold))
                tag.setBrush(QColor(color))
                tag.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                tag.setPos(*map(float, points[0]))
                tag.setZValue(3)
                self.boundaries.append(tag)
            self.view.set_polylines([line for r in state['regions'].values() for line in r['scratches']])
        total = len(self.store.images)
        done = sum(all(v['label'] is not None for v in s['regions'].values()) for s in self.store.states.values())
        n = sum(v['label'] is not None for v in state['regions'].values())
        self.info.setText(f'Ảnh {self.image_selector.currentIndex()+1}/{total} · Xong {done}/{total} ảnh\n'
                          f'Ảnh này: {n}/8 vùng · Đã bỏ qua {len(self.store.skipped)} ảnh')
        alignment = self.current().get('alignment', {})
        if not self.allowed:
            status = 'Không dùng được biên trên ảnh này. Hãy chuyển ảnh.'
        elif state['geometry_approved']:
            status = 'Đã duyệt vị trí đường biên.'
        else:
            status = ('Biên đề xuất chờ bạn xác nhận.' if alignment.get('passed') else
                      'Căn chỉnh tự động chưa đạt. Chỉ xác nhận nếu cả 8 biên thực sự khớp.')
        entries = []
        for region, data in state['regions'].items():
            label = {'NO_SCRATCH': 'OK', 'SCRATCH': 'SCRATCH', None: 'Chưa gán'}[data['label']]
            entries.append(f'{region}  {label}'+(f' ({len(data["scratches"])} nét)' if data['scratches'] else ''))
        self.details.setText(status+'\n'+'\n'.join(entries))

    def focus_region(self):
        points = self.geometry.get(self.region.currentText())
        if points is not None:
            lo, hi = points.min(0)-90, points.max(0)+90
            self.view.fit_mode = False
            self.view.fitInView(QRectF(*map(float, (*lo, *(hi-lo)))), Qt.KeepAspectRatio)

    def commit(self, updated):
        try:
            self.store.put(self.current(), updated)
        except OSError as error:
            QMessageBox.critical(self, 'Lỗi lưu', str(error))
            return
        self.refresh()
        self.statusBar().showMessage(str(self.store.path(self.current())), 4500)

    def approve(self):
        if self.allowed:
            self.commit({**self.state(), 'geometry_approved': True})

    def change_region(self, label, lines):
        if self.view.drawing_enabled:
            state = self.state()
            entry = dict(label=label, scratches=lines)
            self.commit({**state, 'regions': {**state['regions'], self.region.currentText(): entry}})

    def mark_ok(self):
        lines = self.lines()
        if lines and QMessageBox.question(
            self, 'Đổi nhãn', 'Đổi sang OK và xóa các nét xước của vùng này?',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        ) != QMessageBox.Yes:
            return
        self.change_region('NO_SCRATCH', [])

    def lines(self):
        return self.state()['regions'][self.region.currentText()]['scratches']

    def add_line(self, points):
        if not self.view.drawing_enabled:
            return
        row = self.current()
        # Reuse the single-image editor's pixel containment check without its storage.
        num = self.region.currentText()
        mask = np.zeros((row['height'], row['width']), np.uint8)
        cv2.fillPoly(mask, [self.geometry[num]], 1)
        bounds = SimpleNamespace(height=row['height'], width=row['width'], masks={num: mask})
        try:
            ScratchStore.validate(bounds, num, points)
        except ValueError as error:
            self.statusBar().showMessage(str(error), 6500)
            return
        self.change_region('SCRATCH', self.lines()+[dict(id=uuid4().hex, points=points, width_px=self.width.value())])

    def undo(self):
        if self.lines():
            remaining = self.lines()[:-1]
            self.change_region('SCRATCH' if remaining else None, remaining)

    def resize_last(self):
        if self.lines():
            self.change_region('SCRATCH', self.lines()[:-1]+[{**self.lines()[-1], 'width_px': self.width.value()}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--prepare', action='store_true', help='Prepare projections without opening the GUI')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(root/'editor.lock'))
    lock.setStaleLockTime(0)
    if not lock.tryLock():
        parser.exit(1, 'Phiên gán nhãn đang mở.\n')
    try:
        store = BatchStore(root)
        if args.prepare:
            print(f'{len(store.images)} images, {len(store.skipped)} skipped.')
            return 0
        app = QApplication(sys.argv[:1])
        configure_font(app)
        window = Window(store)
        window.show()
        return app.exec_()
    finally:
        lock.unlock()


if __name__ == '__main__':
    sys.exit(main())
