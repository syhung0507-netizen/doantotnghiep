"""Standalone manual scratch labeling and confirmation-gated dataset export.

python src/label_pcb_scratch.py
python src/label_pcb_scratch.py --init-only
No camera imports, model inference, automatic labels or training.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PIL import Image
from PyQt5.QtCore import Qt, QLockFile, QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QShortcut, QVBoxLayout, QWidget)

from label_bridge_candidates import CropView, configure_font


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT/'datasets/pcb_scratch_v1/camera_originals_no_scratch_20261110_121025_875621_2af79c4d'
REVIEW = ROOT/'results/scratch_8_new_camera_review_20261110_164812_809782_7e19b06f/review_manifest.csv'
LABEL_PATH = ROOT/'datasets/pcb_scratch_v1/annotations/manual_labels/review_8_20261110_164812_7e19b06f/labels.csv'
OUTPUT_ROOT = ROOT/'datasets/pcb_scratch_v1'
LABELS = ('SCRATCH', 'NO_SCRATCH')
FIELDS = ('review_id', 'filename', 'source_path', 'capture_id', 'report_path',
          'file_sha256', 'pixel_sha256', 'physical_board_group', 'group_status',
          'label', 'labeled_at')
GROUPS = {'GROUP_A': 6, 'GROUP_B': 1, 'GROUP_C': 1}


def now():
    return datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def resolve(path):
    return (ROOT/Path(path)).resolve(strict=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


class ScratchStore:
    """Resumable draft labels, always separate from the read-only review CSV."""

    def __init__(self, review=REVIEW, labels=LABEL_PATH):
        self.review = Path(review).resolve(strict=True)
        self.csv_path = Path(labels).resolve()
        require(self.csv_path != self.review, 'Nhãn phải lưu riêng, không được ghi đè manifest rà soát.')
        require(self.csv_path.suffix.lower() == '.csv', 'File nhãn phải có đuôi CSV.')
        entries = read_csv(self.review)
        require(len(entries) == 8 and len({r['review_id'] for r in entries}) == 8, 'Manifest phải có đúng 8 ảnh duy nhất.')
        require(dict(Counter(r['physical_board_group'] for r in entries)) == GROUPS, 'Nhóm PCB phải là 6 + 1 + 1 đã xác nhận.')
        require(len({r['source_path'] for r in entries}) == 8, 'Đường dẫn ảnh bị trùng.')
        self.rows = []
        for entry in entries:
            row = {field: entry[field] for field in FIELDS if field not in ('label', 'labeled_at')}
            row.update(label='', labeled_at='')  # Never import bridge/scratch predictions.
            self.rows.append(row)
        self.review_hash = sha(self.review)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = QLockFile(str(self.csv_path)+'.lock')
        self.lock.setStaleLockTime(0)
        if not self.lock.tryLock(0):
            raise RuntimeError('File nhãn đang mở ở phiên khác; hãy đóng phiên đó trước.')
        self.last_hash = None
        try:
            if self.csv_path.exists():
                raw = self.csv_path.read_bytes()
                reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
                require(reader.fieldnames == list(FIELDS), 'Cấu trúc CSV nhãn không đúng; chưa sửa file.')
                stored = list(reader)
                lookup = {r['review_id']: r for r in stored}
                require(len(stored) == len(lookup) == 8 and set(lookup) == {r['review_id'] for r in self.rows}, 'CSV không khớp 8 ảnh.')
                for row in self.rows:
                    old = lookup[row['review_id']]
                    require(all(row[k] == old[k] for k in FIELDS if k not in ('label', 'labeled_at')), 'Nguồn ảnh hoặc nhóm PCB đã thay đổi.')
                    require(old['label'] in ('', *LABELS), 'Nhãn không hợp lệ.')
                    row.update(label=old['label'], labeled_at=old['labeled_at'])
                self.last_hash = hashlib.sha256(raw).hexdigest()
            else:
                self._save(self.rows)
        except Exception:
            self.close()
            raise

    def close(self):
        self.lock.unlock()

    def _save(self, rows):
        require(sha(self.review) == self.review_hash, 'Manifest rà soát đã bị thay đổi bên ngoài.')
        if self.csv_path.exists():
            require(self.last_hash is not None and sha(self.csv_path) == self.last_hash, 'CSV đã bị sửa bên ngoài; đóng rồi mở lại để đọc nhãn mới.')
            backups = self.csv_path.parent/'backups'
            backups.mkdir(exist_ok=True)
            backup = backups/f'labels_{now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.csv'
            with backup.open('xb') as stream:
                stream.write(self.csv_path.read_bytes())
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8-sig', newline='',
                    dir=self.csv_path.parent, prefix='.scratch_labels_', suffix='.tmp', delete=False) as stream:
                temp_path = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, self.csv_path)
            self.last_hash = sha(self.csv_path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()  # Only this write's own temporary file.

    def assign(self, index, label):
        require(label in LABELS, 'Chỉ chọn SCRATCH hoặc NO_SCRATCH.')
        require(sha(resolve(self.rows[index]['source_path'])) == self.rows[index]['file_sha256'], 'Ảnh gốc đã thay đổi, chưa lưu nhãn.')
        if self.rows[index]['label'] == label:
            return
        changed = [dict(r) for r in self.rows]
        changed[index].update(label=label, labeled_at=now().isoformat())
        self._save(changed)
        self.rows = changed


def export_confirmed(baseline, rows, labels_path, labels_hash, review_path, review_hash,
                     output_root, progress=lambda message: None):
    """Called only by the UI worker after an explicit final confirmation."""
    require(len(rows) == 8 and all(r['label'] in LABELS and r['labeled_at'] for r in rows), 'Phải gán đủ 8 nhãn trước khi xác nhận.')
    require(len({r['review_id'] for r in rows}) == 8, 'Trùng ID ảnh mới.')
    require(sha(labels_path) == labels_hash and read_csv(labels_path) == rows, 'CSV nhãn thay đổi sau khi xác nhận.')
    require(sha(review_path) == review_hash, 'Manifest nguồn thay đổi sau khi mở công cụ.')
    baseline, output_root = Path(baseline).resolve(strict=True), Path(output_root).resolve()
    protected = {p: sha(p) for p in baseline.rglob('*') if p.is_file()}
    protected[Path(labels_path)] = labels_hash
    protected[Path(review_path)] = review_hash
    old = read_csv(baseline/'labels.csv')
    require(len(old) == 66 and all(r['label'] == 'NO_SCRATCH' for r in old), 'Dataset nền phải có đúng 66 NO_SCRATCH.')
    require(dict(Counter(r['physical_board_group'] for r in rows)) == GROUPS, 'Nhóm PCB đã xác nhận không khớp.')
    combined, identities, file_hashes, pixel_hashes = [], set(), set(), set()

    def verify(source, report_path, file_hash, pixel_hash):
        require(sha(source) == file_hash, f'Checksum file không khớp: {source}')
        protected[source] = file_hash
        protected[report_path] = sha(report_path)
        report = json.loads(report_path.read_text(encoding='utf-8'))
        snapshot = report['snapshot']
        require(resolve(report['source_path']) == source and source.parent == report_path.parent,
                f'Đường dẫn không phải ảnh camera gốc: {source}')
        require(snapshot['pixel_type'] == 17301505 and source.name.startswith('PCB_') and source.suffix.lower() == '.bmp', 'Nguồn phải là BMP camera Mono8.')
        with Image.open(source) as image:
            image.load()
            require(image.format == 'BMP' and image.size == (snapshot['width'], snapshot['height'])
                and snapshot['frame_length'] == image.width*image.height, 'Kích thước frame không khớp.')
            actual = hashlib.sha256(image.convert('L').tobytes()).hexdigest()
        require(actual == pixel_hash == snapshot['pixel_bytes_sha256'], 'Checksum pixel không khớp frame camera.')
        return snapshot

    for index, row in enumerate(old + rows, 1):
        is_new = index > 66
        progress(f'Kiểm tra ảnh gốc và trùng lặp {index}/74…')
        source = resolve(row['source_path'])
        file_hash = row['file_sha256'] if is_new else row['source_sha256']
        pixel_hash = row['pixel_sha256'] if is_new else row['decoded_pixel_sha256']
        snapshot = verify(source, resolve(row['report_path']), file_hash, pixel_hash)
        if not is_new:
            require(sha(baseline/row['dataset_path']) == row['dataset_sha256'] == file_hash, 'Bản sao trong dataset 66 ảnh đã thay đổi.')
        # Do not silently discard lighting variants or resolve conflicting labels.
        require(source not in identities, f'Trùng đường dẫn: {source}; dừng để rà soát.')
        require(file_hash not in file_hashes and pixel_hash not in pixel_hashes,
                f'Phát hiện ảnh trùng file/pixel: {source}; dừng, chưa tự gộp hoặc loại.')
        identities.add(source)
        file_hashes.add(file_hash)
        pixel_hashes.add(pixel_hash)
        combined.append(dict(image_id=f'IMAGE_{index:04}', label=row['label'],
            label_basis='manual_user_choice' if is_new else row['label_basis'],
            labeled_at=row['labeled_at'] if is_new else '',
            source_path=str(source), source_sha256=file_hash, decoded_pixel_sha256=pixel_hash,
            capture_id=row['capture_id'], report_path=row['report_path'],
            source_role='camera_original_full_frame', width=snapshot['width'], height=snapshot['height'],
            physical_board_group=row['physical_board_group'] if is_new else '',
            group_status='USER_CONFIRMED' if is_new else 'UNVERIFIED',
            relation_to_old66_groups='UNVERIFIED', origin='new_8' if is_new else 'baseline_66',
            source_review_id=row['review_id'] if is_new else row['image_id'],
            dataset_path=f'images/{row["label"]}/{row["capture_id"]}__{source.name}',
            dataset_sha256=file_hash))
    require(all(sha(p) == value for p, value in protected.items()), 'Đầu vào thay đổi trong lúc kiểm tra.')
    if shutil.disk_usage(output_root).free < sum(Path(r['source_path']).stat().st_size for r in combined)+100*1024*1024:
        raise RuntimeError('Không đủ dung lượng để sao chép dataset mới.')
    output = output_root/f'camera_scratch_labeled_{now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    try:
        for label in LABELS:
            (output/'images'/label).mkdir(parents=True)
        for index, row in enumerate(combined, 1):
            progress(f'Sao chép nguyên byte {index}/74…')
            destination = output/row['dataset_path']
            with Path(row['source_path']).open('rb') as inp, destination.open('xb') as out:
                shutil.copyfileobj(inp, out)
            require(sha(destination) == row['source_sha256'], 'Checksum bản sao không khớp.')
        require(all(sha(p) == value for p, value in protected.items()), 'File gốc đã thay đổi trong lúc xuất dataset.')
        write_csv(output/'labels.csv', combined, list(combined[0]))
        write_csv(output/'manual_labels_8_snapshot.csv', rows, FIELDS)
        counts = dict(Counter(r['label'] for r in combined))
        result = dict(status='COMPLETE', dataset=str(output), labels_csv=str(output/'labels.csv'),
            total_images=74, label_counts={label: counts.get(label, 0) for label in LABELS},
            baseline_images=66, new_images=8, baseline_dataset=str(baseline),
            new_physical_group_counts=dict(Counter(r['physical_board_group'] for r in rows)),
            exact_file_duplicates=0, exact_pixel_duplicates=0, source_integrity_passed=True,
            confirmed_at=now().isoformat(), confirmed_labels_csv_sha256=labels_hash,
            physical_relation_to_old66='UNVERIFIED', split_created=False, training_executed=False)
        write_json(output/'summary.json', result)
        write_json(output/'source_integrity.json', dict(passed=True, files=[
            dict(path=str(p), sha256=value) for p, value in protected.items()]))
        with (output/'REPORT.md').open('x', encoding='utf-8') as stream:
            stream.write(f'# Dataset vết xước — xác nhận thủ công\n\nDataset: `{output}`\n\n'
                f'Tổng: 74 ảnh; SCRATCH: {counts.get("SCRATCH", 0)}; NO_SCRATCH: {counts.get("NO_SCRATCH", 0)}.\n\n'
                '66 nhãn NO_SCRATCH cũ giữ nguyên, thêm 8 nhãn người dùng đã chọn và xác nhận. '
                'GROUP_A gồm 6 ảnh, GROUP_B và GROUP_C mỗi nhóm 1 ảnh. Giữ cùng nhóm khi chia tập sau này. '
                'Nhóm vật lý của 66 ảnh cũ và liên hệ với 3 nhóm mới chưa xác minh.\n\n'
                'Kiểm tra không trùng đường dẫn/file/pixel, đủ 74 ảnh; mọi bản sao nguyên byte và checksum khớp. '
                'Chưa chia tập, chưa huấn luyện; không sửa dataset cũ, ảnh gốc, MobileNet hoặc chương trình camera.\n')
        return result
    except Exception as exc:
        write_json(output/'EXPORT_FAILED.json', dict(error=str(exc), status='INCOMPLETE_DO_NOT_USE'))
        raise


class ExportWorker(QThread):
    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.rows = [dict(r) for r in store.rows]
        self.arguments = (BASELINE, self.rows, store.csv_path, store.last_hash,
                          store.review, store.review_hash, OUTPUT_ROOT)

    def run(self):
        try:
            self.completed.emit(export_confirmed(*self.arguments, progress=self.progress.emit))
        except Exception as exc:
            self.failed.emit(str(exc))


class ScratchWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.index = next((i for i, r in enumerate(store.rows) if not r['label']), 0)
        self.worker = None
        self.setWindowTitle('Gán nhãn vết xước PCB — 8 ảnh camera gốc')
        self.resize(1200, 900)
        container = QWidget()
        layout = QVBoxLayout(container)
        self.heading = QLabel()
        self.heading.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.view = CropView()  # Original-pixel QPixmap, zoom/pan only for display.
        layout.addWidget(self.view, 1)
        zoom = QHBoxLayout()
        self.controls = []
        for text, callback in [('Thu nhỏ −', lambda: self.view.zoom(1/1.2)),
                               ('Phóng to +', lambda: self.view.zoom(1.2)), ('Vừa khung (F)', self.view.fit_image)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            zoom.addWidget(button)
        layout.addLayout(zoom)
        self.group = QButtonGroup(self)
        self.buttons = {}
        choices = QHBoxLayout()
        for number, label in enumerate(LABELS, 1):
            button = QPushButton(f'{label} ({number})')
            button.setCheckable(True)
            button.setMinimumHeight(45)
            button.setStyleSheet('QPushButton:checked {background:#285e8e;color:white;}')
            button.clicked.connect(lambda checked, value=label: self.assign(value))
            self.group.addButton(button)
            self.buttons[label] = button
            choices.addWidget(button)
            QShortcut(QKeySequence(str(number)), self, activated=lambda value=label: self.assign(value))
        layout.addLayout(choices)
        self.selection = QLabel()
        layout.addWidget(self.selection)
        nav = QHBoxLayout()
        self.previous = QPushButton('← Ảnh trước')
        self.following = QPushButton('Ảnh tiếp theo →')
        self.previous.clicked.connect(lambda: self.navigate(-1))
        self.following.clicked.connect(lambda: self.navigate(1))
        nav.addWidget(self.previous)
        nav.addWidget(self.following)
        layout.addLayout(nav)
        self.finish = QPushButton('Xác nhận hoàn tất và tạo dataset mới')
        self.finish.clicked.connect(self.confirm_export)
        layout.addWidget(self.finish)
        self.info = QLabel(f'Tự lưu nhãn; chưa xác nhận thì chưa tạo dataset. CSV: {store.csv_path}')
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.info)
        self.setCentralWidget(container)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.navigate(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.navigate(1))
        QShortcut(QKeySequence('F'), self, activated=self.view.fit_image)
        self.render()

    def render(self):
        row = self.store.rows[self.index]
        self.heading.setText(f'{self.index+1}/8 — {row["filename"]}\n{row["physical_board_group"]} | Lần chụp: {row["capture_id"]}\n{row["source_path"]}')
        try:
            path = resolve(row['source_path'])
            require(sha(path) == row['file_sha256'], 'Checksum ảnh gốc không khớp.')
            self.view.show_crop(path)
            image_ok = True
        except (OSError, ValueError) as exc:
            self.view.scene().clear()
            self.view.item = None
            self.info.setText(str(exc))
            image_ok = False
        self.group.setExclusive(False)
        for label, button in self.buttons.items():
            button.setChecked(row['label'] == label)
            button.setEnabled(image_ok and self.worker is None)
        self.group.setExclusive(True)
        counts = Counter(r['label'] for r in self.store.rows)
        self.selection.setText(f'Nhãn hiện tại: {row["label"] or "CHƯA GÁN"} | '
            f'Đã lưu {8-counts[""]}/8 | SCRATCH: {counts["SCRATCH"]} | NO_SCRATCH: {counts["NO_SCRATCH"]}')
        self.previous.setEnabled(self.index > 0 and self.worker is None)
        self.following.setEnabled(self.index < 7 and self.worker is None)
        self.finish.setEnabled(counts[''] == 0 and self.worker is None and image_ok)

    def navigate(self, step):
        if self.worker is None and 0 <= self.index+step < 8:
            self.index += step
            self.render()

    def assign(self, label):
        if self.worker is not None or not self.buttons[label].isEnabled():
            return
        try:
            self.store.assign(self.index, label)
            self.statusBar().showMessage('Đã lưu nhãn. Có thể xem lại và sửa trước khi xác nhận.', 5000)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, 'Chưa lưu nhãn', str(exc))
        self.render()

    def confirm_export(self):
        if self.worker is not None or any(r['label'] not in LABELS for r in self.store.rows):
            return
        counts = Counter(r['label'] for r in self.store.rows)
        details = '\n'.join(f'{r["filename"]}: {r["label"]}' for r in self.store.rows)
        question = (f'{details}\n\nTổng dataset dự kiến: 74 ảnh — '
            f'SCRATCH: {counts["SCRATCH"]}; NO_SCRATCH: {66+counts["NO_SCRATCH"]}.\n'
            'Xác nhận các nhãn trên và tạo dataset phiên bản mới?')
        if QMessageBox.question(self, 'Xác nhận nhãn trước khi tạo dataset', question,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.worker = ExportWorker(self.store, self)
        self.worker.progress.connect(self.info.setText)
        self.worker.completed.connect(self.exported)
        self.worker.failed.connect(lambda error: QMessageBox.critical(self, 'Chưa xuất dataset thành công', error))
        self.worker.finished.connect(self.export_finished)
        # Do not alter labels or close the file lock while export is running.
        for button in self.buttons.values():
            button.setEnabled(False)
        self.previous.setEnabled(False)
        self.following.setEnabled(False)
        self.finish.setEnabled(False)
        self.worker.start()

    def exported(self, result):
        text = (f'Đã tạo {result["total_images"]} ảnh | SCRATCH: {result["label_counts"]["SCRATCH"]} | '
            f'NO_SCRATCH: {result["label_counts"]["NO_SCRATCH"]}\n'
            f'Dataset: {result["dataset"]}\nCSV: {result["labels_csv"]}')
        self.info.setText(text)
        QMessageBox.information(self, 'Dataset mới đã tạo', text)

    def export_finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.render()

    def closeEvent(self, event):
        if self.worker is not None:
            self.statusBar().showMessage('Đang kiểm tra/sao chép dataset; chờ hoàn tất rồi đóng.')
            event.ignore()
            return
        self.store.close()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init-only', action='store_true', help='Create/resume only the 8-row draft CSV; never export a dataset.')
    args = parser.parse_args()
    app = None if args.init_only else QApplication(sys.argv[:1])
    if app is not None:
        configure_font(app)
    store = None
    try:
        store = ScratchStore()
        if args.init_only:
            print(f'CSV: {store.csv_path}\nImages: 8\nLabeled: {sum(bool(r["label"]) for r in store.rows)}')
            return 0
        window = ScratchWindow(store)
        window.show()
        return app.exec_()
    except (OSError, ValueError, RuntimeError) as exc:
        if app is None:
            print(str(exc), file=sys.stderr)
        else:
            QMessageBox.critical(None, 'Không mở được công cụ', str(exc))
        return 1
    finally:
        if store is not None:
            store.close()


if __name__ == '__main__':
    sys.exit(main())
