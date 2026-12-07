"""Standalone 34-joint labeler; no camera connection or model inference.

python src/label_insufficient_solder.py --prepare
python src/label_insufficient_solder.py --batch datasets/pcb_insufficient_solder_v1/<batch>
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QLockFile
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow,
                            QMessageBox, QPushButton, QShortcut, QVBoxLayout, QWidget)

# Only share read-only display helpers. The bridge label store/window is not used.
from label_bridge_candidates import CropView, configure_font
from inspect_individual_solder_rois import load_inputs, make_montage
from pcb_outline import read_image, write_image
from insufficient_solder_alignment import InsufficientSolderAlignment

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'datasets/pcb_insufficient_solder_v1'
ROI_FILE = ROOT / 'results/individual_solder_rois/PCB_20261024_103452_281760/20261027_100914_705301/individual_rois.json'
INPUT_NAMES = ('PCB_20261116_163527_203566.bmp', 'PCB_20261116_163405_719480.bmp')
LABELS = ('OK', 'INSUFFICIENT_SOLDER', 'UNCERTAIN')
FIELDS = ('sample_id', 'pcb', 'roi_id', 'source_path', 'source_sha256',
          'crop_path', 'crop_sha256', 'label', 'labeled_at')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def reusable_samples(roi_path, sources):
    """Reuse verified crop files and carry human labels; never rewrite old batches."""
    result = {}
    labels_seen = {}
    wanted = {str(p): digest(p) for p in sources}
    for manifest_path in sorted(DATA_ROOT.glob('batch_*/manifest.json'), reverse=True):
        document = json.loads(manifest_path.read_text(encoding='utf-8'))
        if document.get('protected_sha256', {}).get(str(roi_path)) != digest(roi_path):
            continue
        rows = document['samples']
        csv_path = manifest_path.parent/'annotations/labels.csv'
        if csv_path.exists():
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != list(FIELDS):
                    raise ValueError(f'Cannot preserve invalid label CSV: {csv_path}')
                labeled = list(reader)
            lookup = {r['sample_id']:r for r in labeled}
            if len(labeled)!=len(rows) or len(lookup)!=len(rows):
                raise ValueError(f'Duplicate/missing labels: {csv_path}')
            for row in rows:
                saved = lookup.get(row['sample_id'])
                if saved is None or any(saved[k]!=row[k] for k in FIELDS[:-2]) or saved['label'] not in ('',*LABELS):
                    raise ValueError(f'Label metadata mismatch: {csv_path}')
            rows = labeled
        for source, expected_hash in wanted.items():
            group = [dict(r) for r in rows if r['source_path']==source]
            if not group:
                continue
            if (len(group)!=34 or sorted(r['roi_id'] for r in group)!=[f'ROI_{i:02d}' for i in range(1,35)]
                    or any(r['source_sha256']!=expected_hash or digest(r['crop_path'])!=r['crop_sha256'] for r in group)):
                raise ValueError(f'Reusable crops are missing/changed: {manifest_path}')
            for row in group:
                if row['label']:
                    previous = labels_seen.setdefault(row['sample_id'],row['label'])
                    if previous != row['label']:
                        raise ValueError(f'Conflicting existing labels: {row["sample_id"]}; no automatic resolution.')
            if source not in result or (csv_path.exists() and not result[source]['has_labels_csv']):
                result[source] = dict(rows=sorted(group,key=lambda r:r['roi_id']),
                                      manifest=str(manifest_path),has_labels_csv=csv_path.exists())
    return result


def prepare():
    """Validate both inputs and all crops before publishing a labelable batch."""
    cv2.setNumThreads(4)
    sources = []
    for name in INPUT_NAMES:
        matches = list((ROOT / 'results/mobilenet_camera_inspection').rglob(name))
        if len(matches) != 1:
            raise ValueError(f'{name}: expected one exact camera BMP, found {len(matches)}; no substitute selected.')
        sources.append(matches[0].resolve())
    roi_path, reference_path, _, reference, rois = load_inputs(ROI_FILE)
    alignment = InsufficientSolderAlignment(reference, rois)
    reuse = reusable_samples(roi_path, sources)
    protected = {str(p): digest(p) for p in (roi_path, reference_path, *sources, *alignment.protected_paths)
                 if Path(p).suffix != '.py'}
    stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
    batch = DATA_ROOT / ('batch_' + stamp + '_' + uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    report = dict(status='preparing', roi_file=str(roi_path),
                  reference_path=str(reference_path), protected_sha256=protected,
                  alignment=alignment.metadata,
                  alignment_thresholds=dict(min_supported_matches=12, min_support_fraction=.45,
                                            max_supported_distance_px=20, max_median_supported_error_px=12),
                  roi_count_per_source=34, expected_crop_count=68, sources=[], errors=[])
    prepared = []
    for source in sources:
        entry = dict(source_path=str(source), source_sha256=protected[str(source)])
        try:
            original = read_image(source)
            if original.shape[:2] != (3648, 5472):
                raise ValueError(f'Expected original 5472x3648 BMP, got {original.shape[:2]}')
            entry['image_size'] = [original.shape[1], original.shape[0]]
            result = alignment.process(original, source_sha256=entry['source_sha256'])
            aligned, valid = result['aligned'], result['valid']
            diagnostics = batch / 'aligned'
            diagnostics.mkdir(exist_ok=True)
            aligned_path = diagnostics / (source.stem+'.png')
            overlay_path = diagnostics / (source.stem+'_34_roi_overlay.png')
            write_image(aligned_path, aligned)
            write_image(overlay_path, result['overlay'])
            write_image(diagnostics / (source.stem+'_camera_2467.png'), result['camera_aligned'])
            if result['occlusion_overlay'] is not None:
                write_image(diagnostics / (source.stem+'_visible_regions.png'), result['occlusion_overlay'])
            details = {key:value for key,value in result.items()
                       if key not in ('aligned','overlay','camera_aligned','valid','occlusion_overlay')}
            write_json(diagnostics / (source.stem+'_alignment.json'), details)
            entry.update(alignment=details, aligned_path=str(aligned_path), overlay_path=str(overlay_path))
            if not result['accepted']:
                raise ValueError('Camera alignment verification rejected: '+', '.join(result['rejected_reasons']))
            crops = []
            for roi in rois:
                x, y, w, h = (roi[k] for k in ('x', 'y', 'width', 'height'))
                crop = aligned[y:y+h, x:x+w].copy()
                if crop.shape[:2] != (h,w) or not np.all(valid[y:y+h,x:x+w] == 255):
                    raise ValueError(f'ROI_{roi["id"]:02d}: missing source pixels or wrong dimensions')
                crops.append(crop)
            if len(crops) != 34:
                raise ValueError(f'{source.name}: extracted {len(crops)}/34')
            entry.update(status='aligned', crop_count=34)
            prepared.append((source, aligned, crops))
        except (ValueError, RuntimeError, OSError, cv2.error) as exc:
            entry.update(status='failed', crop_count=0, error=str(exc))
            report['errors'].append(f'{source.name}: {exc}')
        report['sources'].append(entry)
    report['protected_inputs_unchanged'] = all(digest(p) == value for p,value in protected.items())
    if not report['protected_inputs_unchanged']:
        report['errors'].append('A protected input changed during processing; batch rejected.')
    # Never publish crops if any protected image/reference changed mid-run.
    if not report['protected_inputs_unchanged']:
        prepared = []
    records = []
    for source, aligned, crops in prepared:
        previous = reuse.get(str(source))
        folder = batch / 'crops' / source.stem
        if previous is None:
            folder.mkdir(parents=True, exist_ok=False)
        alignment_dir = batch / 'aligned'
        alignment_dir.mkdir(exist_ok=True)
        write_image(alignment_dir / (source.stem+'_contact_sheet.png'), make_montage(crops, rois))
        for roi, crop in zip(rois, crops):
            roi_id = f'ROI_{roi["id"]:02d}'
            if previous is not None:
                row = previous['rows'][roi['id']-1]
                if not np.array_equal(read_image(row['crop_path']),crop):
                    raise RuntimeError(f'Existing crop pixels differ; no duplicate or overwrite: {row["crop_path"]}')
                records.append(dict(row))
                continue
            path = folder / (roi_id + '.png')
            write_image(path, crop)
            if not np.array_equal(read_image(path), crop):
                raise RuntimeError(f'PNG round trip failed: {path}')
            records.append(dict(sample_id=source.stem+'__'+roi_id, pcb=source.stem, roi_id=roi_id,
                                source_path=str(source), source_sha256=digest(source),
                                crop_path=str(path), crop_sha256=digest(path), label='', labeled_at=''))
    write_json(batch / 'manifest.json', dict(schema_version=1, samples=records, roi_file=str(roi_path), protected_sha256=protected))
    if not records:
        report.update(status='BLOCKED_ALIGNMENT',
                      saved_crop_count=len(records), labels_csv=None)
        write_json(batch / 'preparation_report.json', report)
        (batch / 'BAO_CAO.md').write_text(
            '# Chuẩn bị dữ liệu thiếu thiếc: chưa đủ hai ảnh đạt yêu cầu\n\n'
            f'Đã xuất {len(records)} crop từ ảnh đạt xác nhận camera và kiểm tra 34 ROI. '
            'Ảnh không đạt chỉ có ảnh căn chỉnh/overlay chẩn đoán, không xuất crop. '
            'Batch chưa READY, chưa tạo CSV nhãn. Không hạ ngưỡng SIFT.\n\n'
            + '\n'.join('- ' + error for error in report['errors'])
            + '\n\nChi tiết: `preparation_report.json`; ảnh đối chiếu: `aligned/`.\n', encoding='utf-8')
        raise RuntimeError(f'Only {len(records)}/68 verified crops; batch not READY. Report: '+str(batch/'preparation_report.json'))
    annotations = batch / 'annotations'
    annotations.mkdir()
    with (annotations / 'labels.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    report.update(status='PARTIAL_READY' if report['errors'] else 'READY',
                  saved_crop_count=len(records), labels_csv=str(annotations/'labels.csv'),
                  reused_crop_count=sum(len(info['rows']) for source,info in reuse.items()
                                        if any(r['source_path']==source for r in records)),
                  reused_manifests=[info['manifest'] for info in reuse.values()],
                  blocked_sources=[e['source_path'] for e in report['sources'] if e['status']=='failed'])
    write_json(batch / 'preparation_report.json', report)
    return batch


class LabelStore:
    def __init__(self, batch):
        self.batch = Path(batch).resolve()
        report = json.loads((self.batch/'preparation_report.json').read_text(encoding='utf-8'))
        if report['status'] not in ('READY','PARTIAL_READY') or report['saved_crop_count'] not in (34,68):
            raise ValueError('Batch has no labelable verified crops. See preparation_report.json.')
        self.batch_status = report['status']
        self.blocked_sources = report.get('blocked_sources',[])
        if ((self.batch_status=='READY' and report['saved_crop_count']!=68) or
                (self.batch_status=='PARTIAL_READY' and (report['saved_crop_count']!=34 or not self.blocked_sources))):
            raise ValueError('Inconsistent complete/partial batch status.')
        manifest = json.loads((self.batch/'manifest.json').read_text(encoding='utf-8'))
        for path, expected in manifest['protected_sha256'].items():
            if digest(path) != expected:
                raise ValueError(f'Original image or ROI/reference changed: {path}')
        self.csv_path = self.batch/'annotations/labels.csv'
        self.lock = QLockFile(str(self.csv_path)+'.lock')
        if not self.lock.tryLock(0):
            raise RuntimeError('Label CSV is open in another session.')
        try:
            raw = self.csv_path.read_bytes()
            reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
            if reader.fieldnames != list(FIELDS):
                raise ValueError('Invalid label CSV header.')
            self.rows = list(reader)
            lookup = {row['sample_id']: row for row in manifest['samples']}
            expected_count = report['saved_crop_count']
            if len(self.rows) != expected_count or len(lookup) != expected_count or len({r['sample_id'] for r in self.rows}) != expected_count:
                raise ValueError('Sample count/unique IDs differ from preparation report.')
            groups = {}
            self.paths = []
            for row in self.rows:
                expected = lookup.get(row['sample_id'])
                if expected is None or any(row[key] != expected[key] for key in FIELDS[:-2]):
                    raise ValueError(f'Manifest mismatch: {row["sample_id"]}')
                if row['label'] not in ('', *LABELS):
                    raise ValueError(f'Invalid label: {row["label"]}')
                path = Path(row['crop_path'])
                if digest(path) != row['crop_sha256'] or read_image(path) is None:
                    raise ValueError(f'Missing/changed crop: {path}')
                self.paths.append(path)
                groups.setdefault(row['pcb'], []).append(row['roi_id'])
            expected_ids = [f'ROI_{i:02d}' for i in range(1,35)]
            if len(groups) != expected_count//34 or any(sorted(ids) != expected_ids for ids in groups.values()):
                raise ValueError('Each source must have exactly ROI_01 through ROI_34.')
            self.last_hash = hashlib.sha256(raw).hexdigest()
        except Exception:
            self.close()
            raise

    def close(self):
        self.lock.unlock()

    def assign(self, index, label):
        if label not in LABELS:
            raise ValueError('Invalid label.')
        if digest(self.csv_path) != self.last_hash:
            raise RuntimeError('CSV changed outside this session; reopen before saving.')
        if digest(self.paths[index]) != self.rows[index]['crop_sha256']:
            raise ValueError('Crop checksum changed; label not saved.')
        changed = [dict(row) for row in self.rows]
        changed[index].update(label=label, labeled_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat())
        # Preserve every previous CSV revision. Only the private label CSV is replaced.
        backups = self.csv_path.parent/'backups'
        backups.mkdir(exist_ok=True)
        with (backups/(uuid4().hex+'.csv')).open('xb') as stream:
            stream.write(self.csv_path.read_bytes())
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=self.csv_path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(changed)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.csv_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        self.rows = changed
        self.last_hash = digest(self.csv_path)


class LabelWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.index = next((i for i,r in enumerate(store.rows) if not r['label']), 0)
        self.setWindowTitle('Gán nhãn thiếu thiếc — 34 ROI chân hàn')
        self.resize(1100,760)
        container = QWidget()
        layout = QVBoxLayout(container)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.view = CropView()
        layout.addWidget(self.view, 1)
        layout.addWidget(QLabel('Con lăn: zoom | Kéo: di chuyển | F: vừa khung | ← / →: chuyển ảnh'))
        choices = QHBoxLayout()
        names = ('1: OK — đủ thiếc', '2: INSUFFICIENT_SOLDER — thiếu thiếc', '3: UNCERTAIN — chưa xác định')
        for number, (label, title) in enumerate(zip(LABELS, names), 1):
            button = QPushButton(title)
            button.setMinimumHeight(45)
            button.clicked.connect(lambda checked=False, value=label: self.assign(value))
            choices.addWidget(button)
            QShortcut(QKeySequence(str(number)), self, activated=lambda value=label: self.assign(value))
        layout.addLayout(choices)
        nav = QHBoxLayout()
        self.previous, self.next = QPushButton('← Ảnh trước'), QPushButton('Ảnh tiếp theo →')
        self.previous.clicked.connect(lambda: self.navigate(-1))
        self.next.clicked.connect(lambda: self.navigate(1))
        nav.addWidget(self.previous)
        nav.addWidget(self.next)
        layout.addLayout(nav)
        self.statistics = QLabel()
        layout.addWidget(self.statistics)
        info = QLabel(f'Tự lưu sau mỗi lựa chọn. Có thể quay lại sửa nhãn.\nCSV: {store.csv_path}')
        info.setWordWrap(True)
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(info)
        if store.blocked_sources:
            warning = QLabel('BATCH CHƯA ĐỦ 68 MẪU — chỉ gán nhãn crop đã đạt. Ảnh đang bị chặn:\n'
                             + '\n'.join(Path(p).name for p in store.blocked_sources))
            warning.setWordWrap(True)
            warning.setStyleSheet('color:#a23b00;font-weight:bold')
            layout.addWidget(warning)
        self.setCentralWidget(container)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.navigate(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.navigate(1))
        QShortcut(QKeySequence('F'), self, activated=self.view.fit_image)
        self.render()

    def render(self):
        row = self.store.rows[self.index]
        self.view.show_crop(self.store.paths[self.index])
        total = len(self.store.rows)
        self.heading.setText(f'{self.index+1}/{total} | {row["pcb"]}.bmp | {row["roi_id"]}\nNhãn đã lưu: {row["label"] or "CHƯA GÁN"}')
        counts = Counter(r['label'] for r in self.store.rows)
        self.statistics.setText(f'Đã gán: {total-counts[""]}/{total} | Chưa gán: {counts[""]} | '
                                + ' | '.join(f'{label}: {counts[label]}' for label in LABELS))
        self.previous.setEnabled(self.index > 0)
        self.next.setEnabled(self.index < total-1)

    def assign(self, label):
        try:
            self.store.assign(self.index, label)
            self.render()
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, 'Không lưu được nhãn', str(exc))

    def navigate(self, delta):
        if 0 <= self.index+delta < len(self.store.rows):
            self.index += delta
            self.render()

    def closeEvent(self, event):
        self.store.close()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Extract exactly the two named inputs into a new batch.')
    parser.add_argument('--batch', type=Path, help='Resume verified samples in a READY/PARTIAL_READY batch.')
    args = parser.parse_args()
    if args.prepare and args.batch:
        parser.error('Choose --prepare or --batch.')
    store = None
    try:
        if args.prepare:
            batch = prepare()
            report = json.loads((batch/'preparation_report.json').read_text(encoding='utf-8'))
            print(f'Batch: {batch}\nStatus: {report["status"]}\nVerified samples: {report["saved_crop_count"]}/68')
            for source in report.get('blocked_sources',[]):
                print('BLOCKED (no crops): ' + source)
            return 0
        batch = args.batch
        if batch is None:
            ready = []
            for path in DATA_ROOT.glob('batch_*/preparation_report.json'):
                if json.loads(path.read_text(encoding='utf-8')).get('status') in ('READY','PARTIAL_READY'):
                    ready.append(path.parent)
            if not ready:
                raise ValueError('No READY batch. Run --prepare first; rejected alignment batches cannot be labeled.')
            batch = sorted(ready)[-1]
        app = QApplication(sys.argv[:1])
        configure_font(app)
        store = LabelStore(batch)
        window = LabelWindow(store)
        window.show()
        return app.exec_()
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        return 1
    finally:
        if store is not None:
            store.close()


if __name__ == '__main__':
    sys.exit(main())
