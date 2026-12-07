"""Build an isolated, unlabeled review batch using existing crops only.

Run: python src/prepare_false_positive_review.py
Then run the generated open_labeler.cmd or the command in README.md.
No inference, threshold changes, camera access or training is performed.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
CAMERA_ROOT = ROOT / 'results/mobilenet_camera_inspection'
DATASET = ROOT / 'datasets/pcb_pairs_v2/training/mobilenet_v3_small_round2_20261103_005536_386804_3bbaae91'
REVIEW_ROOT = ROOT / 'datasets/pcb_pairs_v2/annotations/false_positive_reviews'
ROIS = ('ROI_001', 'ROI_022', 'ROI_031', 'ROI_039', 'ROI_041')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def contact_sheet(path, records):
    """Resize only the comparison thumbnails, never the copied review crops."""
    width, height, columns = 410, 265, 4
    sheet = Image.new('RGB', (width * columns, height * ((len(records)+columns-1)//columns)), '#eeeeee')
    draw = ImageDraw.Draw(sheet)
    font_path = Path('C:/Windows/Fonts/consola.ttf')
    font = ImageFont.truetype(str(font_path), 13) if font_path.exists() else ImageFont.load_default()
    for index, row in enumerate(records):
        x, y = (index % columns)*width, (index // columns)*height
        title = f"{row['roi_id']} | {row['source_kind'].upper()} | UNLABELED"
        draw.text((x+8, y+7), title, fill='black', font=font)
        draw.text((x+8, y+27), row['source_group'], fill='black', font=font)
        draw.text((x+8, y+47), f"Review #{row['review_number']:03} | {row['width']} x {row['height']} px", fill='black', font=font)
        with Image.open(row['_copy']) as image:
            thumbnail = ImageOps.contain(image.convert('RGB'), (width-16, height-80))
            sheet.paste(thumbnail, (x+(width-thumbnail.width)//2, y+72+(height-80-thumbnail.height)//2))
    with path.open('xb') as stream:
        sheet.save(stream, format='PNG')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--camera-root', type=Path, default=CAMERA_ROOT)
    args = parser.parse_args()
    dataset, camera_root = args.dataset.resolve(strict=True), args.camera_root.resolve(strict=True)
    output = REVIEW_ROOT / f'review_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    images = output / 'images'
    images.mkdir()
    sheets = output / 'contact_sheets'
    sheets.mkdir()
    protected, issues, skipped, selected, records = {}, [], [], [], []

    def read_protected(path):
        data = path.read_bytes()
        protected[str(path)] = hashlib.sha256(data).hexdigest()
        return data

    # A failed capture has no usable 43-ROI set. Record it, never fabricate crops.
    for folder in sorted(camera_root.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        report_path = folder / 'report.json'
        try:
            report = json.loads(read_protected(report_path).decode('utf-8'))
        except (OSError, ValueError) as exc:
            skipped.append(dict(run=folder.name, reason=str(exc)))
            continue
        if not report.get('success'):
            skipped.append(dict(run=folder.name, reason=report.get('error', 'No successful inspection')))
            continue
        selected.append((folder, report))
        if len(selected) == 2:
            break
    if len(selected) != 2:
        issues.append(dict(reason=f'Only {len(selected)} successful camera runs available; no replacement data generated.'))

    def add(source_path, roi_id, kind, group, provenance_file, original_label='', prediction='', probability='', run=''):
        base = dict(roi_id=roi_id, source_kind=kind, source_group=group,
                    source_path=str(source_path), provenance_file=str(provenance_file),
                    original_label=original_label, model_prediction=prediction,
                    probability_bridge=probability, camera_run=run)
        if not group or not source_path:
            issues.append(dict(**base, reason='Source identity/path missing; skipped without replacement.'))
            return
        source_path = Path(source_path).resolve()
        try:
            raw = read_protected(source_path)
            with Image.open(source_path) as image:
                image.load()
                size = image.size
        except (OSError, ValueError) as exc:
            issues.append(dict(**base, reason=str(exc)))
            return
        # Existing labeler orders folder names lexically: ROI, source type, PCB.
        rank = {'camera': '01_CAMERA', 'train': '02_TRAIN', 'validation': '03_VALIDATION', 'test': '04_TEST'}[kind]
        folder_name = f'PCB_{roi_id}__{rank}__{group}'
        if run:
            folder_name += f'__{run[-8:]}'
        if Path(folder_name).name != folder_name or '\\' in folder_name:
            issues.append(dict(**base, reason='Invalid source identifier; skipped.'))
            return
        destination = images / folder_name / f'{roi_id}.png'
        destination.parent.mkdir(exist_ok=False)
        with destination.open('xb') as stream:
            stream.write(raw)
        sha = hashlib.sha256(raw).hexdigest()
        if digest(destination) != sha:
            raise RuntimeError(f'Copy checksum mismatch: {destination}')
        records.append(dict(**base, sample_id=f'{folder_name}__{roi_id}',
                            review_crop_path=str(destination.relative_to(ROOT)),
                            crop_sha256=sha, width=size[0], height=size[1], _copy=destination))

    for folder, report in selected:
        raw_source = report.get('source_path')
        if not raw_source:
            issues.append(dict(run=folder.name, reason='Missing original camera source_path; run skipped.'))
            continue
        if not Path(raw_source).is_file():
            issues.append(dict(run=folder.name, reason=f'Original camera image not found: {raw_source}; crop provenance retained from report.'))
        predictions = {p['roi_id']: p for p in report.get('predictions', [])}
        for roi in ROIS:
            p = predictions.get(roi, {})
            if not p:
                issues.append(dict(run=folder.name, roi_id=roi, reason='No prediction record for ROI; existing crop still eligible for human review.'))
            add(folder/'crops'/f'{roi}.png', roi, 'camera', Path(raw_source).stem,
                folder/'report.json', prediction=p.get('label', ''),
                probability=p.get('probability_bridge', ''), run=folder.name)

    for split in ('train', 'validation', 'test'):
        manifest = dataset/'manifests'/f'{split}.csv'
        try:
            content = read_protected(manifest).decode('utf-8-sig')
        except OSError as exc:
            issues.append(dict(source=str(manifest), reason=str(exc)))
            continue
        for row in csv.DictReader(io.StringIO(content, newline='')):
            if row['roi_id'] not in ROIS:
                continue
            crop_path = row.get('source_crop_path')
            if not crop_path or not row.get('source_group'):
                issues.append(dict(sample_id=row.get('sample_id'), reason='Missing source_crop_path/source_group; no prepared-image fallback.'))
                continue
            source = ROOT / crop_path
            if source.is_file() and digest(source) != row['source_sha256']:
                issues.append(dict(source=str(source), reason='Source crop differs from training manifest checksum; skipped.'))
                continue
            label_file = row.get('source_label_file')
            if label_file:
                label_path = ROOT / label_file
                if label_path.is_file():
                    read_protected(label_path)
                else:
                    issues.append(dict(source=str(label_path), reason='Original label file missing; training manifest provenance retained.'))
            add(source, row['roi_id'], split, row['source_group'], manifest, original_label=row['label'])

    records.sort(key=lambda r: (r['roi_id'], r['_copy'].parent.name))
    for index, row in enumerate(records, 1):
        row['review_number'] = index
    if not records:
        write_json(output/'report.json', dict(issues=issues, skipped_camera_runs=skipped, total=0))
        raise RuntimeError(f'No review images found. See {output}/report.json')
    public = [{k: v for k, v in row.items() if k != '_copy'} for row in records]
    with (output/'provenance.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(public[0]))
        writer.writeheader()
        writer.writerows(public)
    for roi in ROIS:
        subset = [r for r in records if r['roi_id'] == roi]
        if subset:
            contact_sheet(sheets/f'{roi}.png', subset)
    contact_sheet(sheets/'all_samples.png', records)

    labels = output/'labels.csv'  # Separate from images and every existing label file.
    command = [sys.executable, '-B', str(ROOT/'src/label_bridge_candidates.py'),
               '--images', str(images), '--labels', str(labels)]
    subprocess.run(command + ['--init-only'], check=True)
    with labels.open(encoding='utf-8-sig', newline='') as stream:
        initialized = list(csv.DictReader(stream))
    if len(initialized) != len(records) or any(r['label'] for r in initialized):
        raise RuntimeError('Review labels must start entirely blank.')
    if [r['sample_id'] for r in initialized] != [r['sample_id'] for r in records]:
        raise RuntimeError('Review/labeler ordering mismatch.')
    unchanged = all(digest(path) == sha for path, sha in protected.items())
    if not unchanged:
        raise RuntimeError('A source input changed during preparation; inspect the provenance before review.')
    write_json(output/'report.json', dict(
        total=len(records), counts_by_source=dict(Counter(r['source_kind'] for r in records)),
        counts_by_roi=dict(Counter(r['roi_id'] for r in records)), rois=list(ROIS),
        selected_camera_runs=[d.name for d, _ in selected], skipped_camera_runs=skipped,
        camera_selection='Two latest successful inspections; failed newer runs are listed, never synthesized.',
        issues=issues, source_inputs_unchanged=unchanged, protected_input_sha256=protected,
        review_copies_byte_identical=True, labeled_count=0,
        review_labels=str(labels), dataset=str(dataset),
        policy='Original labels and model predictions are provenance only. No labels assigned automatically.'))
    with (output/'open_labeler.cmd').open('x', encoding='utf-8') as stream:
        stream.write('@echo off\n'+subprocess.list2cmdline(command)+'\nif errorlevel 1 pause\n')
    with (output/'README.md').open('x', encoding='utf-8') as stream:
        stream.write(f'''# Bộ rà soát thủ công False Positive

Tổng {len(records)} crop, tất cả nhãn rà soát đang trống. Ảnh được sao chép nguyên byte từ crop gốc.
Sắp xếp ROI ID tăng dần, sau đó CAMERA / TRAIN / VALIDATION / TEST và PCB nguồn.
Tên thư mục hiển thị trong công cụ chứa ROI, loại nguồn và mã PCB; xem provenance.csv để truy nguồn đầy đủ.

Mở open_labeler.cmd hoặc chạy trong PowerShell:

```powershell
& {subprocess.list2cmdline(command)}
```

- 1 = OK; 2 = BRIDGE; 3 = UNCERTAIN. Nhãn lưu ngay sau mỗi lựa chọn.
- Mũi tên trái/phải hoặc nút Ảnh trước/Ảnh tiếp theo để chuyển ảnh.
- Cuộn chuột để zoom, kéo để di chuyển, F để vừa khung.
- Đóng rồi mở cùng lệnh để tiếp tục ở ảnh đầu tiên chưa gán nhãn.
- Chỉ chọn OK khi thấy rõ khoảng trống; chọn UNCERTAIN nếu không xác định được.
- Không tự coi BRIDGE của mô hình hoặc nhãn cũ là nhãn rà soát đã xác nhận.

labels.csv chỉ dành cho lần rà soát này. Công cụ không tự đưa nhãn vào bộ huấn luyện.
provenance.csv lưu nhãn cũ và dự đoán chỉ để đối chiếu; ảnh tổng hợp và công cụ không điền nhãn từ chúng.
contact_sheets chứa ảnh tổng hợp từng ROI và all_samples.png. Chỉ thumbnail trong ảnh tổng hợp được đổi kích thước.
report.json ghi nguồn, checksum, các lần camera thất bại bị bỏ qua và các ảnh/nguồn bị thiếu.
Số vấn đề thiếu/không xác định nguồn: {len(issues)}.
''')
    print(json.dumps(dict(output=str(output), total=len(records), issues=len(issues),
                          counts=dict(Counter(r['source_kind'] for r in records))), ensure_ascii=True))


if __name__ == '__main__':
    main()
