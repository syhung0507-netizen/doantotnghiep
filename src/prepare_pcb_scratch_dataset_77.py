"""Prepare 74+3 original camera photos, with user-confirmed SCRATCH labels.

No model or camera access; preserve old labels, source bytes and hand-drawn lines.
"""

import copy
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PIL import Image

from annotate_pcb_scratches import AnnotationStore


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'datasets/pcb_scratch_v1/camera_scratch_labeled_20261110_170232_120591_5babf0dc'
OLD_ANNOTATIONS = ROOT/'datasets/pcb_scratch_v1/annotations/polylines'/BASE.name/'annotations.json'
CAMERA = ROOT/'results/mobilenet_camera_inspection'


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def main():
    protected = {p: sha(p) for p in BASE.rglob('*') if p.is_file()}
    protected[OLD_ANNOTATIONS] = sha(OLD_ANNOTATIONS)
    rows = read_csv(BASE/'labels.csv')
    fields = list(rows[0])
    require(len(rows) == 74 and Counter(r['label'] for r in rows) == {'SCRATCH': 8, 'NO_SCRATCH': 66}, 'Baseline differs from 74/8/66')
    known = {r['capture_id'] for r in rows}
    reports = []
    for rp in CAMERA.glob('*/report.json'):
        report = json.loads(rp.read_text(encoding='utf-8'))
        reports.append((report.get('snapshot', {}).get('snapshot_at', ''), rp, report))
    reports.sort(key=lambda item: item[0])
    new = [item for item in reports if item[1].parent.name not in known]
    require(len(new) == 3 and {p for _, p, _ in new} == {p for _, p, _ in reports[-3:]},
            'Expected exactly three new/latest camera reports; stop for review')
    original_rows = copy.deepcopy(rows)
    for index, (_, report_path, report) in enumerate(new, 75):
        source = Path(report['source_path']).resolve(strict=True)
        snapshot = report['snapshot']
        require(source.parent == report_path.parent.resolve() and source.name.startswith('PCB_')
            and source.suffix.lower() == '.bmp', 'Unexpected camera source')
        rows.append(dict(image_id=f'IMAGE_{index:04}', label='SCRATCH',
            label_basis='explicit_user_confirmation_all_3_new_images_are_scratch',
            labeled_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
            source_path=str(source), source_sha256=sha(source),
            decoded_pixel_sha256=snapshot['pixel_bytes_sha256'], capture_id=report_path.parent.name,
            report_path=str(report_path.relative_to(ROOT)), source_role='camera_original_full_frame',
            width=str(snapshot['width']), height=str(snapshot['height']), physical_board_group='',
            group_status='UNVERIFIED', relation_to_old66_groups='UNVERIFIED', origin='new_3_user_confirmed',
            source_review_id=f'NEW_{index-66:02}', dataset_path='', dataset_sha256=sha(source)))
    require(len(rows) == 77 and Counter(r['label'] for r in rows) == {'SCRATCH': 11, 'NO_SCRATCH': 66}, 'Target counts mismatch')
    for key in ('image_id', 'source_path', 'capture_id', 'source_sha256', 'decoded_pixel_sha256'):
        require(len({r[key] for r in rows}) == 77, f'Duplicate {key}; no image silently discarded')
    require(all(set(r) == set(fields) for r in rows), 'Manifest schema mismatch')
    for index, row in enumerate(rows, 1):
        source = Path(row['source_path']).resolve(strict=True)
        require(sha(source) == row['source_sha256'], 'Source checksum mismatch')
        protected[source] = sha(source)
        rp = ROOT/row['report_path']
        protected[rp] = sha(rp)
        report = json.loads(rp.read_text(encoding='utf-8'))
        snapshot = report['snapshot']
        require(Path(report['source_path']).resolve() == source and source.parent == rp.parent.resolve(), 'Source/report mismatch')
        require(snapshot['pixel_type'] == 17301505 and snapshot['frame_length'] == 5472*3648, 'Invalid Mono8 snapshot')
        with Image.open(source) as image:
            image.verify()
        with Image.open(source) as image:
            image.load()
            require(image.format == 'BMP' and image.size == (5472, 3648)
                and (int(row['width']), int(row['height'])) == image.size
                and (snapshot['width'], snapshot['height']) == image.size, 'Not an original 5472x3648 BMP frame')
            pixel = hashlib.sha256(image.convert('L').tobytes()).hexdigest()
            require(pixel == row['decoded_pixel_sha256'] == snapshot['pixel_bytes_sha256'], 'Snapshot pixel checksum mismatch')
        if index <= 74:
            require(sha(BASE/row['dataset_path']) == row['dataset_sha256'] == row['source_sha256'], 'Old dataset copy differs')
        if index % 25 == 0:
            print(f'Verified original camera frames {index}/77', flush=True)
    saved = json.loads(OLD_ANNOTATIONS.read_text(encoding='utf-8'))
    require(saved['dataset_csv_sha256'] == sha(BASE/'labels.csv') and saved['schema_version'] == 1, 'Old annotations do not match dataset')
    require(len(saved['images']) == 74 and len({r['image_id'] for r in saved['images']}) == 74, 'Old annotation inventory differs')
    old_lines = {r['image_id']: r for r in saved['images']}
    for row in original_rows:
        entry = old_lines[row['image_id']]
        require(entry['label'] == row['label'] and entry['source_sha256'] == row['source_sha256']
            and Path(entry['original_image_path']).resolve() == Path(row['source_path']).resolve(), 'Old annotation source/label mismatch')
        AnnotationStore.validate_entry(entry)
    count_lines = sum(len(r['polylines']) for r in saved['images'])
    require(all(sha(p) == value for p, value in protected.items()), 'Input changed during verification')
    output_root = ROOT/'datasets/pcb_scratch_v1'
    require(shutil.disk_usage(output_root).free > sum(Path(r['source_path']).stat().st_size for r in rows)+100*1024*1024, 'Insufficient disk space')
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    output = output_root/f'camera_scratch_77_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(exist_ok=False)
    for label in ('SCRATCH', 'NO_SCRATCH'):
        (output/'images'/label).mkdir(parents=True)
    for row in rows:
        source = Path(row['source_path'])
        # Retain old relative paths and labels; add only new paths for new images.
        if not row['dataset_path']:
            row['dataset_path'] = f'images/SCRATCH/{row["capture_id"]}__{source.name}'
        destination = output/row['dataset_path']
        with source.open('rb') as inp, destination.open('xb') as out:
            shutil.copyfileobj(inp, out)
        require(sha(destination) == row['source_sha256'], 'Export copy checksum mismatch')
    require(rows[:74] == original_rows, 'Existing 74 manifest rows changed')
    with (output/'labels.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    store = AnnotationStore(output/'labels.csv', output/'annotations/annotations.json')
    try:
        require(saved['coordinate_system'] == store.document['coordinate_system'], 'Old coordinate system differs')
        document = copy.deepcopy(store.document)
        for entry in document['images']:
            old = old_lines.get(entry['image_id'])
            if old is not None:
                require(all(entry[k] == old[k] for k in entry if k not in ('polylines', 'annotation_status')), 'Annotation identity differs')
                entry['polylines'] = copy.deepcopy(old['polylines'])
                entry['annotation_status'] = old['annotation_status']
        document.update(completed=False, updated_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
            migration=dict(source_json=str(OLD_ANNOTATIONS), source_sha256=protected[OLD_ANNOTATIONS],
                           migrated_images=74, migrated_polylines=count_lines, no_new_geometry_generated=True))
        store._save(document)
        store.document = document
    finally:
        store.close()
    for entry in document['images'][:74]:
        require(entry['polylines'] == old_lines[entry['image_id']]['polylines'], 'Old polyline points changed')
    require(all(not entry['polylines'] for entry in document['images'][74:]), 'New images must have no synthetic annotations')
    require(len(list((output/'images').rglob('*.bmp'))) == 77, 'Export inventory mismatch')
    require(all(sha(p) == value for p, value in protected.items()), 'Protected source changed')
    summary = dict(dataset=str(output), source_dataset=str(BASE), total_images=77,
        label_counts={'SCRATCH': 11, 'NO_SCRATCH': 66}, existing_74_labels_unchanged=True,
        new_images=[dict(source_path=r['source_path'], capture_id=r['capture_id'], label=r['label'],
                        source_sha256=r['source_sha256'], decoded_pixel_sha256=r['decoded_pixel_sha256']) for r in rows[74:]],
        original_size=[5472,3648], file_duplicates=0, pixel_duplicates=0,
        new_physical_groups='UNVERIFIED: not inferred from time, filename or label',
        migrated_manual_polylines=count_lines, scratch_images_with_existing_polylines=sum(bool(r['polylines']) for r in document['images']),
        scratch_images_pending=3, annotations=str(output/'annotations/annotations.json'),
        sources_and_old_dataset_unchanged=True, training_executed=False)
    write_json(output/'summary.json', summary)
    write_json(output/'integrity_report.json', dict(passed=True, protected_files=[
        dict(path=str(p), sha256=value) for p,value in protected.items()]))
    with (output/'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write(f'# Dataset xước PCB 77 ảnh\n\nDataset: `{output}`\n\n'
            '77 ảnh BMP gốc 5472×3648: 11 SCRATCH, 66 NO_SCRATCH. '
            'Giữ nguyên từng nhãn và dòng manifest của 74 ảnh cũ; 3 ảnh mới gán SCRATCH theo xác nhận trực tiếp người dùng.\n\n'
            + '\n'.join('- '+r['source_path'] for r in rows[74:]) + '\n\n'
            'Tất cả nguồn được xác minh source_path/report/snapshot/checksum file và pixel; không trùng ID, đường dẫn, checksum file hoặc pixel. Bản sao xuất giữ nguyên byte.\n\n'
            f'Chuyển nguyên {count_lines} nét thủ công đã lưu của 8 ảnh cũ, không đổi tọa độ hoặc polyline ID. '
            '3 ảnh mới pending với polylines rỗng. 66 NO_SCRATCH not_required. '
            'Annotation riêng trong annotations/annotations.json; tổng thể chưa hoàn tất do còn 3 ảnh mới.\n\n'
            'GROUP_A/B/C của 8 ảnh cũ giữ nguyên; nhóm vật lý 3 ảnh mới và quan hệ với dữ liệu cũ chưa xác minh. '
            'Không chia tập hoặc tự suy đoán nhóm. Không sửa ảnh gốc, dataset/annotation cũ, code camera, dữ liệu cầu hàn hoặc checkpoint. Chưa huấn luyện.\n')
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    main()
