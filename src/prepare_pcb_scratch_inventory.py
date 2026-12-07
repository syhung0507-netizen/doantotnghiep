"""Inventory camera images and copy a separate NO_SCRATCH collection.

Labels come solely from the user's no-scratch confirmation. This script never
loads bridge predictions, trains a model or changes original images/labels.
"""

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/mobilenet_camera_inspection'
EXTENSIONS = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp',
              '.gif', '.ppm', '.pgm', '.pbm', '.pnm', '.ico', '.jp2', '.j2k'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def save_csv(path, rows, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def image_role(path):
    if path.suffix.lower() == '.bmp' and path.name.startswith('PCB_'):
        return 'camera_raw'
    if path.name == 'pcb_aligned.png':
        return 'pcb_aligned'
    if path.name == 'valid_pixel_mask.png':
        return 'valid_pixel_mask'
    if path.name == 'roi_predictions.png':
        return 'roi_prediction_overlay'
    if path.name.startswith('ROI_') and path.parent.name == 'crops':
        return 'pair_roi_crop'
    return 'other_image'


def main():
    started = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    source_files = sorted(p for p in SOURCE.rglob('*') if p.is_file())
    images = [p for p in source_files if p.suffix.lower() in EXTENSIONS]
    if not images:
        raise RuntimeError(f'No images found in {SOURCE}')
    # Protect bridge training datasets, results/checkpoints and active camera code.
    protected_folders = [ROOT/'datasets/pcb_pairs_v2/training']
    protected_folders += [p for p in (ROOT/'results').glob('mobilenet_v3_small_*') if p.is_dir()]
    protected = {p: sha(p) for folder in protected_folders for p in folder.rglob('*') if p.is_file()}
    for name in ['test_2.py', 'mvs_capture.py', 'pcb_mobilenet_inspection.py',
                 'mobilenet_bridge_inference.py', 'pcb_mobilenet_data.py']:
        path = ROOT/'src'/name
        protected[path] = sha(path)
    protected.update({p: sha(p) for p in source_files})
    total_bytes = sum(p.stat().st_size for p in images)
    if shutil.disk_usage(ROOT).free < total_bytes + 100*1024*1024:
        raise RuntimeError('Insufficient space for a separate collection; original data untouched')
    output = ROOT/'datasets/pcb_scratch_v1'/f'no_scratch_{started:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    target = output/'images/NO_SCRATCH'
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    byte_groups, pixel_groups = defaultdict(list), defaultdict(list)
    created = {}
    for index, path in enumerate(images, 1):
        source_sha = protected[path]
        row = dict(image_id=f'IMAGE_{index:06}', label='NO_SCRATCH',
            label_basis='user_confirmed_all_images_have_no_scratches',
            source_path=str(path.relative_to(ROOT)),
            source_relative_path=str(path.relative_to(SOURCE)),
            capture_id=path.relative_to(SOURCE).parts[0], image_role=image_role(path),
            extension=path.suffix.lower(), format='', mode='', width='', height='', frames='',
            file_bytes=path.stat().st_size, source_sha256=source_sha,
            decoded_rgba_sha256='', valid_image=False, error='', dataset_path='',
            dataset_sha256='', exact_duplicate_of='', byte_duplicate_group='', pixel_duplicate_group='')
        try:
            with Image.open(path) as image:
                row.update(format=image.format, mode=image.mode, width=image.width,
                           height=image.height, frames=getattr(image, 'n_frames', 1))
                image.verify()
            with Image.open(path) as image:
                if getattr(image, 'n_frames', 1) != 1:
                    raise ValueError('Multi-frame image needs a separate frame inventory; no frame synthesized')
                image.load()
                pixels = hashlib.sha256(f'RGBA:{image.width}:{image.height}:'.encode('ascii'))
                pixels.update(image.convert('RGBA').tobytes())
                row['decoded_rgba_sha256'] = pixels.hexdigest()
            if sha(path) != source_sha:
                raise RuntimeError('Source file changed during image scan')
            row['valid_image'] = True
        except (OSError, ValueError, RuntimeError) as exc:
            row['error'] = str(exc)
        # Every listed image receives the explicitly confirmed label. Invalid
        # files, if any, remain listed but are not exported as usable images.
        if row['valid_image']:
            if source_sha not in created:
                destination = target/f'{source_sha}{path.suffix.lower()}'
                with path.open('rb') as inp, destination.open('xb') as out:
                    shutil.copyfileobj(inp, out)
                if sha(destination) != source_sha:
                    raise RuntimeError(f'Copy checksum mismatch: {destination}')
                created[source_sha] = (row['image_id'], destination)
            canonical, destination = created[source_sha]
            if canonical != row['image_id']:
                row['exact_duplicate_of'] = canonical
            row['dataset_path'] = str(destination.relative_to(output))
            row['dataset_sha256'] = source_sha
            pixel_groups[row['decoded_rgba_sha256']].append(row)
        byte_groups[source_sha].append(row)
        rows.append(row)
        if index % 250 == 0:
            print(f'Inventoried {index}/{len(images)} images', flush=True)
    duplicate_groups = []
    for number, (checksum, members) in enumerate(sorted(byte_groups.items()), 1):
        if len(members) < 2:
            continue
        group = f'BYTE_{number:05}'
        for row in members:
            row['byte_duplicate_group'] = group
        duplicate_groups.append(dict(kind='exact_file_sha256', group_id=group, checksum=checksum,
            count=len(members), redundant_copies=len(members)-1,
            image_ids=[r['image_id'] for r in members], paths=[r['source_path'] for r in members]))
    pixel_duplicates = []
    for number, (checksum, members) in enumerate(sorted(pixel_groups.items()), 1):
        if len(members) < 2:
            continue
        group = f'PIXEL_{number:05}'
        for row in members:
            row['pixel_duplicate_group'] = group
        pixel_duplicates.append(dict(kind='decoded_rgba_sha256', group_id=group, checksum=checksum,
            count=len(members), distinct_file_hashes=len({r['source_sha256'] for r in members}),
            image_ids=[r['image_id'] for r in members], paths=[r['source_path'] for r in members]))
    valid = [r for r in rows if r['valid_image']]
    canonical = [r for r in valid if not r['exact_duplicate_of']]
    invalid = [r for r in rows if not r['valid_image']]
    fields = list(rows[0])
    save_csv(output/'labels.csv', rows, fields)
    save_csv(output/'unique_images.csv', canonical, fields)
    save_csv(output/'invalid_images.csv', invalid, fields)
    save_json(output/'duplicate_groups.json', dict(exact_file_groups=duplicate_groups,
                                                  decoded_pixel_groups=pixel_duplicates))
    unchanged = all(sha(path) == value for path, value in protected.items())
    if not unchanged:
        raise RuntimeError('An original input changed during preparation; do not use the new collection until reviewed')
    new_files = sorted(str(p.relative_to(SOURCE)) for p in SOURCE.rglob('*')
                       if p.is_file() and p not in protected)
    role_counts = dict(Counter(r['image_role'] for r in rows))
    dimensions = Counter((r['format'], r['width'], r['height']) for r in valid)
    summary = dict(created_at=started.isoformat(), source_root=str(SOURCE), dataset_root=str(output),
        total_images_found=len(rows), valid_images=len(valid), invalid_images=len(invalid),
        no_scratch_labeled_rows=len(rows), no_scratch_valid_images=len(valid),
        exact_duplicate_groups=len(duplicate_groups),
        exact_duplicate_extra_copies=sum(g['redundant_copies'] for g in duplicate_groups),
        exact_duplicate_member_images=sum(g['count'] for g in duplicate_groups),
        unique_file_images=len(canonical), copied_file_count=len(created),
        decoded_pixel_unique_images=len(pixel_groups),
        decoded_pixel_duplicate_groups=len(pixel_duplicates),
        decoded_pixel_duplicate_extra_copies=sum(g['count']-1 for g in pixel_duplicates),
        identical_pixels_different_encodings_groups=sum(g['distinct_file_hashes']>1 for g in pixel_duplicates),
        counts_by_role=role_counts, counts_by_format=dict(Counter(r['format'] for r in valid)),
        counts_by_dimensions=[dict(format=k[0], width=k[1], height=k[2], count=v)
                              for k, v in sorted(dimensions.items(), key=lambda item: str(item[0]))],
        protected_original_files=len(protected), originals_unchanged=True,
        new_source_files_after_snapshot=new_files, label_source='Explicit user confirmation, independent of OK/BRIDGE',
        split_created=False, training_executed=False,
        duplicate_policy='Keep every source in labels.csv; store one byte-identical copy per valid file SHA256. All duplicate sources map to that copy.',
        image_role_note='Masks, bridge ROI crops and annotated previews are explicitly typed; not all records are raw PCB surface photos. No scratch-training split is created.')
    save_json(output/'summary.json', summary)
    save_json(output/'original_integrity.json', dict(passed=True, files=[
        dict(path=str(p.relative_to(ROOT)), sha256=v) for p, v in protected.items()]))
    lines = ['# Thống kê và chuẩn bị dữ liệu NO_SCRATCH', '',
        f'Nguồn: `{SOURCE}`', f'Dataset riêng: `{output}`', '',
        '| Chỉ số | Số lượng |', '|---|---:|',
        f'| Ảnh tìm thấy | {len(rows)} |', f'| Ảnh hợp lệ | {len(valid)} |',
        f'| Ảnh không hợp lệ | {len(invalid)} |', f'| Dòng nhãn NO_SCRATCH | {len(rows)} |',
        f'| Nhóm trùng nguyên file SHA-256 | {len(duplicate_groups)} |',
        f'| Bản sao dư trùng nguyên file | {summary["exact_duplicate_extra_copies"]} |',
        f'| Ảnh duy nhất nguyên file được sao chép | {len(canonical)} |',
        f'| Nhóm trùng pixel RGBA giải mã | {len(pixel_duplicates)} |',
        f'| Bản sao dư trùng pixel | {summary["decoded_pixel_duplicate_extra_copies"]} |', '',
        'Nhãn NO_SCRATCH chỉ dựa trên xác nhận người dùng. Không đọc dự đoán OK/BRIDGE để quyết định nhãn xước. Ảnh PCB lỗi cầu hàn vẫn có nhãn NO_SCRATCH.', '',
        '## Phân loại ảnh', '', '| Loại ảnh | Số lượng |', '|---|---:|']
    lines += [f'| {role} | {count} |' for role, count in role_counts.items()]
    lines += ['', 'Có cả ảnh chụp, ảnh căn chỉnh, crop hai chân, mask và ảnh phủ kết quả. Chúng đều được liệt kê theo yêu cầu; cột image_role phân biệt nguồn để tránh xem mask/overlay là ảnh bề mặt thô khi xây dựng bài toán tiếp theo.', '',
        '## Định dạng và kích thước', '', '| Định dạng | Kích thước | Số lượng |', '|---|---|---:|']
    lines += [f'| {fmt} | {w} × {h} | {count} |' for (fmt,w,h), count in sorted(dimensions.items(), key=lambda item: str(item[0]))]
    lines += ['', '## Ảnh trùng và cách lưu', '',
        'Trùng nguyên file được xác định bằng SHA-256 toàn bộ byte file. Trùng pixel được kiểm tra riêng bằng kích thước và pixel RGBA giải mã; không áp dụng EXIF rotation, cân bằng sáng, crop hoặc resize. Không coi hai ảnh chụp gần giống nhau là trùng nếu hash khác.',
        'labels.csv giữ một dòng cho mỗi ảnh nguồn, kể cả ảnh trùng; exact_duplicate_of và các mã nhóm giúp truy vết. unique_images.csv chỉ liệt kê ảnh hợp lệ duy nhất theo hash file. images/NO_SCRATCH lưu một bản sao nguyên byte cho mỗi hash hợp lệ. Không xóa hoặc gộp ảnh gốc.', '',
        '## File và bảo toàn', '', '- labels.csv: toàn bộ ảnh, nhãn, nguồn, loại ảnh, kích thước, hash và nhóm trùng.',
        '- unique_images.csv: danh sách bản sao duy nhất đã xuất.', '- invalid_images.csv: lỗi đọc ảnh nếu có.',
        '- duplicate_groups.json: toàn bộ nhóm trùng nguyên file và pixel.', '- summary.json và original_integrity.json: số lượng và kiểm tra bảo toàn.',
        f'- {len(protected)} file gốc/dataset huấn luyện/kết quả và code liên quan giữ nguyên checksum.',
        f'- File nguồn mới xuất hiện sau snapshot (nếu camera đang chụp): {len(new_files)}; không tự đưa vào lần xuất này.', '',
        'Chưa chia Train/Validation/Test, chưa có dữ liệu SCRATCH, chưa triển khai thuật toán hoặc huấn luyện. Các crop cùng lần chụp có quan hệ nguồn gốc, không được coi là các PCB vật lý độc lập.', '']
    with (output/'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    main()
