"""Prepare NO_SCRATCH from proven camera originals only, never derived images.

Scope: direct capture directories in results/mobilenet_camera_inspection only.
Require report.source_path, capture filename/location and snapshot pixel hash.
No bridge labels, model loading, image preprocessing or training are used.
"""

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/mobilenet_camera_inspection'
CAPTURE = re.compile(r'\d{8}_\d{6}_\d{6}_[0-9a-f]{8}')
FILENAME = re.compile(r'PCB_\d{8}_\d{6}_\d{6}\.bmp')


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def json_write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def csv_write(path, rows, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    token = f'{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    protected, rows, issues, excluded = {}, [], [], []
    # Only this specifically requested tree is enumerated. No project-wide scan.
    inventory = sorted(p for p in SOURCE.rglob('*') if p.is_file())
    for path in inventory:
        protected[path] = sha(path)
    for name in ('test_2.py', 'mvs_capture.py', 'pcb_mobilenet_inspection.py',
                 'mobilenet_bridge_inference.py', 'pcb_mobilenet_data.py'):
        path = ROOT/'src'/name
        protected[path] = sha(path)
    required = {'snapshot_at', 'frame_number', 'width', 'height',
                'frame_length', 'pixel_type', 'pixel_bytes_sha256'}
    for directory in sorted(SOURCE.iterdir()):
        if not directory.is_dir() or not CAPTURE.fullmatch(directory.name):
            issues.append(dict(path=str(directory), reason='Unexpected top-level entry; cannot prove capture origin'))
            continue
        report_path = directory/'report.json'
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
            source = Path(report['source_path']).resolve(strict=True)
            snapshot = report['snapshot']
            if (source.parent != directory.resolve() or not FILENAME.fullmatch(source.name)
                    or source.suffix.lower() != '.bmp' or not required <= snapshot.keys()):
                raise ValueError('Source location/name or snapshot metadata does not match the camera save pipeline')
            if not str(snapshot['policy']).startswith('latest complete frame copied under buffer lock'):
                raise ValueError('Snapshot origin policy not verified')
            if snapshot['pixel_type'] != 17301505:
                raise ValueError('Pixel-hash verification supports the current Mono8 capture only; do not infer another type')
            with Image.open(source) as image:
                image.verify()
            with Image.open(source) as image:
                image.load()
                width, height = image.size
                if image.format != 'BMP' or (width, height) != (snapshot['width'], snapshot['height']):
                    raise ValueError('BMP header and capture dimensions differ')
                if snapshot['frame_length'] != width*height:
                    raise ValueError('Unexpected Mono8 frame byte length')
                pixel_hash = hashlib.sha256(image.convert('L').tobytes()).hexdigest()
                if pixel_hash != snapshot['pixel_bytes_sha256']:
                    raise ValueError('Decoded BMP pixel SHA-256 differs from captured Mono8 buffer')
            rows.append(dict(image_id=f'CAMERA_{len(rows)+1:04}', label='NO_SCRATCH',
                label_basis='explicit_user_confirmation_independent_of_bridge_status',
                capture_id=directory.name, source_path=str(source.relative_to(ROOT)),
                report_path=str(report_path.relative_to(ROOT)), snapshot_at=snapshot['snapshot_at'],
                frame_number=snapshot['frame_number'], pixel_type=snapshot['pixel_type'],
                format='BMP', width=width, height=height, source_sha256=protected[source],
                decoded_pixel_sha256=pixel_hash, snapshot_pixel_hash_verified=True,
                source_role='camera_original_full_frame', dataset_path='', dataset_sha256='',
                duplicate_of='', byte_duplicate_group='', pixel_duplicate_group=''))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(dict(path=str(directory), reason=str(exc)))
    originals = {ROOT/r['source_path'] for r in rows}
    for path in inventory:
        if path.suffix.lower() in {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp'} and path not in originals:
            reason = 'derived_or_unverified_image_not_a_report_linked_camera_original'
            if path.parent.name == 'crops':
                reason = 'solder_pair_roi_crop'
            elif path.name == 'pcb_aligned.png':
                reason = 'opencv_aligned_image'
            elif path.name == 'valid_pixel_mask.png':
                reason = 'opencv_validity_mask'
            elif path.name == 'roi_predictions.png':
                reason = 'annotated_model_result'
            elif FILENAME.fullmatch(path.name):
                issues.append(dict(path=str(path), reason='Camera-like filename not verified by its capture report'))
            excluded.append(dict(path=str(path.relative_to(ROOT)), reason=reason))
    if issues:
        folder = ROOT/'results'/f'scratch_camera_preflight_STOPPED_{token}'
        folder.mkdir(exist_ok=False)
        json_write(folder/'source_questions.json', dict(source=str(SOURCE), issues=issues))
        raise RuntimeError(f'Source provenance uncertain. No dataset created. Ask user to confirm: {folder}')
    if not rows:
        raise RuntimeError('No proven camera originals found; no dataset created')
    if shutil.disk_usage(ROOT).free < sum((ROOT/r['source_path']).stat().st_size for r in rows)+100*1024*1024:
        raise RuntimeError('Insufficient space; original files untouched')
    output = ROOT/'datasets/pcb_scratch_v1'/f'camera_originals_no_scratch_{token}'
    target = output/'images/NO_SCRATCH'
    target.mkdir(parents=True, exist_ok=False)
    byte_groups, pixel_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        byte_groups[row['source_sha256']].append(row)
        pixel_groups[row['decoded_pixel_sha256']].append(row)
    duplicates = []
    for number, (checksum, members) in enumerate(byte_groups.items(), 1):
        canonical = members[0]
        source = ROOT/canonical['source_path']
        destination = target/source.name
        if destination.exists():
            # Same basename is never used to decide identity.
            destination = target/f'{canonical["capture_id"]}__{source.name}'
        with source.open('rb') as inp, destination.open('xb') as out:
            shutil.copyfileobj(inp, out)
        if sha(destination) != checksum:
            raise RuntimeError('Camera copy checksum mismatch')
        for row in members:
            row['dataset_path'] = str(destination.relative_to(output))
            row['dataset_sha256'] = checksum
            if len(members)>1:
                row['byte_duplicate_group'] = f'BYTE_{number:04}'
            if row is not canonical:
                row['duplicate_of'] = canonical['image_id']
        if len(members)>1:
            duplicates.append(dict(sha256=checksum, count=len(members),
                redundant_copies=len(members)-1, source_paths=[r['source_path'] for r in members]))
    pixel_duplicates = []
    for number, (checksum, members) in enumerate(pixel_groups.items(), 1):
        if len(members)>1:
            for row in members:
                row['pixel_duplicate_group'] = f'PIXEL_{number:04}'
            pixel_duplicates.append(dict(pixel_sha256=checksum, count=len(members),
                distinct_file_hashes=len({r['source_sha256'] for r in members}),
                source_paths=[r['source_path'] for r in members]))
    csv_write(output/'labels.csv', rows, list(rows[0]))
    csv_write(output/'unique_images.csv', [r for r in rows if not r['duplicate_of']], list(rows[0]))
    csv_write(output/'excluded_images.csv', excluded, ['path', 'reason'])
    json_write(output/'duplicate_groups.json', dict(file_sha256=duplicates, decoded_pixels=pixel_duplicates))
    # Preview is kept outside images/ and is never listed as a camera sample.
    sheet = Image.new('RGB', (6*360, ((len(rows)+5)//6)*270), '#eeeeee')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = (index%6)*360, (index//6)*270
        draw.text((x+5,y+5), row['image_id'], fill='black')
        draw.text((x+5,y+20), Path(row['source_path']).name, fill='black')
        with Image.open(ROOT/row['source_path']) as image:
            thumb = ImageOps.contain(image.convert('RGB'), (350,225))
            sheet.paste(thumb, (x+(360-thumb.width)//2,y+40+(225-thumb.height)//2))
    with (output/'camera_originals_contact_sheet.png').open('xb') as stream:
        sheet.save(stream, format='PNG')
    if not all(sha(path)==value for path,value in protected.items()):
        raise RuntimeError('A protected source changed; new collection must be reviewed before use')
    summary = dict(source_root=str(SOURCE), dataset_root=str(output),
        camera_original_images_found=len(rows), valid_camera_original_images=len(rows),
        no_scratch_count=len(rows), exact_duplicate_groups=len(duplicates),
        exact_duplicate_extra_copies=sum(g['redundant_copies'] for g in duplicates),
        unique_file_images=len(byte_groups), unique_pixel_images=len(pixel_groups),
        pixel_duplicate_groups=len(pixel_duplicates), excluded_derived_images=len(excluded),
        exclusion_counts=dict(Counter(r['reason'] for r in excluded)),
        dimensions=dict(Counter(f'{r["width"]}x{r["height"]}' for r in rows)),
        snapshot_pixel_hash_verified_count=len(rows), source_provenance_issues=issues,
        source_and_camera_files_unchanged=True, training_executed=False,
        previous_mixed_collection='Not used for this export; left intact. Use this camera-only collection instead.')
    json_write(output/'summary.json', summary)
    json_write(output/'source_integrity.json', dict(passed=True, protected_files=[
        dict(path=str(path.relative_to(ROOT)), sha256=value) for path,value in protected.items()]))
    lines = ['# NO_SCRATCH — chỉ ảnh gốc camera', '', f'Nguồn: `{SOURCE}`', f'Dataset: `{output}`', '',
        'Luồng nguồn đã kiểm tra: test_2.py/MobileNetCaptureWorker tạo thư mục timestamp+UUID; '
        'mvs_capture.py/save_frame dùng SDK HIKROBOT lưu buffer snapshot trực tiếp thành BMP. '
        'report.json/source_path trỏ chính xác tới BMP nằm trực tiếp trong thư mục lần chụp.', '',
        '| Chỉ số | Số lượng |', '|---|---:|', f'| Ảnh camera gốc xác minh được | {len(rows)} |',
        f'| Hợp lệ / gán NO_SCRATCH | {len(rows)} |', f'| Bản sao dư trùng SHA-256 file | {summary["exact_duplicate_extra_copies"]} |',
        f'| Ảnh duy nhất đã sao chép | {len(byte_groups)} |', f'| Ảnh phát sinh bị loại | {len(excluded)} |', '',
        'Không chỉ dựa tên/đuôi/kích thước: từng ảnh được đối chiếu vị trí nguồn, source_path, metadata snapshot, '
        'kích thước và SHA-256 pixel Mono8 giải mã từ BMP với hash buffer tại lúc nhấn Chụp. '
        'Đây là frame camera đầy đủ, không phải ảnh xử lý/crop/resize. Việc PCB có nằm trọn trong khung hình có thể xem thêm ở contact sheet.', '',
        'Nhãn NO_SCRATCH theo xác nhận người dùng, độc lập hoàn toàn với cầu hàn. Không dùng success/OK/BRIDGE của mô hình làm điều kiện chọn ảnh; ảnh lưu gốc của lần căn chỉnh thất bại vẫn hợp lệ về nguồn.', '',
        'Kích thước: '+str(summary['dimensions'])+'.', '',
        'Loại ảnh bị loại: '+str(summary['exclusion_counts'])+'.', '',
        'labels.csv liệt kê mọi ảnh camera đã xác minh; unique_images.csv liệt kê bản sao duy nhất. '
        'excluded_images.csv ghi danh sách ảnh phát sinh không lấy. Contact sheet chỉ để kiểm tra, nằm ngoài images/ và không có nhãn trong CSV.', '',
        'Tất cả bản sao giữ nguyên byte và có checksum. Không đọc ảnh bên ngoài thư mục nguồn đã yêu cầu, '
        'không lấy ảnh từ bộ NO_SCRATCH hỗn hợp trước đó. Không di chuyển/xóa/sửa ảnh gốc, dữ liệu MobileNet hoặc chương trình camera. Chưa huấn luyện/chia tập.', '']
    with (output/'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    main()
