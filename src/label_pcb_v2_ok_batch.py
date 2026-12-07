"""Publish a new OK-labeled snapshot for the 172 crops approved by the user."""

import copy
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'datasets/pcb_pairs_v2/annotations/manual_review_20261030_122427_738221_b8b09cdf/review_manifest_172.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous=json.loads(SOURCE.read_text(encoding='utf-8'))
    items=previous['crops']
    if len(items)!=172 or len({r['review_id'] for r in items})!=172:
        raise ValueError('Expected exactly the 172 unique approved crops')
    source_hashes={SOURCE:sha(SOURCE)}
    for record in items:
        path=ROOT/record['crop_path']
        checksum=sha(path)
        if checksum!=record['crop_sha256']:
            raise ValueError(f'Crop changed since review manifest: {path}')
        source_hashes[path]=checksum
        source=ROOT/record['source_path']
        if source not in source_hashes:
            source_hashes[source]=sha(source)
    roi_path=ROOT/previous['source_roi_file']
    source_hashes[roi_path]=sha(roi_path)
    reference=ROOT/json.loads(roi_path.read_text(encoding='utf-8'))['source_image']
    source_hashes[reference]=sha(reference)
    now=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    run=f'ok_labels_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    annotations=ROOT/'datasets/pcb_pairs_v2/annotations'/run
    output=ROOT/'datasets/pcb_pairs_v2/crops/OK'/run
    annotations.mkdir(parents=True,exist_ok=False)
    output.mkdir(parents=True,exist_ok=False)
    labeled=[]
    for original in items:
        record=copy.deepcopy(original)
        source=ROOT/original['crop_path']
        destination=output/f'{record["review_id"]}.png'
        with destination.open('xb') as stream:
            stream.write(source.read_bytes())
        if sha(destination)!=original['crop_sha256']:
            raise RuntimeError('Labeled copy differs from source crop')
        record.update(original_crop_path=original['crop_path'],
            source_review_manifest=str(SOURCE.relative_to(ROOT)),
            crop_path=str(destination.relative_to(ROOT)),formal_label='OK',label='OK',
            label_assignment='explicit_user_batch_instruction',labeled_at=now.isoformat(),
            label_instruction='gán ok cho 172 crop đó cho tôi',
            label_note='User assigned OK to all 172, retaining all quality/uncertainty warnings. No individual manual review is inferred.')
        labeled.append(record)
    report=dict(schema_version=1,source_manifest=str(SOURCE.relative_to(ROOT)),
        source_manifest_sha256=source_hashes[SOURCE],label_assignment='explicit_user_batch_instruction',
        labeled_at=now.isoformat(),timezone='Asia/Ho_Chi_Minh',total_count=172,
        class_counts=dict(OK=172),excluded_count=0,
        quality_warning_count=sum(bool(r['quality_warnings']) for r in labeled),
        uncertain_candidate_count=sum(r['uncertain_candidate'] for r in labeled),
        note='All 172 are OK by user instruction; prior warnings and pending individual-review fields are preserved as history, not exclusion rules.',
        ok_directory=str(output.relative_to(ROOT)),crops=labeled)
    with (annotations/'labels_172.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    fields=['review_id','source_image','roi_id','original_crop_path','crop_path','crop_sha256',
            'formal_label','label_assignment','labeled_at','quality_warnings','uncertain_candidate',
            'uncertainty_reasons','manual_review_status','manual_bridge_determinability','keep','excluded']
    with (annotations/'labels_172.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for record in labeled:
            row={key:record[key] for key in fields}
            for key in ('quality_warnings','uncertainty_reasons'):
                row[key]=';'.join(row[key])
            writer.writerow(row)
    if not all(sha(path)==checksum for path,checksum in source_hashes.items()):
        raise RuntimeError('An existing source file changed')
    assert len(list(output.glob('*.png')))==172
    with (annotations/'integrity_check.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(passed=True,old_files_changed=0,ok_copies=172,
            copies_identical_to_sources=True,checked_source_files=[
                dict(path=str(path.relative_to(ROOT)),sha256=checksum)
                for path,checksum in source_hashes.items()]),stream,indent=2)
    with (annotations/'README.md').open('x',encoding='utf-8') as stream:
        stream.write('# Bộ nhãn OK: 172 crop\n\n'
            'Đã gán nhãn OK cho toàn bộ 172 crop theo yêu cầu trực tiếp của người dùng.\n'
            'Nhãn do người dùng chỉ định theo lô, không phải kết luận của mô hình hoặc '
            'xác nhận đã duyệt thủ công từng ảnh.\n\n'
            'File labels_172.csv và labels_172.json là danh sách nhãn của đợt này.\n'
            f'Ảnh OK: `{output.relative_to(ROOT)}`.\n\n'
            'Giữ nguyên 104 cảnh báo chất lượng và 7 cờ ưu tiên xem xét khả năng quan sát. '
            'Không loại mẫu nào. Các trạng thái chờ duyệt riêng từng crop được giữ làm lịch sử; '
            'nhãn chính thức trong bộ mới là OK.\n\n'
            'Đã sao chép nguyên byte, kiểm tra checksum, không sửa ảnh hay manifest cũ. '
            'Chưa tạo BRIDGE, chia tập hoặc huấn luyện; không đổi GUI/camera/pipeline.\n')
    print(json.dumps(dict(annotations=str(annotations),ok_directory=str(output),
        ok_count=172,warning_count=report['quality_warning_count'],
        uncertain_candidate_count=report['uncertain_candidate_count'],
        old_files_changed=0),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
