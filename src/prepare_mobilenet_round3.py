"""Prepare round 3 only: preserve round-2 holdouts and add 43 human-labeled crops.

No camera, model construction, inference or training. Any validation mismatch
raises before publishing a successful dataset report. Existing files are read only.
"""

import copy
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from pcb_mobilenet_data import letterbox, normalized_array


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'datasets/pcb_pairs_v2/training/mobilenet_v3_small_round2_20261103_005536_386804_3bbaae91'
BATCH = ROOT/'datasets/pcb_pairs_v2/annotations/manual_labels/camera_capture_20261103_210907_933292_d6d83593_20261103_211310_805721_bd47aaf6'
GROUP = 'PCB_20261103_210907_934325'
CLASS = {'OK': 0, 'BRIDGE': 1}
EXPECTED = {'train': {'OK': 375, 'BRIDGE': 55},
            'validation': {'OK': 38, 'BRIDGE': 5}, 'test': {'OK': 38, 'BRIDGE': 5}}
CONFIRMED = {'PCB_20261030_202755_778761__ROI_001': 'OK',
             'PCB_20261030_202755_778761__ROI_041': 'OK'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def copy_exact(source, destination):
    with destination.open('xb') as stream:
        stream.write(source.read_bytes())
    require(sha(source) == sha(destination), f'Copy checksum mismatch: {destination}')


def unique(records, field):
    require(len({r[field] for r in records}) == len(records), f'Duplicate {field}')


def main():
    protected = {p: sha(p) for p in OLD.rglob('*') if p.is_file()}
    for folder in [ROOT/'results/mobilenet_v3_small_20261102_205120_072722_711c130f',
                   ROOT/'results/mobilenet_v3_small_20261103_005558_369520_229ca4ee']:
        protected.update({p: sha(p) for p in folder.rglob('*') if p.is_file()})
    for p in [ROOT/'src/test_2.py', BATCH/'labels.csv', BATCH/'source_manifest.json']:
        protected[p] = sha(p)
    old = read_csv(OLD/'manifests/all_samples.csv')
    fields = list(old[0])
    require(len(old) == 473, 'Round-2 sample count differs from 473')
    unique(old, 'sample_id')
    unique(old, 'source_sha256')
    require({r['label'] for r in old} == set(CLASS), 'Invalid old labels')
    split_rows = {s: read_csv(OLD/'manifests'/f'{s}.csv') for s in EXPECTED}
    for split, rows in split_rows.items():
        require(rows == [r for r in old if r['split'] == split], f'{split} manifest mismatch')
    require(Counter(r['label'] for r in split_rows['train']) == {'OK': 343, 'BRIDGE': 44},
            'Round-2 Train counts differ')
    for split in ('validation', 'test'):
        require(Counter(r['label'] for r in split_rows[split]) == EXPECTED[split], 'Holdout count mismatch')
    old_summary = json.loads((OLD/'dataset_summary.json').read_text(encoding='utf-8'))
    for entry in old_summary['source_labels']:
        p = ROOT/entry['path']
        require(sha(p) == entry['sha256'], f'Original label CSV changed: {p}')
        protected[p] = sha(p)
    for row in old:
        source = ROOT/row['source_crop_path']
        prepared = OLD/row['prepared_path']
        require(sha(source) == row['source_sha256'], f'Original crop checksum differs: {source}')
        require(sha(prepared) == row['prepared_sha256'], f'Prepared checksum differs: {prepared}')
        require(str(CLASS[row['label']]) == row['class_index'], 'Old class index mismatch')
        protected[source] = sha(source)
        with Image.open(prepared) as image:
            require(image.mode == 'RGB' and image.size == (224, 224), 'Invalid prepared image')
            image.verify()

    labels = read_csv(BATCH/'labels.csv')  # Always read the current CSV, never an old audit.
    manifest = json.loads((BATCH/'source_manifest.json').read_text(encoding='utf-8'))
    source_image = Path(manifest['source_image'])
    require(source_image.stem == GROUP, 'Wrong camera source')
    require(sha(source_image) == manifest['source_image_sha256'], 'Source BMP checksum differs')
    protected[source_image] = sha(source_image)
    require(len(labels) == 43 and Counter(r['label'] for r in labels) == {'OK': 31, 'BRIDGE': 12},
            'Current CSV must contain exactly 31 OK + 12 BRIDGE, no UNCERTAIN or unlabeled samples')
    for key in ('sample_id', 'roi_id', 'crop_path'):
        unique(labels, key)
    expected_roi = {f'ROI_{i:03}' for i in range(1, 44)}
    require({r['roi_id'] for r in labels} == expected_roi, 'Missing or unexpected ROI IDs')
    entries = manifest['records']
    require(len(entries) == 43, 'Source manifest count differs')
    unique(entries, 'roi_id')
    by_roi = {r['roi_id']: r for r in entries}
    require(set(by_roi) == expected_roi, 'Source manifest ROI set differs')
    require({p.resolve() for p in (BATCH/'images').glob('PCB_*/ROI_*.png')} ==
            {Path(r['review_crop']).resolve() for r in entries}, 'Batch crop inventory differs')
    original_folder = Path(entries[0]['original_crop']).parent
    require({p.stem for p in original_folder.glob('ROI_*.png')} == expected_roi,
            'Original camera crop inventory differs')
    additions = []
    for label in sorted(labels, key=lambda r: r['roi_id']):
        entry = by_roi[label['roi_id']]
        reviewed = ROOT/label['crop_path']
        original = Path(entry['original_crop'])
        require(reviewed.resolve() == Path(entry['review_crop']).resolve(), 'Review path mismatch')
        require(original.parent == original_folder and Path(entry['source_image']).resolve() == source_image.resolve(),
                'Camera crop has another source')
        require(label['sample_id'] == f'{reviewed.parent.name}__{label["roi_id"]}', 'Review sample ID mismatch')
        require(sha(reviewed) == sha(original) == label['crop_sha256'] == entry['crop_sha256'],
                'New crop checksum mismatch')
        protected[reviewed] = sha(reviewed)
        protected[original] = sha(original)
        additions.append(dict(sample_id=f'{GROUP}__{label["roi_id"]}', label=label['label'],
            class_index=str(CLASS[label['label']]), source_group=GROUP, physical_board_id='unknown',
            roi_id=label['roi_id'], source_crop_path=str(original.relative_to(ROOT)),
            source_sha256=sha(original), source_label_file=str((BATCH/'labels.csv').relative_to(ROOT)),
            quality_warnings='', uncertain_visibility_warning='', split='train', prepared_path='', prepared_sha256=''))
    records = copy.deepcopy(old)
    by_id = {r['sample_id']: r for r in records}
    for sample_id, label in CONFIRMED.items():
        require(sample_id in by_id and by_id[sample_id]['split'] == 'train', 'Confirmed sample missing from Train')
    require(by_id['PCB_20261030_202755_778761__ROI_001']['label'] == 'OK', 'ROI_001 original label differs')
    require(by_id['PCB_20261030_202755_778761__ROI_041']['label'] == 'BRIDGE', 'ROI_041 original label differs')
    for sample_id, label in CONFIRMED.items():
        row = by_id[sample_id]
        row['label'], row['class_index'] = label, str(CLASS[label])
        row['prepared_path'] = f'images/train/{label}/{sample_id}.png'
    records.extend(additions)
    unique(records, 'sample_id')
    unique(records, 'source_sha256')
    assignments = {}
    for row in records:
        require(assignments.setdefault(row['source_group'], row['split']) == row['split'], 'Source group leakage')
    counts = {s: dict(Counter(r['label'] for r in records if r['split'] == s)) for s in EXPECTED}
    require(counts == EXPECTED and len(records) == 516, f'Target counts differ: {counts}')
    require(not any('PCB_20261103_121322' in r['source_group'] or 'PCB_20261103_121359' in r['source_group']
                    for r in records), 'Excluded old camera crops found')

    # All input checks pass before creating the new dataset directory.
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    output = ROOT/'datasets/pcb_pairs_v2/training'/f'mobilenet_v3_small_round3_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    (output/'manifests').mkdir()
    (output/'provenance').mkdir()
    for split in EXPECTED:
        for label in CLASS:
            (output/'images'/split/label).mkdir(parents=True)
    overrides = [dict(sample_id=sample, label='OK', round2_label=next(r['label'] for r in old if r['sample_id'] == sample),
                      authority='Explicit user confirmation; applies only to round3') for sample in CONFIRMED]
    override_path = output/'provenance/label_overrides.csv'
    write_csv(override_path, overrides, list(overrides[0]))
    for sample in CONFIRMED:
        by_id[sample]['source_label_file'] = str(override_path.relative_to(ROOT))
    copy_exact(BATCH/'labels.csv', output/'provenance/new_camera_labels_snapshot.csv')
    copy_exact(BATCH/'source_manifest.json', output/'provenance/new_camera_source_manifest.json')
    old_lookup = {r['sample_id']: r for r in old}
    geometry = json.loads((OLD/'preprocessing_geometry.json').read_text(encoding='utf-8'))
    for row in records:
        if row['sample_id'] in old_lookup:
            original = OLD/old_lookup[row['sample_id']]['prepared_path']
            copy_exact(original, output/row['prepared_path'])
        else:
            with Image.open(ROOT/row['source_crop_path']) as image:
                prepared, info = letterbox(image)
            row['prepared_path'] = f'images/train/{row["label"]}/{row["sample_id"]}.png'
            with (output/row['prepared_path']).open('xb') as stream:
                prepared.save(stream, format='PNG')
            row['prepared_sha256'] = sha(output/row['prepared_path'])
            geometry['samples'].append(dict(sample_id=row['sample_id'], **info))
        path = output/row['prepared_path']
        require(sha(path) == row['prepared_sha256'], 'Output prepared checksum mismatch')
        array = normalized_array(path)
        require(array.shape == (3, 224, 224) and array.dtype == np.float32 and np.isfinite(array).all(),
                'Invalid normalized input')
    unique(records, 'prepared_sha256')
    for split in EXPECTED:
        if split in ('validation', 'test'):
            require([r for r in records if r['split'] == split] == split_rows[split], 'Holdout rows changed')
            copy_exact(OLD/'manifests'/f'{split}.csv', output/'manifests'/f'{split}.csv')
        else:
            write_csv(output/'manifests'/f'{split}.csv', [r for r in records if r['split'] == split], fields)
    write_csv(output/'manifests/all_samples.csv', records, fields)
    copy_exact(OLD/'manifests/excluded.csv', output/'manifests/excluded.csv')
    write_json(output/'preprocessing_geometry.json', geometry)
    config = json.loads((OLD/'training_config.json').read_text(encoding='utf-8'))
    config['round'] = 3
    config['round2_dataset'] = str(OLD.relative_to(ROOT))
    config['source_group_split'].update(policy='Preserve round2 splits; add only the 43 newly labeled camera crops to Train',
        assignments=assignments, group_counts={s: sum(v == s for v in assignments.values()) for s in EXPECTED},
        actual_sample_ratios={s: sum(counts[s].values())/516 for s in EXPECTED},
        comparison_holdouts_unchanged=True, physical_board_independence_verified=False)
    config['training_template']['class_weights_train_only'] = [430/(2*counts['train'][label]) for label in CLASS]
    write_json(output/'training_config.json', config)
    # Re-read exported manifests and compare exact file inventory/counts.
    require(read_csv(output/'manifests/all_samples.csv') == records, 'Exported manifest mismatch')
    require({p.resolve() for p in (output/'images').rglob('*.png')} ==
            {(output/r['prepared_path']).resolve() for r in records}, 'Output file inventory mismatch')
    require(all(sha(p) == checksum for p, checksum in protected.items()), 'Protected input changed')
    summary = dict(round=3, created_at=now.isoformat(), total_eligible=516, total_excluded=0,
        class_counts=dict(Counter(r['label'] for r in records)), split_class_counts=counts,
        group_count=len(assignments), group_assignments=assignments, new_camera_crop_count=43,
        old_camera_crop_count_added=0, label_overrides=overrides, source_group_leakage=False,
        comparison_holdouts_identical=True, physical_board_independence_verified=False,
        source_labels=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in
                       [*(ROOT/e['path'] for e in old_summary['source_labels']), BATCH/'labels.csv', override_path]],
        training_executed=False, warnings=['Physical PCB identity remains unverified; distinct source photos do not establish physical-board independence.'])
    write_json(output/'dataset_summary.json', summary)
    write_json(output/'integrity_report.json', dict(passed=True, expected_counts=EXPECTED, actual_counts=counts,
        source_crop_sha256_unique=516, prepared_sha256_unique=516, missing_images=0, invalid_labels=0,
        uncertain_included=0, old_camera_crops_included=0, source_group_leakage=False,
        holdout_manifests_byte_identical=True, holdout_prepared_images_byte_identical=True,
        protected_inputs_unchanged=True, protected_inputs=[dict(path=str(p.relative_to(ROOT)), sha256=v)
            for p, v in protected.items()], training_started=False))
    lines = ['# Dataset MobileNetV3-Small vòng 3', '', f'Đường dẫn: `{output}`', '',
        '| Tập | OK | BRIDGE | Tổng |', '|---|---:|---:|---:|']
    for split, c in counts.items():
        lines.append(f'| {split} | {c["OK"]} | {c["BRIDGE"]} | {sum(c.values())} |')
    lines += ['| Tổng | 451 | 65 | 516 |', '',
        'Giữ toàn bộ Train vòng 2; ROI_001 của PCB_20261030_202755_778761 giữ OK, ROI_041 đổi BRIDGE → OK theo xác nhận người dùng. Chỉ bản vòng 3 có điều chỉnh này; xem provenance/label_overrides.csv.', '',
        'Thêm đúng 43 crop của PCB_20261103_210907_934325.bmp: 31 OK và 12 BRIDGE, đọc trực tiếp CSV mới nhất. Không thêm 10 crop Camera cũ, không thêm lại các crop rà soát Train/Validation/Test.', '',
        'Validation và Test giữ nguyên từng dòng manifest (checksum file giống hệt), ID, nhãn, nguồn và byte ảnh đã chuẩn hóa vòng 2.', '',
        'Đầu vào RGB 224×224: letterbox bilinear giữ tỷ lệ, cùng padding và mean/std vòng 2. 473 ảnh chuẩn hóa cũ được sao chép nguyên byte; chỉ tiền xử lý mới 43 crop. Cấu hình vẫn tắt huấn luyện.', '',
        'Kiểm tra đạt: 516 ảnh đúng manifest, không thiếu ảnh, không trùng ID/đường dẫn/checksum crop nguồn hoặc PNG chuẩn hóa; không nhãn sai hoặc UNCERTAIN; các nhóm ảnh nguồn không giao nhau giữa các tập. Mọi file đầu vào được kiểm tra giữ nguyên.', '',
        '**Giới hạn:** danh tính PCB vật lý vẫn chưa xác minh. Kết quả kiểm tra nhóm ảnh và checksum không chứng minh độc lập PCB vật lý.', '',
        'Chưa huấn luyện. Không sửa dataset vòng 2, nhãn gốc, checkpoint, GUI, pipeline camera hoặc tọa độ ROI. Chi tiết kiểm tra: integrity_report.json; thống kê: dataset_summary.json.', '']
    with (output/'REPORT.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(output=str(output), counts=counts, total=516, integrity_passed=True,
                          training_started=False), ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
