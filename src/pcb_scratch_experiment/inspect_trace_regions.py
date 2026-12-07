"""Prepare, train and inspect eight masked PCB regions, independently of Scratch V2."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import mobilenet_v3_small

from annotate_pcb_traces import load_session
from trace_batch_geometry import (
    CAMERA, CLEAN, OUTPUT, PREVIOUS, REGIONS, ROOT, SCRATCHES, TEMPLATE, alignment,
    anchors, camera_frame, load, project, sha, validate_regions,
)

RESULTS = ROOT/'results/pcb_scratch_experiment'
GROUPS = OUTPUT/'physical_pcb_groups.csv'
KNOWN = ROOT/'datasets/pcb_insufficient_solder_new_board_v1/merged_datasets/merged_nov23_nov24_224_20261124_163420_513442_d55ad492/sources.csv'
IMAGENET = ROOT/'results/pretrained_weights/checkpoints/mobilenet_v3_small-047dcff4.pth'
CLASSES = ('NO_SCRATCH', 'SCRATCH')
MEAN = torch.tensor([.485, .456, .406]).view(3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(3, 1, 1)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def new_result(kind):
    now = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    out = RESULTS/f'{kind}_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True)
    return out


def source_path(name):
    paths = list(CAMERA.glob('*/'+name))
    if len(paths) != 1:
        raise ValueError(f'Cần đúng một ảnh camera {name}, tìm thấy {len(paths)}.')
    return paths[0].resolve()


def approved_samples():
    combined = csv_rows(OUTPUT/'combined_labels_30_images.csv')
    template_raw = TEMPLATE.read_bytes()
    template = json.loads(template_raw)
    by_id = {t['id']: t['points'] for t in template['traces']}
    batch_path = OUTPUT/'manifest.json'
    batch = load(batch_path)
    if batch['template_sha256'] != sha(template_raw):
        raise ValueError('Biên mẫu thay đổi sau khi chuẩn bị batch.')
    by_image = {r['filename']: r for r in batch['images']}
    if (len(combined) != 240 or len({(r['image'], r['region']) for r in combined}) != 240
            or Counter(r['label'] for r in combined) != {'SCRATCH': 49, 'NO_SCRATCH': 191}):
        raise ValueError('CSV tổng hợp không có đúng 240 mẫu đã xác nhận.')
    sources = defaultdict(list)
    cache = {}
    for row in combined:
        name, number = row['image'], row['region']
        label_file = Path(row['label_file'])
        if label_file not in cache:
            cache[label_file] = load(label_file)
        saved = cache[label_file]
        if label_file == SCRATCHES:
            lab = load(PREVIOUS)
            record = next(r for r in lab['regions'] if r['region_number'] == number)
            if saved['image_name'] != name or saved['region_labels_sha256'] != sha(PREVIOUS.read_bytes()):
                raise ValueError('Nhãn ảnh mẫu không khớp.')
            label = 'NO_SCRATCH' if record['label'] == 'OK' else record['label']
            points, lines = by_id[record['trace_id']], saved['scratches'].get(number, [])
            digest = saved['image_sha256']
        elif label_file == CLEAN:
            approval = load(CLEAN.parent/'geometry_review.json')
            transfer = load(Path(saved['alignment_report']))
            if (approval['visual_geometry_status'] != 'USER_APPROVED' or number not in approval['approved_region_numbers']
                    or approval['source_sha256'] != saved['source_image_sha256']
                    or Path(transfer['target']).name != name or Path(saved['source_image']).name != name):
                raise ValueError('Biên ảnh sạch chưa có bản duyệt tương ứng.')
            record = next(r for r in saved['regions'] if r['region'] == number)
            label, lines = record['label'], []
            points = project(by_id[record['template_trace_id']], np.asarray(transfer['H_source_to_target'])).tolist()
            digest = saved['source_image_sha256']
        else:
            image = by_image[name]
            if (not saved['geometry_approved'] or saved['manifest_sha256'] != sha(batch_path.read_bytes())
                    or saved['filename'] != name or saved['image_sha256'] != image['sha256']):
                raise ValueError(f'Biên hoặc nhãn không khớp: {name}')
            entry = saved['regions'][number]
            label, lines = entry['label'], entry['scratches']
            points, digest = image['regions'][number]['points'], saved['image_sha256']
        if label != row['label'] or len(lines) != int(row['stroke_count']) or bool(lines) != (label == 'SCRATCH'):
            raise ValueError(f'Nhãn hoặc nét xước không khớp: {name}/{number}')
        sources[name].append(dict(number=number, points=points, label=label, scratches=lines,
                                  source_sha256=digest, label_file=str(label_file)))
    if (len(sources) != 30 or sum(len(r['scratches']) for rows in sources.values() for r in rows) != 76
            or any({r['number'] for r in rows} != set(REGIONS) for rows in sources.values())):
        raise ValueError('Cần 30 ảnh, mỗi ảnh 8 vùng và tổng 76 nét.')
    return sources


def suggest_groups(sources):
    known = {Path(r['source_path']).name: r['physical_group_alias'] for r in csv_rows(KNOWN)}
    return [dict(image=name, physical_pcb_id=known.get(name, ''),
                 provenance='previous_user_confirmation' if name in known else '',
                 scratch_regions=sum(r['label'] == 'SCRATCH' for r in rows))
            for name, rows in sorted(sources.items())]


def group_mapping(path, sources):
    rows = csv_rows(path)
    mapping = {r['image']: r['physical_pcb_id'].strip() for r in rows}
    if len(rows) != len(mapping) or mapping.keys() != sources.keys() or any(not v for v in mapping.values()):
        raise ValueError('Cần xác nhận ID PCB vật lý cho đủ 30 ảnh trước khi huấn luyện.')
    known = [r for r in suggest_groups(sources) if r['physical_pcb_id']]
    for r in known:
        for other in known:
            if ((r['physical_pcb_id'] == other['physical_pcb_id']) !=
                    (mapping[r['image']] == mapping[other['image']])):
                raise ValueError('Nhóm đã xác nhận A/B/C phải được giữ đúng quan hệ.')
    return mapping


def masked_crop(gray, coords):
    polygon = np.rint(coords).astype(np.int32)
    x, y, w, h = cv2.boundingRect(polygon)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [polygon-[x, y]], 255)
    crop = gray[y:y+h, x:x+w].copy()
    crop[mask == 0] = 127
    return crop, mask, [x, y, x+w, y+h]


def prepare():
    sources = approved_samples()
    if not GROUPS.exists():
        write_csv(GROUPS, suggest_groups(sources))
    out = new_result('prepared')
    manifest = []
    seen = {}
    for name, rows in sorted(sources.items()):
        source = source_path(name)
        gray, digest, _ = camera_frame(source)
        validate_regions({r['number']: r for r in rows}, gray.shape[1], gray.shape[0])
        seen[name] = sha(gray.tobytes())
        for row in rows:
            if digest != row['source_sha256']:
                raise ValueError(f'Checksum ảnh gốc không khớp: {name}')
            crop, mask, bbox = masked_crop(gray, row['points'])
            folder = out/row['label']/Path(name).stem/row['number']
            folder.mkdir(parents=True)
            for filename, pixels in (('crop.png', crop), ('region_mask.png', mask)):
                if not cv2.imwrite(str(folder/filename), pixels):
                    raise OSError(str(folder/filename))
            manifest.append({**row, 'image': name, 'source': str(source), 'pixel_sha256': seen[name],
                             'crop': str((folder/'crop.png').relative_to(out)),
                             'mask': str((folder/'region_mask.png').relative_to(out)),
                             'bbox_xyxy': bbox})
    dump(out/'manifest.json', dict(template_sha256=sha(TEMPLATE.read_bytes()), samples=manifest))
    print(f'{out}\n240 regions, 76 original strokes. Group file: {GROUPS}')


def tensor(crop, mask):
    h, w = crop.shape
    scale = 224/max(h, w)
    dimensions = max(1, round(w*scale)), max(1, round(h*scale))
    pixels = cv2.resize(crop, dimensions, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    resized_mask = cv2.resize(mask, dimensions, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((224, 224), 127, np.uint8)
    pixels[resized_mask == 0] = 127
    x, y = (224-dimensions[0])//2, (224-dimensions[1])//2
    canvas[y:y+dimensions[1], x:x+dimensions[0]] = pixels
    return (torch.from_numpy(canvas).float().unsqueeze(0).repeat(3, 1, 1)/255-MEAN)/STD


def choose_split(samples, mapping):
    groups = np.array([mapping[r['image']] for r in samples])
    labels = np.array([CLASSES.index(r['label']) for r in samples])
    x = np.arange(len(samples))
    if len(set(groups)) < 3:
        raise ValueError('Cần ít nhất 3 PCB vật lý để tách Train, Validation và Test.')
    best = None
    for rest, test in GroupShuffleSplit(n_splits=120, test_size=.2, random_state=42).split(x, labels, groups):
        if len(set(groups[rest])) < 2 or len(set(labels[test])) != 2:
            continue
        for train_idx, val_idx in GroupShuffleSplit(n_splits=30, test_size=.25, random_state=42).split(
                rest, labels[rest], groups[rest]):
            train, val = rest[train_idx], rest[val_idx]
            if len(set(labels[train])) != 2 or len(set(labels[val])) != 2:
                continue
            splits = (train, val, test)
            loss = sum(abs(len(idx)/len(x)-fraction) + abs(labels[idx].mean()-labels.mean())
                       for idx, fraction in zip(splits, (.6, .2, .2)))
            if best is None or loss < best[0]:
                best = loss, splits
    if best is None:
        raise ValueError('Các nhóm PCB hiện tại không tạo được ba tập có đủ hai lớp. Dừng trước huấn luyện.')
    return dict(zip(('train', 'validation', 'test'), best[1])), labels, groups


def model_for(imagenet=False):
    model = mobilenet_v3_small(weights=None)
    if imagenet:
        if not sha(IMAGENET.read_bytes()).startswith('047dcff4'):
            raise ValueError('Checksum trọng số ImageNet sai.')
        model.load_state_dict(torch.load(IMAGENET, weights_only=True, map_location='cpu'))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    return model


def train(prepared, group_file, epochs, *, stratified_random=False):
    doc = load(prepared/'manifest.json')
    samples = doc['samples']
    source = approved_samples()
    expected = {(name, r['number']): r for name, rows in source.items() for r in rows}
    if (doc['template_sha256'] != sha(TEMPLATE.read_bytes()) or len(samples) != 240
            or {(r['image'], r['number']) for r in samples} != expected.keys()
            or any(any(r[k] != expected[r['image'], r['number']][k]
                       for k in ('label', 'points', 'scratches', 'source_sha256')) for r in samples)):
        raise ValueError('Dataset đã chuẩn bị khác nhãn hoặc biên đã xác nhận.')
    labels = np.array([CLASSES.index(r['label']) for r in samples])
    if stratified_random:
        rest, test = train_test_split(np.arange(len(samples)), test_size=.2, stratify=labels, random_state=42)
        train_idx, val = train_test_split(rest, test_size=.25, stratify=labels[rest], random_state=42)
        splits = dict(train=train_idx, validation=val, test=test)
        groups = None
    else:
        mapping = group_mapping(group_file, source)
        pixels_by_group = defaultdict(set)
        for r in samples:
            pixels_by_group[r['pixel_sha256']].add(mapping[r['image']])
        if any(len(g) != 1 for g in pixels_by_group.values()):
            raise ValueError('Ảnh trùng pixel bị gán hai nhóm PCB khác nhau.')
        splits, labels, groups = choose_split(samples, mapping)
        group_sets = [set(groups[idx]) for idx in splits.values()]
        if any(a & b for i, a in enumerate(group_sets) for b in group_sets[i+1:]):
            raise ValueError('PCB vật lý xuất hiện trong nhiều tập.')
    if sorted(i for idx in splits.values() for i in idx) != list(range(len(samples))):
        raise ValueError('Mỗi crop phải xuất hiện đúng một lần trong ba tập.')
    out = new_result('mobilenet_random_stratified' if stratified_random else 'mobilenet')
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model = model_for(imagenet=True)
    optimizer = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': 1e-5},
                                   {'params': model.classifier.parameters(), 'lr': 1e-3}])
    counts = np.bincount(labels[splits['train']], minlength=2)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/(2*counts), dtype=torch.float32))
    history = []

    def loader(split):
        idx = splits[split]
        tensors = []
        for i in idx:
            r = samples[i]
            crop = cv2.imread(str(prepared/r['crop']), 0)
            mask = cv2.imread(str(prepared/r['mask']), 0)
            if crop is None or mask is None or crop.shape != mask.shape or not (mask > 0).any():
                raise ValueError(f'Crop hoặc mask hỏng: {r["image"]}/{r["number"]}')
            crop[mask == 0] = 127
            tensors.append(tensor(crop, mask))
        return DataLoader(TensorDataset(torch.stack(tensors), torch.tensor(labels[idx])),
                          batch_size=16, shuffle=split == 'train',
                          generator=torch.Generator().manual_seed(42))

    def evaluate(data):
        model.eval()
        truth, scores = [], []
        with torch.inference_mode():
            for x, y in data:
                truth.extend(y.tolist())
                scores.extend(model(x).softmax(1)[:, 1].tolist())
        predicted = [int(p > .5) for p in scores]
        return truth, scores, predicted

    split_rows = [dict(image=samples[i]['image'], region=samples[i]['number'], label=samples[i]['label'],
                       physical_pcb_id=groups[i] if groups is not None else '', split=name)
                  for name, indices in splits.items() for i in indices]
    write_csv(out/'splits.csv', split_rows)
    split_counts = {name: dict(Counter(samples[i]['label'] for i in idx)) for name, idx in splits.items()}
    image_sets = {name: {samples[i]['image'] for i in idx} for name, idx in splits.items()}
    overlap = {f'{a}_{b}': len(image_sets[a] & image_sets[b])
               for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))}
    config = dict(prepared=str(prepared.resolve()),
                  split_method='stratified_random_crop' if stratified_random else 'physical_pcb_group',
                  group_file_sha256=None if stratified_random else sha(group_file.read_bytes()),
                  template_sha256=doc['template_sha256'], classes=list(CLASSES), seed=42, epochs=epochs,
                  input_size=224, masked_outside=127, pretrained=str(IMAGENET),
                  selection='validation_macro_f1_then_scratch_recall',
                  split_counts=split_counts, shared_source_images=overlap)
    dump(out/'config.json', config)
    train_loader, val_loader = loader('train'), loader('validation')
    best = (-1, -1)
    checkpoint = out/'best_model.pt'
    for epoch in range(1, epochs+1):
        model.train()
        total, count = 0., 0
        for x, y in train_loader:
            if torch.rand(()) < .5:
                x = x.flip([-1])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(y)
            count += len(y)
        y, _, pred = evaluate(val_loader)
        validation = classification_report(y, pred, labels=[0, 1], target_names=CLASSES,
                                           zero_division=0, output_dict=True)
        score = validation['macro avg']['f1-score']
        recall = validation['SCRATCH']['recall']
        history.append(dict(epoch=epoch, train_loss=total/count, validation_accuracy=validation['accuracy'],
                            validation_macro_f1=score, validation_scratch_recall=recall))
        if (score, recall) > best:
            best = (score, recall)
            torch.save(dict(model_state_dict=model.state_dict(), config=config, epoch=epoch), checkpoint)
        print(f'Epoch {epoch}: val macro F1={score:.3f}, SCRATCH recall={recall:.3f}', flush=True)
    write_csv(out/'history.csv', history)
    selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model_state_dict'])
    y, scores, pred = evaluate(loader('test'))
    report = classification_report(y, pred, labels=[0, 1], target_names=CLASSES, zero_division=0, output_dict=True)
    matrix = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    limitation = ('Chia ngẫu nhiên theo crop có thể gây rò rỉ giữa các ảnh cùng PCB. '
                  'Kết quả chưa đại diện cho khả năng tổng quát hóa trên PCB hoàn toàn mới.')
    dump(out/'test_report.json', dict(metrics=report, auc=roc_auc_score(y, scores), confusion_matrix=matrix,
                                    checkpoint_epoch=selected['epoch'], split_counts=split_counts,
                                    shared_source_images=overlap, limitation=limitation if stratified_random else None))
    write_csv(out/'test_predictions.csv', [dict(image=samples[i]['image'], region=samples[i]['number'],
                                               true_label=CLASSES[t], prediction=CLASSES[p], scratch_score=s)
                                           for i, t, p, s in zip(splits['test'], y, pred, scores, strict=True)])
    lines = ['# Kết quả MobileNetV3-Small — xước trong 8 vùng mạch', '',
             f'Tập dữ liệu gồm {len(samples)} crop dùng mask vùng mạch. Seed 42, {epochs} epoch, '
             'trọng số khởi tạo ImageNet. Chọn checkpoint theo macro F1 của Validation và dùng Recall SCRATCH để phân xử khi bằng điểm.',
             '', '| Tập | NO_SCRATCH | SCRATCH |', '|---|---:|---:|']
    for name, counts in split_counts.items():
        lines.append(f'| {name} | {counts["NO_SCRATCH"]} | {counts["SCRATCH"]} |')
    lines += ['', f'Test Accuracy **{report["accuracy"]:.2%}**, checkpoint epoch **{selected["epoch"]}**.', '',
              '| Lớp | Precision | Recall | F1 | Support |', '|---|---:|---:|---:|---:|']
    for label in CLASSES:
        m = report[label]
        lines.append(f'| {label} | {m["precision"]:.2%} | {m["recall"]:.2%} | {m["f1-score"]:.2%} | {m["support"]} |')
    lines += ['', f'Ma trận nhầm lẫn `{matrix}`. Hàng là nhãn thật, cột là dự đoán, theo thứ tự NO_SCRATCH, SCRATCH.',
              f'Bỏ sót **{matrix[1][0]}/{sum(matrix[1])}** crop SCRATCH. Báo nhầm **{matrix[0][1]}/{sum(matrix[0])}** crop NO_SCRATCH.',
              '', f'Checkpoint `{checkpoint}`. Lịch sử từng epoch trong `history.csv`.']
    if stratified_random:
        lines += ['', '## Giới hạn của cách chia theo crop', '', limitation,
                  f'Số ảnh nguồn xuất hiện ở cả Train và Test là **{overlap["train_test"]}**. '
                  f'Train và Validation có chung {overlap["train_validation"]} ảnh nguồn.']
    (out/'BAO_CAO_KET_QUA.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(out)


def inspect(name, checkpoint):
    source = source_path(name)
    target, digest, report = camera_frame(source)
    template_name, template_bytes, ref, traces = load_session(TEMPLATE)
    _, ref_digest, ref_report = camera_frame(source_path(template_name))
    if sha(template_bytes) != ref_digest:
        raise ValueError('Ảnh mẫu không khớp bản camera.')
    out = new_result('inspection')
    try:
        H, evidence = alignment(ref, target, anchors(ref_report), anchors(report))
        if not evidence['passed']:
            raise ValueError('Căn chỉnh không đạt kiểm tra trên các điểm giữ lại.')
        geometry = {n: dict(points=project(trace['points'], H).tolist())
                    for n, trace in zip(REGIONS, traces, strict=True)}
        validate_regions(geometry, target.shape[1], target.shape[0])
    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
        dump(out/'report.json', dict(source=str(source), success=False, evaluated=0,
                                    reason=str(error), alignment=locals().get('evidence')))
        raise ValueError(f'{error} Báo cáo: {out}') from error
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['config']['template_sha256'] != sha(TEMPLATE.read_bytes()) or saved['config']['classes'] != list(CLASSES):
        raise ValueError('Checkpoint không khớp bộ 8 vùng.')
    model = model_for()
    model.load_state_dict(saved['model_state_dict'])
    model.eval()
    crops = [masked_crop(target, geometry[n]['points']) for n in REGIONS]
    with torch.inference_mode():
        probs = model(torch.stack([tensor(crop, mask) for crop, mask, _ in crops])).softmax(1).numpy()
    if probs.shape != (8, 2) or not np.isfinite(probs).all():
        raise ValueError('Dự đoán không đủ 8 vùng hợp lệ.')
    view = cv2.cvtColor(target, cv2.COLOR_GRAY2BGR)
    rows = []
    for n, p in zip(REGIONS, probs, strict=True):
        label = CLASSES[int(p.argmax())]
        points = np.rint(geometry[n]['points']).astype(np.int32)
        color = (40, 45, 250) if label == 'SCRATCH' else (40, 230, 60)
        cv2.polylines(view, [points], True, color, 6, cv2.LINE_AA)
        cv2.putText(view, n, tuple(points[0]), 0, 1.1, color, 3, cv2.LINE_AA)
        rows.append(dict(region=n, prediction=label, scratch_score=float(p[1])))
    all_points = np.concatenate([geometry[n]['points'] for n in REGIONS])
    lo = np.maximum(0, np.floor(all_points.min(0)).astype(int)-220)
    hi = np.minimum(target.shape[::-1], np.ceil(all_points.max(0)).astype(int)+220)
    board = view[lo[1]:hi[1], lo[0]:hi[0]]
    preview = cv2.resize(board, (1200, round(board.shape[0]*1200/board.shape[1])), interpolation=cv2.INTER_AREA)
    counts = Counter(r['prediction'] for r in rows)
    banner = np.full((87, 1200, 3), 245, np.uint8)
    cv2.putText(banner, f"{name} | SCRATCH {counts['SCRATCH']} / 8 | NO_SCRATCH {counts['NO_SCRATCH']} / 8",
                (12, 30), 0, .65, (20, 20, 20), 1, cv2.LINE_AA)
    for i, r in enumerate(rows):
        scratch = r['prediction'] == 'SCRATCH'
        cv2.putText(banner, r['region']+(' SCRATCH' if scratch else ' OK'),
                    (12+148*i, 64), 0, .57, (25, 25, 200) if scratch else (25, 110, 28), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(out/'preview.jpg'), np.vstack([banner, preview])):
        raise OSError('Không ghi được ảnh kết quả.')
    write_csv(out/'predictions.csv', rows)
    dump(out/'report.json', dict(source=str(source), source_sha256=digest, success=True, evaluated=8,
                                counts={k: counts[k] for k in CLASSES}, results=rows, geometry=geometry,
                                alignment=evidence, checkpoint=str(checkpoint.resolve())))
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare')
    training = commands.add_parser('train')
    training.add_argument('prepared', type=Path)
    training.add_argument('--groups', default=GROUPS, type=Path)
    training.add_argument('--epochs', type=int, default=20)
    training.add_argument('--stratified-random', action='store_true',
                          help='Split crops by label proportions without grouping physical boards')
    inspection = commands.add_parser('inspect')
    inspection.add_argument('image')
    inspection.add_argument('--checkpoint', required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    torch.set_num_threads(4)
    try:
        if args.command == 'prepare':
            prepare()
        elif args.command == 'train':
            if args.epochs < 1:
                raise ValueError('Số epoch phải lớn hơn 0.')
            train(args.prepared, args.groups, args.epochs, stratified_random=args.stratified_random)
        else:
            inspect(args.image, args.checkpoint)
    except (ValueError, OSError, KeyError, cv2.error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
