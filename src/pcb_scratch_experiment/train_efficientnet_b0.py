"""EfficientNet-B0 on the exact eight-region MobileNet split."""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from inspect_trace_regions import CLASSES, ROOT, approved_samples, csv_rows, dump, load, new_result, sha, tensor, write_csv


BASELINE = ROOT/'results/pcb_scratch_experiment/mobilenet_random_stratified_20261201_170632_009546_81c3c5c4'
WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1
CACHE = ROOT/'results/pretrained_weights/checkpoints'/Path(WEIGHTS.url).name


def report_scores(truth, predictions):
    return classification_report(truth, predictions, labels=[0, 1], target_names=CLASSES,
                                 output_dict=True, zero_division=0)


def evaluate(model, data):
    model.eval()
    scores, decisions = [], []
    with torch.inference_mode():
        for images, _ in data:
            logits = model(images)
            scores.extend(logits.softmax(1)[:, 1].tolist())
            decisions.extend(logits.argmax(1).tolist())
    return scores, decisions


def inputs(prepared):
    originals = approved_samples()
    expected = {(name, s['number']): s for name, regions in originals.items() for s in regions}
    rows = load(prepared/'manifest.json')['samples']
    index = {(s['image'], s['number']): s for s in rows}
    if len(rows) != 240 or len(index) != 240 or expected.keys() != index.keys():
        raise ValueError('Dataset must cover the original 240 regions.')
    for key, row in index.items():
        if any(row[field] != expected[key][field] for field in ('label', 'points', 'scratches', 'source_sha256')):
            raise ValueError(f'Prepared annotations changed: {key}')
    split = csv_rows(BASELINE/'splits.csv')
    keys = [(r['image'], r['region']) for r in split]
    if len(keys) != 240 or set(keys) != index.keys():
        raise ValueError('Baseline split must contain each crop exactly once.')
    if any(r['label'] != index[key]['label'] for key, r in zip(keys, split, strict=True)):
        raise ValueError('Baseline labels and prepared data differ.')
    sets = {name: [r for r in split if r['split'] == name] for name in ('train', 'validation', 'test')}
    if [len(rows) for rows in sets.values()] != [144, 48, 48]:
        raise ValueError('Expected original 144/48/48 split.')
    return sets, index


def make_loader(rows, index, prepared, training=False):
    data = []
    for row in rows:
        sample = index[row['image'], row['region']]
        crop = cv2.imread(str(prepared/sample['crop']), 0)
        mask = cv2.imread(str(prepared/sample['mask']), 0)
        if (crop is None or mask is None or crop.shape != mask.shape or not (mask == 255).any()
                or not np.isin(mask, [0, 255]).all() or not np.all(crop[mask == 0] == 127)):
            raise ValueError(f"Invalid masked crop: {sample['crop']}")
        data.append(tensor(crop, mask))
    labels = torch.tensor([CLASSES.index(row['label']) for row in rows])
    return DataLoader(TensorDataset(torch.stack(data), labels), batch_size=16, shuffle=training,
                      generator=torch.Generator().manual_seed(42))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    old = load(BASELINE/'config.json')
    if old['split_method'] != 'stratified_random_crop' or old['seed'] != 42:
        raise ValueError('Unexpected baseline configuration.')
    prepared = Path(old['prepared'])
    splits, index = inputs(prepared)
    old_predictions = csv_rows(BASELINE/'test_predictions.csv')
    old_index = {(r['image'], r['region']): r for r in old_predictions}
    if (len(old_predictions) != 48 or len(old_index) != 48
            or old_index.keys() != {(r['image'], r['region']) for r in splits['test']}
            or any(old_index[r['image'], r['region']]['true_label'] != r['label'] for r in splits['test'])):
        raise ValueError('Baseline predictions do not match Test split.')
    if not CACHE.is_file() or not (digest := sha(CACHE.read_bytes())).startswith('7f5810bc'):
        raise ValueError(f'Missing or unexpected official ImageNet weights: {CACHE}')
    model = efficientnet_b0(weights=None)
    model.load_state_dict(torch.load(CACHE, weights_only=True, map_location='cpu'))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    optimizer = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': 1e-5},
                                  {'params': model.classifier.parameters(), 'lr': 1e-3}])
    train_count = Counter(r['label'] for r in splits['train'])
    weights = [len(splits['train'])/(2*train_count[label]) for label in CLASSES]
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    train_data = make_loader(splits['train'], index, prepared, training=True)
    val_data = make_loader(splits['validation'], index, prepared)
    val_truth = val_data.dataset.tensors[1].tolist()
    out = new_result('efficientnet_b0')
    config = dict(model='efficientnet_b0', weights=WEIGHTS.name, weights_url=WEIGHTS.url,
                  weights_sha256=digest, dataset=str(prepared), baseline=str(BASELINE), classes=list(CLASSES),
                  split_sha256=sha((BASELINE/'splits.csv').read_bytes()), template_sha256=old['template_sha256'],
                  epochs=args.epochs, seed=42, batch_size=16, input_size=224, outside_mask=127,
                  train_augmentation='horizontal_flip_batch_p0.5', class_weights=weights,
                  checkpoint_selection='max_validation_scratch_recall_then_macro_f1_then_earliest_epoch')
    dump(out/'config.json', config)
    write_csv(out/'splits.csv', csv_rows(BASELINE/'splits.csv'))
    print(f'OUTPUT {out}', flush=True)
    best = (-1., -1.)
    checkpoint = out/'best_model.pt'
    history = []
    for epoch in range(1, args.epochs+1):
        began = time.perf_counter()
        model.train()
        train_loss, correct = 0., 0
        for images, labels in train_data:
            if torch.rand(()) < .5:
                images = images.flip([-1])
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()*len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
        _, val_pred = evaluate(model, val_data)
        scores = report_scores(val_truth, val_pred)
        key = scores['SCRATCH']['recall'], scores['macro avg']['f1-score']
        entry = dict(epoch=epoch, train_loss=train_loss/len(train_data.dataset),
                     train_accuracy=correct/len(train_data.dataset), val_accuracy=scores['accuracy'],
                     val_scratch_recall=key[0], val_macro_f1=key[1], seconds=time.perf_counter()-began)
        history.append(entry)
        if key > best:
            best = key
            torch.save(dict(model_state_dict=model.state_dict(), config=config, epoch=epoch,
                            validation=scores), checkpoint)
        print(f'Epoch {epoch}: SCRATCH recall={key[0]:.1%}, macro F1={key[1]:.1%}', flush=True)
    write_csv(out/'history.csv', history)
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model.load_state_dict(saved['model_state_dict'])
    test = make_loader(splits['test'], index, prepared)
    truth = test.dataset.tensors[1].tolist()
    probabilities, predicted = evaluate(model, test)
    paired = []
    for row, pred, prob in zip(splits['test'], predicted, probabilities, strict=True):
        before = old_index[row['image'], row['region']]
        paired.append(dict(image=row['image'], region=row['region'], true_label=row['label'],
                           prediction=CLASSES[pred], scratch_score=prob,
                           baseline_prediction=before['prediction'], baseline_scratch_score=float(before['scratch_score'])))
    baseline_pred = [CLASSES.index(r['baseline_prediction']) for r in paired]
    write_csv(out/'test_predictions.csv', paired)
    results = {}
    for name, values in (('MobileNetV3-Small', baseline_pred), ('EfficientNet-B0', predicted)):
        results[name] = dict(metrics=report_scores(truth, values),
                             confusion_matrix=confusion_matrix(truth, values, labels=[0, 1]).tolist())
    dump(out/'test_report.json', dict(models=results, selected_epoch=saved['epoch'], validation=saved['validation']))
    lines = ['# EfficientNet-B0 và MobileNetV3-Small', '',
             'Cùng 240 crop có mask của 8 vùng, cùng danh sách Train 144, Validation 48 và Test 48. '
             'EfficientNet dùng ImageNet, ảnh 224×224 và seed 42. Mỗi tập Validation và Test có 10 crop SCRATCH.',
             '', f'Checkpoint EfficientNet ở epoch {saved["epoch"]}, Recall SCRATCH Validation {best[0]:.2%}. '
             'Chọn theo Recall SCRATCH cao nhất, dùng macro F1 khi bằng Recall, rồi ưu tiên epoch sớm hơn. '
             'MobileNet trước đó chọn theo macro F1 trước, nên so sánh đồng thời phản ánh kiến trúc và tiêu chí chọn checkpoint.',
             '', '| Mô hình | Accuracy | Lớp | Precision | Recall | F1 |',
             '|---|---:|---|---:|---:|---:|']
    for model_name, result in results.items():
        metrics = result['metrics']
        for label in CLASSES:
            m = metrics[label]
            lines.append(f'| {model_name} | {metrics["accuracy"]:.2%} | {label} | '
                         f'{m["precision"]:.2%} | {m["recall"]:.2%} | {m["f1-score"]:.2%} |')
    lines += ['', 'Ma trận nhầm lẫn theo hàng nhãn thật, cột dự đoán, thứ tự NO_SCRATCH và SCRATCH.', '']
    for model_name, result in results.items():
        matrix = result['confusion_matrix']
        lines.append(f'- {model_name} `{matrix}`. Bỏ sót {matrix[1][0]}/10, báo nhầm {matrix[0][1]}/38.')
    lines += ['', 'Có 25 ảnh nguồn chung giữa Train và Test. Chia theo crop có thể gây rò rỉ giữa các ảnh cùng PCB, '
              'nên kết quả chưa đại diện cho khả năng tổng quát hóa trên PCB hoàn toàn mới.']
    (out/'BAO_CAO_SO_SANH.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'FINISHED {out}', flush=True)


if __name__ == '__main__':
    main()
