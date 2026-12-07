"""Fit MobileNetV3-Small with OpenCV brightness features in three PCB folds."""

import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import mobilenet_v3_small

from prepare_dataset import CLASSES, ROOT, read_csv, save_json, stamp, write_csv
from train import Crops, metrics
from train_group_kfold import DEFAULT_DATA, history_plot, matrix_files, preflight, reset_seed, sha, state_digest


RESULTS = ROOT / "results/pcb_insufficient_solder_new_board_v1"
BASELINE = RESULTS / "group_kfold_3pcb_20261124_164226_706063_2cf29e52"
REVIEW = RESULTS / "manual_false_negative_reviews/miss_diagnostics_20261124_171145/review.csv"
DEFECT = "INSUFFICIENT_SOLDER"
FEATURES = (
    "center_mean", "center_fraction_ge230", "center_fraction_ge250", "center_fraction_le50",
    "center_p10", "center_p50", "center_p90", "center_p90_minus_p10", "center_mean_minus_ring_mean",
)


def image_features(path):
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot decode {path}")
    height, width = gray.shape
    y, x = np.ogrid[:height, :width]
    radius2 = ((x - (width - 1) / 2) / (width / 2)) ** 2 + ((y - (height - 1) / 2) / (height / 2)) ** 2
    center = radius2 <= .64**2
    ring = (radius2 >= .77**2) & (radius2 <= .96**2)
    pixels = gray[center]
    mean = cv2.mean(gray, mask=center.astype(np.uint8))[0]
    around = cv2.mean(gray, mask=ring.astype(np.uint8))[0]
    q10, q50, q90 = np.percentile(pixels, [10, 50, 90])
    return np.array([mean, np.mean(pixels >= 230), np.mean(pixels >= 250), np.mean(pixels <= 50),
                     q10, q50, q90, q90 - q10, mean - around], dtype=np.float64)


class FusionCrops(Dataset):
    def __init__(self, data, rows, raw, scaler, training):
        self.images = Crops(data, rows, training)
        vectors = np.stack([raw[row["sample_id"]] for row in rows])
        self.features = torch.from_numpy(((vectors - scaler["mean"]) / scaler["scale"]).astype(np.float32))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, label = self.images[index]
        return image, self.features[index], label


class FusionMobileNet(nn.Module):
    def __init__(self, image_net_state):
        super().__init__()
        self.backbone = mobilenet_v3_small(weights=None)
        self.backbone.load_state_dict(image_net_state)
        inputs = self.backbone.classifier[-1].in_features
        original_head = nn.Linear(inputs, 2)
        with torch.random.fork_rng(devices=[]):
            self.backbone.classifier[-1] = nn.Linear(inputs + len(FEATURES), 2)
        with torch.no_grad():
            head = self.backbone.classifier[-1]
            head.weight[:, :inputs].copy_(original_head.weight)
            head.weight[:, inputs:].zero_()
            head.bias.copy_(original_head.bias)

    def forward(self, images, descriptors):
        model = self.backbone
        embeddings = model.avgpool(model.features(images)).flatten(1)
        for layer in list(model.classifier)[:-1]:
            embeddings = layer(embeddings)
        return model.classifier[-1](torch.cat((embeddings, descriptors), dim=1))


def run_epoch(model, loader, weights, optimizer=None):
    training = optimizer is not None
    model.train(training)
    truths, predictions, probabilities = [], [], []
    loss_total = weight_total = 0.0
    with torch.set_grad_enabled(training):
        for images, features, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images, features)
            loss_sum = nn.functional.cross_entropy(logits, labels, weight=weights, reduction="sum")
            weight_sum = weights[labels].sum()
            if training:
                (loss_sum / weight_sum).backward()
                optimizer.step()
            loss_total += loss_sum.detach().item()
            weight_total += weight_sum.item()
            truths.extend(labels.tolist())
            predictions.extend(logits.argmax(1).tolist())
            probabilities.extend(logits.detach().softmax(1)[:, 1].tolist())
    result = metrics(truths, predictions)
    result["loss"] = loss_total / weight_total
    return result, predictions, probabilities


def indexed(path):
    rows = read_csv(path)
    index = {row["sample_id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return index


def validate_comparison(rows, splits):
    baseline = indexed(BASELINE / "out_of_fold_predictions.csv")
    reviews = indexed(REVIEW)
    misses = {key for key, row in baseline.items() if row["true_label"] == DEFECT and row["predicted_label"] == "OK"}
    if baseline.keys() != {row["sample_id"] for row in rows} or len(misses) != 52 or reviews.keys() != misses:
        raise ValueError("Baseline, FN review and dataset sample IDs must match.")
    for row in rows:
        key = row["sample_id"]
        pred = baseline[key]
        expected = {"true_label": row["label"], "test_pcb": row["physical_group_alias"],
                    **{k: row[k] for k in ("physical_group_id", "roi_id", "source_path", "crop_path")}}
        if any(pred[k] != value for k, value in expected.items()) or pred["predicted_label"] not in CLASSES:
            raise ValueError(f"Baseline metadata mismatch: {key}")
        if key in misses and (
            reviews[key]["review_decision"] != "CONFIRMED_INSUFFICIENT_SOLDER"
            or any(reviews[key][k] != pred[k] for k in
                   ("true_label", "test_pcb", "roi_id", "crop_path", "source_path", "predicted_label"))
        ):
            raise ValueError(f"Review metadata mismatch: {key}")
    for number, pcb in enumerate("ABC", 1):
        folder = BASELINE / f"fold_{number:02}_test_PCB_{pcb}"
        for split, indices in zip(("train", "test"), splits[pcb]):
            old = [row["sample_id"] for row in read_csv(folder / f"{split}_samples.csv")]
            if old != [rows[i]["sample_id"] for i in indices]:
                raise ValueError(f"Fold differs from baseline: {pcb}/{split}")
    return baseline, misses


def train_fold(out, number, pcb, train_rows, test_rows, raw, imagenet, config):
    folder = out / f"fold_{number:02}_test_PCB_{pcb}"
    folder.mkdir()
    write_csv(folder / "train_samples.csv", train_rows)
    write_csv(folder / "test_samples.csv", test_rows)
    vectors = np.stack([raw[r["sample_id"]] for r in train_rows])
    std = vectors.std(axis=0)
    scaler = {"mean": vectors.mean(axis=0).tolist(), "std": std.tolist(),
              "scale": np.where(std <= 1e-12, 1.0, std).tolist(), "fit_samples": len(vectors)}
    counts = Counter(r["label"] for r in train_rows)
    weights = torch.tensor([len(train_rows) / (2 * counts[k]) for k in CLASSES], dtype=torch.float32)
    reset_seed(config["seed"])
    model = FusionMobileNet(imagenet)
    fold = {
        "fold": number, "test_pcb": pcb, "train_pcbs": sorted({r["physical_group_alias"] for r in train_rows}),
        "train_count": len(train_rows), "test_count": len(test_rows), "scaler": scaler,
        "class_weights": weights.tolist(), "initial_model_sha256": state_digest(model), "run_config": config,
    }
    save_json(folder / "fold_config.json", fold)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.features.parameters(), "lr": 1e-5},
        {"params": model.backbone.classifier.parameters(), "lr": 1e-3},
    ], weight_decay=1e-3)
    dataset = FusionCrops(DEFAULT_DATA, train_rows, raw, scaler, True)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]))
    history = []
    with (folder / "history.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "train_macro_f1", "seconds"])
        for i in range(1, config["epochs"] + 1):
            start = time.perf_counter()
            result, _, _ = run_epoch(model, loader, weights, optimizer)
            seconds = time.perf_counter() - start
            history.append(dict(epoch=i, train=result, seconds=seconds))
            writer.writerow([i, result["loss"], result["accuracy"], result["macro_f1"], seconds])
            handle.flush()
            if i == 1 or i % 5 == 0:
                print(f"PCB {pcb} epoch {i}: loss={result['loss']:.4f}, accuracy={result['accuracy']:.3f}", flush=True)
    save_json(folder / "history.json", history)
    checkpoint = folder / "final_model.pt"
    torch.save(dict(epoch=config["epochs"], model_state_dict=model.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(), class_to_idx=CLASSES, fold_config=fold), checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    clean_loader = DataLoader(FusionCrops(DEFAULT_DATA, train_rows, raw, scaler, False), batch_size=config["batch_size"])
    test_loader = DataLoader(FusionCrops(DEFAULT_DATA, test_rows, raw, scaler, False), batch_size=config["batch_size"])
    clean, _, _ = run_epoch(model, clean_loader, weights)
    test, labels, probs = run_epoch(model, test_loader, weights)
    predictions = []
    for row, label, prob in zip(test_rows, labels, probs, strict=True):
        predictions.append(dict(
            fold=number, test_pcb=pcb, sample_id=row["sample_id"], physical_group_id=row["physical_group_id"],
            source_path=row["source_path"], roi_id=row["roi_id"], crop_path=row["crop_path"], true_label=row["label"],
            predicted_label=list(CLASSES)[label], probability_ok=1-prob, probability_insufficient_solder=prob,
        ))
    write_csv(folder / "test_predictions.csv", predictions)
    result = dict(fold=number, test_pcb=pcb, train=clean, test=test, checkpoint=str(checkpoint),
                  checkpoint_sha256=sha(checkpoint), test_evaluation_count=1)
    save_json(folder / "results.json", result)
    save_json(folder / "classification_report.json", test)
    matrix_files(folder, "test", test)
    history_plot(folder, history)
    return result, predictions, fold["initial_model_sha256"]


def comparison(predictions, baseline, misses):
    rows = []
    for prediction in predictions:
        key = prediction["sample_id"]
        old = baseline[key]
        rows.append({**prediction, "baseline_predicted_label": old["predicted_label"],
                     "baseline_probability_insufficient_solder": old["probability_insufficient_solder"],
                     "confirmed_baseline_fn": key in misses})
    if len(rows) != 224 or {r["sample_id"] for r in rows} != baseline.keys():
        raise ValueError("Expected one held-out prediction per crop.")
    summaries = []
    for pcb in (*"ABC", "Tổng"):
        group = [r for r in rows if pcb == "Tổng" or r["test_pcb"] == pcb]
        truth = [CLASSES[r["true_label"]] for r in group]
        old, new = [metrics(truth, [CLASSES[r[key]] for r in group])
                    for key in ("baseline_predicted_label", "predicted_label")]
        recovered = sum(r["confirmed_baseline_fn"] and r["predicted_label"] == DEFECT for r in group)
        new_misses = sum(r["true_label"] == DEFECT and not r["confirmed_baseline_fn"]
                         and r["predicted_label"] == "OK" for r in group)
        if new["confusion_matrix"][1][0] != old["confusion_matrix"][1][0] - recovered + new_misses:
            raise ValueError("FN transition counts do not reconcile.")
        summaries.append(dict(pcb=pcb, crops=len(group), baseline=old, fusion=new,
                              reviewed_fn=sum(r["confirmed_baseline_fn"] for r in group),
                              recovered_fn=recovered, new_fn=new_misses))
    return rows, summaries


def report(out, summaries):
    intro = [
        "# MobileNetV3-Small kết hợp đặc trưng OpenCV", "",
        "Ba lượt GroupKFold trên 224 crop. Mỗi lượt giữ một PCB ngoài Train, khởi tạo từ ImageNet "
        "và lưu checkpoint ở epoch 30 trước khi dự đoán Test bằng argmax. Seed 42, batch 16 và cấu hình "
        "AdamW, class weights, xử lý ảnh 224×224 và augmentation ảnh giống thí nghiệm gốc.",
        "", "Ảnh gốc của crop cung cấp 9 đặc trưng sáng và tương phản. Vector được chuẩn hóa z-score "
        "bằng trung bình và độ lệch chuẩn của Train từng lượt, rồi nối với 1.024 đặc trưng MobileNet "
        "trước lớp phân loại. Đặc trưng OpenCV được tính trên crop chưa augmentation, còn nhánh ảnh Train "
        "vẫn dùng flip và jitter như lần trước.",
        "", "Các đặc trưng được chọn sau khi đã phân tích chính 3 PCB này. So sánh dưới đây là đánh giá "
        "phát triển trên PCB được giữ ngoài Train của từng fold. Khả năng tổng quát cần kiểm tra trên PCB khác.",
        "",
    ]
    for entry, folder in zip(summaries, [*(out / f"fold_{i:02}_test_PCB_{p}" for i, p in enumerate("ABC", 1)), out]):
        lines = intro.copy() if folder != out else None
        section = [f"## PCB {entry['pcb']} · {entry['crops']} crop", "",
                   "| Mô hình | Accuracy | Lớp | Precision | Recall | F1 |",
                   "|---|---:|---|---:|---:|---:|"]
        for key, title in (("baseline", "MobileNet gốc"), ("fusion", "MobileNet + OpenCV")):
            result = entry[key]
            for label, m in result["per_class"].items():
                section.append(f"| {title} | {result['accuracy']:.2%} | {label} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} |")
        old, new = entry["baseline"]["confusion_matrix"], entry["fusion"]["confusion_matrix"]
        section += ["", "Confusion matrix theo hàng nhãn thật, cột dự đoán, thứ tự OK và INSUFFICIENT_SOLDER.",
                    f"MobileNet gốc `{old}`. MobileNet + OpenCV `{new}`.",
                    f"Nhận lại {entry['recovered_fn']}/{entry['reviewed_fn']} mẫu bỏ sót đã xác nhận. "
                    f"Phát sinh {entry['new_fn']} bỏ sót mới. Báo nhầm trên OK từ {old[0][1]} thành {new[0][1]}.", ""]
        if lines is not None:
            (folder / "BAO_CAO_KET_QUA.md").write_text("\n".join(lines + section), encoding="utf-8")
        intro.extend(section)
    (out / "BAO_CAO_KET_QUA.md").write_text("\n".join(intro), encoding="utf-8")


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows, splits, audit = preflight(DEFAULT_DATA.resolve())
    baseline, misses = validate_comparison(rows, splits)
    weight_path = BASELINE / "mobilenet_v3_small-047dcff4.pth"
    weights_sha = sha(weight_path)
    if not weights_sha.startswith("047dcff4"):
        raise ValueError("Unexpected ImageNet weights.")
    imagenet = torch.load(weight_path, map_location="cpu", weights_only=True)
    inherited = {"epochs", "seed", "batch_size", "threads", "optimizer", "feature_lr", "classifier_lr",
                 "weight_decay", "input", "augmentation_train_only", "splitter", "deterministic_algorithms"}
    import json
    baseline_config = json.loads((BASELINE / "run_config.json").read_text(encoding="utf-8"))
    config = {k: baseline_config[k] for k in sorted(inherited)}
    config.update(data=str(DEFAULT_DATA), baseline=str(BASELINE), review=str(REVIEW), class_to_idx=CLASSES,
                  model="MobileNetV3-Small with OpenCV late feature concatenation", feature_order=list(FEATURES),
                  feature_support="Native clean grayscale crop; center rho<=.64, ring .77<=rho<=.96",
                  feature_scaler="Train only population z-score; zero variance scale=1",
                  checkpoint_policy="Fixed final epoch before held-out evaluation", decision="argmax",
                  weights=str(weight_path), pretrained_sha256=weights_sha,
                  torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  python=sys.version, opencv=cv2.__version__)
    out = RESULTS / f"group_kfold_opencv_fusion_{stamp()}"
    out.mkdir()
    save_json(out / "run_config.json", config)
    save_json(out / "preflight.json", audit)
    print(f"OUTPUT {out}", flush=True)
    raw = {r["sample_id"]: image_features(r["crop_path"]) for r in rows}
    if not np.isfinite(np.stack(list(raw.values()))).all():
        raise ValueError("Non-finite OpenCV descriptors.")
    write_csv(out / "opencv_features.csv", [
        dict(sample_id=key, **dict(zip(FEATURES, vector.tolist()))) for key, vector in raw.items()
    ])
    results, predictions, starts = [], [], set()
    for number, pcb in enumerate("ABC", 1):
        train_rows, test_rows = ([rows[i] for i in indices] for indices in splits[pcb])
        result, subset, initial_hash = train_fold(out, number, pcb, train_rows, test_rows, raw, imagenet, config)
        results.append(result)
        predictions.extend(subset)
        starts.add(initial_hash)
    if len(starts) != 1 or any(sha(path) != checksum for path, checksum in audit["data_integrity_hashes"].items()):
        raise ValueError("Initial model states differ or dataset changed during run.")
    paired, summaries = comparison(predictions, baseline, misses)
    if summaries[-1]["fusion"]["confusion_matrix"] != np.sum(
        [r["test"]["confusion_matrix"] for r in results], axis=0
    ).tolist():
        raise ValueError("Pooled confusion matrix differs from sum of folds.")
    write_csv(out / "out_of_fold_predictions.csv", paired)
    write_csv(out / "reviewed_false_negative_predictions.csv", [r for r in paired if r["confirmed_baseline_fn"]])
    save_json(out / "aggregate_metrics.json", dict(comparison=summaries, folds=results))
    matrix_files(out, "aggregate", summaries[-1]["fusion"])
    report(out, summaries)
    print(f"FINISHED {out}", flush=True)


if __name__ == "__main__":
    main()
