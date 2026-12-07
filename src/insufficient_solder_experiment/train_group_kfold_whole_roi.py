"""Compare two saved baselines with a new center + whole ROI fusion experiment."""

import csv
import json
import sys
import time
from collections import Counter

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small

from prepare_dataset import CLASSES, save_json, stamp, write_csv
from train import metrics
from train_group_kfold import DEFAULT_DATA, history_plot, matrix_files, preflight, reset_seed, sha, state_digest
from train_group_kfold_opencv import (
    BASELINE, DEFECT, FEATURES, RESULTS, FusionCrops, FusionMobileNet,
    image_features, indexed, run_epoch, validate_comparison,
)


CENTER_RUN = RESULTS / "group_kfold_opencv_fusion_20261124_173757_106760_a9776c98"
WHOLE = ("whole_mean", "whole_ge230", "whole_ge250", "whole_le50",
         "whole_p10", "whole_p50", "whole_p90", "whole_p90_minus_p10", "whole_std")
ALL_FEATURES = FEATURES + WHOLE
MODELS = {"image": "MobileNet gốc", "center": "MobileNet + OpenCV cũ",
          "whole": "MobileNet + OpenCV cũ và toàn ROI"}
PROB = "probability_insufficient_solder"


def extract(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    p10, p50, p90 = np.percentile(img, [10, 50, 90])
    mean, std = cv2.meanStdDev(img)
    whole = [mean.item(), np.mean(img >= 230), np.mean(img >= 250), np.mean(img <= 50),
             p10, p50, p90, p90 - p10, std.item()]
    return np.concatenate((image_features(path), whole))


class WholeROIMobileNet(FusionMobileNet):
    def __init__(self, imagenet):
        nn.Module.__init__(self)
        self.backbone = mobilenet_v3_small(weights=None)
        self.backbone.load_state_dict(imagenet)
        inputs = self.backbone.classifier[-1].in_features
        original = nn.Linear(inputs, 2)
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(inputs + len(ALL_FEATURES), 2)
        with torch.no_grad():
            head.weight[:, :inputs].copy_(original.weight)
            head.weight[:, inputs:].zero_()
            head.bias.copy_(original.bias)
        self.backbone.classifier[-1] = head


def fit(out, number, pcb, train, test, raw, imagenet, config):
    folder = out / f"fold_{number:02}_test_PCB_{pcb}"
    folder.mkdir()
    for name, rows in (("train", train), ("test", test)):
        write_csv(folder / f"{name}_samples.csv", rows)
    vectors = np.stack([raw[r["sample_id"]] for r in train])
    std = vectors.std(axis=0)
    scaler = dict(mean=vectors.mean(axis=0).tolist(), std=std.tolist(),
                  scale=np.where(std <= 1e-12, 1.0, std).tolist(), fit_samples=len(train))
    reset_seed(config["seed"])
    model = WholeROIMobileNet(imagenet)
    counts = Counter(r["label"] for r in train)
    weights = torch.tensor([len(train) / (2 * counts[label]) for label in CLASSES], dtype=torch.float32)
    fold = dict(fold=number, test_pcb=pcb, train_pcbs=sorted({r["physical_group_alias"] for r in train}),
                train_samples=len(train), test_samples=len(test), scaler=scaler, class_weights=weights.tolist(),
                initial_model_sha256=state_digest(model), run_config=config)
    save_json(folder / "fold_config.json", fold)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.features.parameters(), "lr": config["feature_lr"]},
        {"params": model.backbone.classifier.parameters(), "lr": config["classifier_lr"]},
    ], weight_decay=config["weight_decay"])
    loader = DataLoader(FusionCrops(DEFAULT_DATA, train, raw, scaler, True), batch_size=config["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(config["seed"]))
    history = []
    with (folder / "history.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "train_macro_f1", "seconds"])
        for epoch in range(1, config["epochs"] + 1):
            start = time.perf_counter()
            result, _, _ = run_epoch(model, loader, weights, optimizer)
            seconds = time.perf_counter() - start
            history.append(dict(epoch=epoch, train=result, seconds=seconds))
            writer.writerow([epoch, result["loss"], result["accuracy"], result["macro_f1"], seconds])
            handle.flush()
            if epoch == 1 or epoch % 5 == 0:
                print(f"PCB {pcb} epoch {epoch}: accuracy={result['accuracy']:.3f}", flush=True)
    save_json(folder / "history.json", history)
    checkpoint = folder / "final_model.pt"
    torch.save(dict(epoch=config["epochs"], model_state_dict=model.state_dict(), class_to_idx=CLASSES,
                    optimizer_state_dict=optimizer.state_dict(), fold_config=fold), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    clean_loader = DataLoader(FusionCrops(DEFAULT_DATA, train, raw, scaler, False), batch_size=config["batch_size"])
    test_loader = DataLoader(FusionCrops(DEFAULT_DATA, test, raw, scaler, False), batch_size=config["batch_size"])
    clean, _, _ = run_epoch(model, clean_loader, weights)
    evaluated, labels, scores = run_epoch(model, test_loader, weights)
    evaluated["auc"] = roc_auc_score([r["label"] == DEFECT for r in test], scores)
    predictions = [
        dict(sample_id=r["sample_id"], test_pcb=pcb, roi_id=r["roi_id"], source_path=r["source_path"],
             true_label=r["label"], predicted_label=list(CLASSES)[label], probability_insufficient_solder=score,
             probability_ok=1-score)
        for r, label, score in zip(test, labels, scores, strict=True)
    ]
    write_csv(folder / "test_predictions.csv", predictions)
    save_json(folder / "results.json", dict(train=clean, test=evaluated, checkpoint=str(checkpoint),
              checkpoint_sha256=sha(checkpoint), test_evaluations=1, fold_config=fold))
    matrix_files(folder, "test", evaluated)
    history_plot(folder, history)
    print(f"PCB {pcb}: accuracy={evaluated['accuracy']:.4f}, matrix={evaluated['confusion_matrix']}", flush=True)
    return predictions, fold["initial_model_sha256"]


def check_center(image, center):
    if image.keys() != center.keys():
        raise ValueError("Center-run sample IDs differ.")
    for key, old in image.items():
        row = center[key]
        if (any(old[k] != row[k] for k in ("fold", "test_pcb", "true_label", "roi_id", "source_path", "crop_path"))
                or row["baseline_predicted_label"] != old["predicted_label"]
                or row["predicted_label"] not in CLASSES):
            raise ValueError(f"Center-run provenance mismatch: {key}")


def summarize(out, new, image, center, reviewed):
    if len(new) != 224 or {r["sample_id"] for r in new} != image.keys():
        raise ValueError("Incomplete held-out predictions.")
    paired = []
    for r in new:
        key = r["sample_id"]
        paired.append({
            **{k: r[k] for k in ("sample_id", "test_pcb", "roi_id", "source_path", "true_label")},
            "confirmed_original_fn": key in reviewed,
            **{f"{model}_{field}": row[field]
               for model, row in (("image", image[key]), ("center", center[key]), ("whole", r))
               for field in ("predicted_label", PROB)},
            "whole_vs_center": (
                "RECOVERED" if r["true_label"] == DEFECT and r["predicted_label"] == DEFECT and center[key]["predicted_label"] == "OK"
                else "NEW_MISS" if r["true_label"] == DEFECT and r["predicted_label"] == "OK" and center[key]["predicted_label"] == DEFECT
                else "UNCHANGED" if r["predicted_label"] == center[key]["predicted_label"]
                else "CHANGED_OK_CLASS"
            ),
        })
    scores = {}
    for pcb in ("A", "B", "C", "all"):
        subset = [r for r in paired if r["test_pcb"] == pcb or pcb == "all"]
        truth = [CLASSES[r["true_label"]] for r in subset]
        scores[pcb] = {}
        for model in MODELS:
            predicted = [CLASSES[r[f"{model}_predicted_label"]] for r in subset]
            score = [float(r[f"{model}_{PROB}"]) for r in subset]
            if not np.isfinite(score).all() or not all(0 <= s <= 1 for s in score):
                raise ValueError("Invalid softmax score.")
            result = metrics(truth, predicted)
            result["auc"] = roc_auc_score(truth, score)
            misses = result["confusion_matrix"][1][0]
            old_fn = sum(r["confirmed_original_fn"] for r in subset)
            result["confirmed_fn_total"] = old_fn
            result["recovered_original_fn"] = sum(r["confirmed_original_fn"] and y == 1 for r, y in zip(subset,predicted))
            result["new_fn_vs_original"] = sum(t == 1 and y == 0 and not r["confirmed_original_fn"]
                                                for r,t,y in zip(subset,truth,predicted))
            if misses != old_fn - result["recovered_original_fn"] + result["new_fn_vs_original"]:
                raise ValueError("FN counts do not reconcile.")
            scores[pcb][model] = result
    write_csv(out / "out_of_fold_comparison.csv", paired)
    write_csv(out / "confirmed_52_fn_comparison.csv", [r for r in paired if r["confirmed_original_fn"]])
    changes = [r for r in paired if r["whole_vs_center"] in ("RECOVERED", "NEW_MISS")]
    with (out / "fn_changes_vs_center.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(changes)
    save_json(out / "aggregate_metrics.json", scores)
    for model in MODELS:
        matrix_files(out, f"aggregate_{model}", scores["all"][model])
    return scores, paired


def report(out, scores, paired):
    intro = [
        "# So sánh đặc trưng vùng tâm và toàn ROI", "",
        "GroupKFold trên 224 crop. Mỗi lượt giữ một PCB ngoài Train. "
        "Hai cấu hình trước dùng nguyên dự đoán đã lưu. Cấu hình mới khởi tạo độc lập từ ImageNet và dùng cùng "
        "seed 42, 30 epoch, batch 16, optimizer, class weights, ảnh 224×224 và augmentation nhánh ảnh.",
        "", "Cấu hình mới ghép 9 đặc trưng vùng tâm cũ và 9 đặc trưng toàn ROI vào vector MobileNet trước lớp cuối. "
        "Toàn ROI cung cấp trung bình, tỷ lệ ≥230, ≥250, ≤50, P10, P50, P90, P90 − P10 và độ lệch chuẩn cường độ. "
        "Vector lấy từ crop gốc, dùng z-score fit trên Train từng fold. Quyết định bằng argmax sau khi lưu checkpoint cuối.",
        "", "AUC dùng điểm softmax thiếu thiếc. AUC tổng gộp điểm từ ba checkpoint, "
        "nên có thể chịu ảnh hưởng của chênh lệch thang điểm giữa các fold. "
        "Đặc trưng mới được đề xuất sau khi xem ba PCB này, vì vậy kết quả là đánh giá phát triển trên dữ liệu đã quan sát.", "",
    ]
    all_lines = intro.copy()
    for pcb, group in scores.items():
        subset = [r for r in paired if r["test_pcb"] == pcb or pcb == "all"]
        name = f"PCB {pcb}" if pcb != "all" else "Tổng hợp 224 crop"
        lines = [f"## {name}", "",
                 "| Cấu hình | Accuracy | AUC | P/R/F1 OK | P/R/F1 thiếu thiếc | Ma trận | Nhận lại từ FN gốc | FN mới so với gốc |",
                 "|---|---:|---:|---|---|---|---:|---:|"]
        for key, title in MODELS.items():
            m = group[key]
            per = [" / ".join(f"{m['per_class'][label][field]:.2%}" for field in ("precision", "recall", "f1"))
                   for label in CLASSES]
            lines.append(f"| {title} | {m['accuracy']:.2%} | {m['auc']:.4f} | {per[0]} | {per[1]} | "
                         f"`{m['confusion_matrix']}` | {m['recovered_original_fn']}/{m['confirmed_fn_total']} | "
                         f"{m['new_fn_vs_original']} |")
        lines += ["", "Ma trận theo hàng nhãn thật và cột dự đoán, thứ tự OK và INSUFFICIENT_SOLDER."]
        for status, label in (("RECOVERED", "Nhận lại so với chỉ dùng vùng tâm"),
                              ("NEW_MISS", "Bỏ sót thêm so với chỉ dùng vùng tâm")):
            selected = [r["sample_id"] for r in subset if r["whole_vs_center"] == status]
            lines += ["", f"- {label} ({len(selected)}) " + (", ".join(selected) if selected else "không có.")]
        lines.append("")
        if pcb != "all":
            folder = out / f"fold_{'ABC'.index(pcb)+1:02}_test_PCB_{pcb}"
            (folder / "BAO_CAO_KET_QUA.md").write_text("\n".join(intro + lines), encoding="utf-8")
        all_lines.extend(lines)
    (out / "BAO_CAO_SO_SANH.md").write_text("\n".join(all_lines), encoding="utf-8")


def main():
    config = json.loads((CENTER_RUN / "run_config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    rows, splits, audit = preflight(DEFAULT_DATA.resolve())
    image, reviewed = validate_comparison(rows, splits)
    center = indexed(CENTER_RUN / "out_of_fold_predictions.csv")
    check_center(image, center)
    path = BASELINE / "mobilenet_v3_small-047dcff4.pth"
    if sha(path) != config["pretrained_sha256"] or not sha(path).startswith("047dcff4"):
        raise ValueError("ImageNet weights do not match the parent experiment.")
    imagenet = torch.load(path, map_location="cpu", weights_only=True)
    config.update(model="MobileNetV3-Small + OpenCV center and whole ROI", feature_order=list(ALL_FEATURES),
                  feature_support="Native clean grayscale crop. First 9 descriptors identical to center run; 9 more use every ROI pixel.",
                  compared_center_run=str(CENTER_RUN), script=sys.argv[0], opencv=cv2.__version__)
    raw = {r["sample_id"]: extract(r["crop_path"]) for r in rows}
    if not np.isfinite(np.stack(list(raw.values()))).all():
        raise ValueError("Nonfinite crop descriptors.")
    out = RESULTS / f"group_kfold_whole_roi_{stamp()}"
    out.mkdir()
    print(f"OUTPUT {out}", flush=True)
    save_json(out / "run_config.json", config)
    save_json(out / "preflight.json", audit)
    write_csv(out / "opencv_features.csv", [
        dict(sample_id=k, **dict(zip(ALL_FEATURES, values.tolist()))) for k, values in raw.items()
    ])
    predictions, starts = [], set()
    for number, pcb in enumerate("ABC", 1):
        train, test = ([rows[i] for i in indices] for indices in splits[pcb])
        subset, start = fit(out, number, pcb, train, test, raw, imagenet, config)
        predictions.extend(subset)
        starts.add(start)
    if len(starts) != 1 or any(sha(p) != h for p, h in audit["data_integrity_hashes"].items()):
        raise ValueError("Mismatched fresh model states or changed input data.")
    scores, paired = summarize(out, predictions, image, center, reviewed)
    report(out, scores, paired)
    print(f"FINISHED {out}", flush=True)


if __name__ == "__main__":
    main()
