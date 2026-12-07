"""Measure crop appearance and exploratory outlines without using a model."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4
from datetime import datetime

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_joint_area import measure_outline


ROOT = Path(__file__).resolve().parents[2]
BRANCH = "pcb_insufficient_solder_new_board_v1"
DATA = ROOT / "datasets" / BRANCH / "merged_datasets/merged_nov23_nov24_224_20261124_163420_513442_d55ad492"
RESULTS = ROOT / "results" / BRANCH
RUN = RESULTS / "group_kfold_3pcb_20261124_164226_706063_2cf29e52"
REVIEW = RESULTS / "manual_false_negative_reviews/miss_diagnostics_20261124_171145/review.csv"
DEFECT = "INSUFFICIENT_SOLDER"
GROUPS = ("OK", "TP", "FN")
FEATURES = {
    "center_mean": "Sáng trung bình vùng tâm",
    "center_ge230": "Tỷ lệ tâm ≥230",
    "center_ge250": "Tỷ lệ tâm ≥250",
    "center_le50": "Tỷ lệ tâm ≤50",
    "center_p90_p10": "P90 − P10 vùng tâm",
    "center_minus_ring": "Sáng tâm − vành",
    "bright_largest_fraction": "Vùng sáng lớn nhất / vùng tâm",
    "bright_occupied_quadrants": "Số góc phần tư có vùng sáng ≥5%",
    "outline_fraction": "Diện tích ellipse biên / crop",
    "outline_aspect": "Tỷ số trục ellipse",
}


def read_index(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["sample_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Trùng ID trong {path}")
    return indexed


def input_rows():
    samples = read_index(DATA / "samples.csv")
    predictions = read_index(RUN / "out_of_fold_predictions.csv")
    reviews = read_index(REVIEW)
    misses = {key for key, row in predictions.items()
              if row["true_label"] == DEFECT and row["predicted_label"] == "OK"}
    if (
        len(samples) != 224 or samples.keys() != predictions.keys()
        or len(misses) != 52 or misses != reviews.keys()
        or Counter(row["label"] for row in samples.values()) != {"OK": 96, DEFECT: 128}
    ):
        raise ValueError("Danh sách dataset, dự đoán và 52 mẫu duyệt không khớp.")
    for key, row in samples.items():
        pred = predictions[key]
        if (
            row["label"] != pred["true_label"]
            or row["physical_group_alias"] != pred["test_pcb"]
            or any(row[k] != pred[k] for k in ("roi_id", "crop_path", "source_path"))
            or pred["predicted_label"] not in {"OK", DEFECT}
        ):
            raise ValueError(f"Metadata không khớp: {key}")
        if key in misses:
            review = reviews[key]
            if review["review_decision"] != "CONFIRMED_INSUFFICIENT_SOLDER" or any(
                review[k] != pred[k] for k in ("roi_id", "crop_path", "source_path", "true_label")
            ):
                raise ValueError(f"Mẫu duyệt không khớp: {key}")
        cohort = "OK" if row["label"] == "OK" else ("FN" if key in misses else "TP")
        yield {
            "sample_id": key, "pcb": pred["test_pcb"], "roi_id": row["roi_id"],
            "pad_size_group": "ROI_001–009" if int(row["roi_id"].split("_")[-1]) <= 9 else "ROI_010–032",
            "label": row["label"], "predicted_label": pred["predicted_label"],
            "probability_insufficient_solder": pred["probability_insufficient_solder"],
            "cohort": cohort, "source_path": row["source_path"], "crop_path": row["crop_path"],
        }


def features(gray):
    height, width = gray.shape
    y, x = np.ogrid[:height, :width]
    radius = ((x - (width - 1) / 2) / (width / 2)) ** 2 + ((y - (height - 1) / 2) / (height / 2)) ** 2
    center = radius <= .64**2
    ring = (radius >= .77**2) & (radius <= .96**2)
    bright = center & (gray >= 230)
    count, _, components, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=8)
    q10, q50, q90 = np.percentile(gray[center], [10, 50, 90])
    quadrants = [center & sy & sx for sy in (y < height / 2, y >= height / 2)
                 for sx in (x < width / 2, x >= width / 2)]
    outline, overlay, _ = measure_outline(gray, width, height)
    stable = outline["status"] == "STABLE_PROXY"
    results = {
        "crop_width": width, "crop_height": height,
        "center_mean": cv2.mean(gray, mask=center.astype(np.uint8))[0],
        "ring_mean": cv2.mean(gray, mask=ring.astype(np.uint8))[0],
        "center_ge230": np.mean(gray[center] >= 230),
        "center_ge250": np.mean(gray[center] >= 250),
        "center_le50": np.mean(gray[center] <= 50),
        "center_p10": q10, "center_p50": q50, "center_p90": q90,
        "center_p90_p10": q90 - q10,
        "bright_components": count - 1,
        "bright_largest_fraction": max(components[1:, cv2.CC_STAT_AREA], default=0) / center.sum(),
        "bright_occupied_quadrants": sum(int(np.mean(bright[q]) >= .05) for q in quadrants),
        "outline_status": outline["status"], "outline_warnings": outline["warnings"],
        "outline_edge_support": outline["edge_support_fraction"],
        "outline_fit_residual_px": outline["edge_fit_residual_px"],
        "outline_area_px": outline["footprint_area_px"] if stable else None,
        "outline_fraction": outline["footprint_fraction"] if stable else None,
        "outline_aspect": outline["aspect_ratio"] if stable else None,
        "pad_mask_status": "UNVERIFIED", "solder_mask_status": "UNVERIFIED",
        "solder_coverage_on_pad": None, "solder_pad_contrast": None,
    }
    results["center_minus_ring"] = results["center_mean"] - results["ring_mean"]
    return results, overlay


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def values(rows, field):
    return [row[field] for row in rows if row[field] is not None]


def grouped_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        pcb, roi, pad = row["pcb"], row["roi_id"], row["pad_size_group"]
        for scope, key in (("all", "*"), ("pcb", pcb), ("roi", roi),
                           ("pcb_roi", f"{pcb}/{roi}"), ("pad_size", pad),
                           ("pcb_pad_size", f"{pcb}/{pad}")):
            groups[scope, key, row["cohort"]].append(row)
    results = []
    for (scope, key, cohort), group in sorted(groups.items()):
        for feature in FEATURES:
            vals = values(group, feature)
            results.append({
                "scope": scope, "key": key, "cohort": cohort, "feature": feature,
                "n_total": len(group), "n_measured": len(vals),
                **{f"p{p}": float(np.percentile(vals, p)) if vals else None for p in (25, 50, 75)},
            })
    return results


def compare(negatives, positives):
    """Probability that a positive score exceeds a negative score, ties count half."""
    diffs = np.asarray(positives)[:, None] - np.asarray(negatives)[None, :]
    return float(np.mean((diffs > 0) + .5 * (diffs == 0)))


def comparisons(rows):
    by_roi = defaultdict(list)
    by_joint = defaultdict(list)
    for row in rows:
        by_roi[row["roi_id"]].append(row)
        by_joint[row["pcb"], row["roi_id"]].append(row)
    scores, matched = [], []
    for feature in FEATURES:
        for scope, group in [("all", rows), *[(pcb, [r for r in rows if r["pcb"] == pcb]) for pcb in "ABC"]]:
            for case, cohorts in (("DEFECT", ("TP", "FN")), ("FN", ("FN",)), ("TP", ("TP",))):
                neg = values([r for r in group if r["cohort"] == "OK"], feature)
                pos = values([r for r in group if r["cohort"] in cohorts], feature)
                scores.append(dict(scope=scope, case=case, feature=feature, n_ok=len(neg),
                                   n_case=len(pos), auc_high_is_case=compare(neg, pos) if neg and pos else None))
        for roi, group in sorted(by_roi.items()):
            for case, cohorts in (("DEFECT", ("TP", "FN")), ("FN", ("FN",)), ("TP", ("TP",))):
                ok, pos = [], []
                for pcb in "ABC":
                    for target, codes in ((ok, ("OK",)), (pos, cohorts)):
                        selected = values([r for r in group if r["pcb"] == pcb and r["cohort"] in codes], feature)
                        if selected:
                            target.append(float(np.median(selected)))
                if ok and pos:
                    matched.append(dict(roi_id=roi, feature=feature, case=case, n_ok_boards=len(ok),
                                        n_case_boards=len(pos), median_difference=np.median(pos)-np.median(ok),
                                        auc_high_is_case=compare(ok, pos)))
    within = []
    for (pcb, roi), group in sorted(by_joint.items()):
        for feature in FEATURES:
            fn = values([r for r in group if r["cohort"] == "FN"], feature)
            tp = values([r for r in group if r["cohort"] == "TP"], feature)
            if fn and tp:
                within.append(dict(pcb=pcb, roi_id=roi, feature=feature, n_fn=len(fn), n_tp=len(tp),
                                   median_fn=np.median(fn), median_tp=np.median(tp),
                                   difference_fn_minus_tp=np.median(fn)-np.median(tp)))
    return scores, matched, within


def plot_features(out, rows, matched):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, feature in zip(axes.flat, ("center_mean", "center_ge230", "center_le50",
                                       "center_minus_ring", "center_p90_p10", "outline_fraction")):
        for i, pcb in enumerate("ABC"):
            for j, (cohort, color) in enumerate(zip(GROUPS, ("#287ca5", "#38804e", "#bf5549"))):
                vals = values([r for r in rows if r["pcb"] == pcb and r["cohort"] == cohort], feature)
                if vals:
                    position = i * 4 + j
                    ax.boxplot([vals], positions=[position], widths=.55, patch_artist=True,
                               boxprops={"facecolor": color, "alpha": .35}, showfliers=False)
                    ax.scatter(position + np.linspace(-.12, .12, len(vals)), vals, s=7, alpha=.45, color=color)
        ax.set_title(FEATURES[feature])
        ax.set_xticks(range(0, 12, 4), ["A\nOK TP FN", "B\nOK TP FN", "C\nOK TP FN"])
    fig.suptitle("Đặc trưng crop theo PCB và nhóm dự đoán")
    fig.tight_layout()
    fig.savefig(out / "features_by_pcb.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for ax, feature in zip(axes, ("center_mean", "center_ge230")):
        for case, color in (("DEFECT", "#287ca5"), ("FN", "#bf5549")):
            points = [r for r in matched if r["feature"] == feature and r["case"] == case]
            ax.scatter([int(r["roi_id"].split("_")[-1]) for r in points],
                       [r["median_difference"] for r in points], label=case, color=color)
        ax.axhline(0, color="black", lw=.7)
        ax.set_ylabel("Chênh lệch so với OK")
        ax.set_title(FEATURES[feature])
        ax.legend()
    axes[-1].set_xticks(range(1, 33))
    axes[-1].set_xlabel("ROI có cả hai nhóm so sánh")
    fig.tight_layout()
    fig.savefig(out / "matched_roi_brightness.png", dpi=150)
    plt.close(fig)


def plot_examples(out, rows, overlays):
    rois = ("ROI_029", "ROI_022", "ROI_017", "ROI_006")
    fig, axes = plt.subplots(len(rois), 3, figsize=(9, 11))
    for roi, line in zip(rois, axes):
        for cohort, ax in zip(GROUPS, line):
            ax.axis("off")
            group = [r for r in rows if r["roi_id"] == roi and r["cohort"] == cohort]
            if not group:
                ax.set_title(f"{roi} · {cohort} · Không có mẫu")
                continue
            center = np.median(values(group, "center_mean"))
            row = min(group, key=lambda r: abs(r["center_mean"] - center))
            ax.imshow(cv2.cvtColor(overlays[row["sample_id"]], cv2.COLOR_BGR2RGB))
            ax.set_title(f"{roi} · {cohort} · PCB {row['pcb']}\n{row['outline_status']}", fontsize=9)
    fig.suptitle("Ví dụ cùng ROI, chọn mẫu gần trung vị sáng của từng nhóm")
    fig.tight_layout()
    fig.savefig(out / "matched_roi_outline_examples.png", dpi=150)
    plt.close(fig)


def report(out, rows, scores, matched, within):
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    lines = [
        "# Phân tích ảnh mối hàn thiếu thiếc", "",
        "Phân tích 224 crop gốc từ 7 lần chụp và 3 PCB vật lý. Nhóm OK gồm 96 crop theo nhãn gốc, kể cả mẫu báo nhầm. "
        "TP gồm 76 crop thiếu thiếc dự đoán đúng. FN gồm 52 crop thiếu thiếc dự đoán OK, cả 52 đã được xác nhận thủ công.",
        "", "## Độ sáng và khả năng phân biệt", "",
        "Cường độ xám 8 bit được đo ở ellipse cố định quanh tâm crop. Vành so sánh nằm ở bán kính tương đối 0,77–0,96, "
        "vùng tâm nằm trong 0,64. Các ngưỡng 50, 230 và 250 mô tả phân bố sáng tối. "
        "Thành phần liên thông, diện tích sáng lớn nhất và số góc phần tư có vùng sáng mô tả vị trí phản sáng.",
        "", "| Chỉ số | Trung vị OK | Trung vị TP | Trung vị FN | AUC thiếu thiếc so với OK | AUC FN so với OK |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for feature, title in FEATURES.items():
        medians = [values([r for r in rows if r["cohort"] == g], feature) for g in GROUPS]
        aucs = [next(r["auc_high_is_case"] for r in scores if r["scope"] == "all" and r["case"] == c
                     and r["feature"] == feature) for c in ("DEFECT", "FN")]
        cells = [fmt(float(np.median(v)) if v else None) for v in medians] + [fmt(a) for a in aucs]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += [
        "", "AUC mô tả mức tách bằng một đặc trưng trên dữ liệu đã quan sát, đặt chiều tăng điểm là chiều thiếu thiếc. "
        "0,5 biểu thị mức xếp hạng ngang nhau. Các lượt chụp cùng PCB có liên hệ nên các giá trị gộp không phải ước lượng trên PCB mới.",
        "", "| PCB | OK / TP / FN | AUC sáng tâm cho thiếu thiếc / FN | AUC tỷ lệ sáng ≥230 cho thiếu thiếc / FN |",
        "|---|---:|---:|---:|",
    ]
    for pcb in "ABC":
        counts = Counter(r["cohort"] for r in rows if r["pcb"] == pcb)
        cells = [" / ".join(str(counts[g]) for g in GROUPS)]
        for f in ("center_mean", "center_ge230"):
            cells.append(" / ".join(fmt(next(r["auc_high_is_case"] for r in scores if r["scope"] == pcb
                                              and r["case"] == c and r["feature"] == f)) for c in ("DEFECT", "FN")))
        lines.append(f"| {pcb} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Đối chiếu cùng vị trí", "",
        "So sánh OK với thiếu thiếc tại cùng ROI giữa các PCB. Các lần chụp được gộp bằng trung vị trong mỗi PCB/ROI/nhóm. "
        "Trong cùng PCB và cùng ROI, dùng các vị trí có cả TP và FN để xem đặc trưng thay đổi giữa các lần chụp khi nhãn vật lý giữ nguyên.",
        "",
    ]
    for feature in ("center_mean", "center_ge230", "center_minus_ring"):
        cases = [r for r in matched if r["feature"] == feature and r["case"] == "FN"]
        positives = sum(r["median_difference"] > 0 for r in cases)
        shifts = [r["difference_fn_minus_tp"] for r in within if r["feature"] == feature]
        lines.append(f"- {FEATURES[feature]} cao hơn ở FN so với OK tại {positives}/{len(cases)} ROI so được. "
                     f"So cùng mối hàn có {len(shifts)} vị trí đổi dự đoán, trung vị chênh FN − TP là "
                     f"{fmt(float(np.median(shifts)) if shifts else None)}.")
    lines += [
        "", "## Hình dạng và độ phủ pad", "",
        "OpenCV thử tìm đường bao bằng biên hướng tâm và fit ellipse với ba cấu hình bỏ phiếu Hough. "
        "Chỉ xuất diện tích và tỷ số trục cho ellipse đạt điều kiện ổn định của công cụ đo trước đây. "
        "Độ ổn định hình học chưa xác nhận ellipse bao đúng vật liệu thiếc.",
        "",
    ]
    for cohort in GROUPS:
        group = [r for r in rows if r["cohort"] == cohort]
        counts = Counter(r["outline_status"] for r in group)
        lines.append(f"- {cohort}: {counts['STABLE_PROXY']}/{len(group)} ellipse ổn định, "
                     f"{counts['UNCERTAIN_PROXY']} chưa ổn định, {counts['UNMEASURABLE']} không tìm được.")
    lines += [
        "",
        "Dataset hiện chưa có mặt nạ pad và thiếc đã xác minh cho các crop này. **Độ phủ thiếc trên pad và tương phản thiếc–pad "
        "chưa đo được.** CSV để trống hai trường đó. Chênh sáng tâm–vành chỉ là đặc trưng vùng ảnh. "
        "Diện tích vùng sáng đo phản xạ trong ảnh, còn diện tích ellipse đo hình chiếu của một đường bao ứng viên.",
        "",
        "Số liệu độ sáng dùng để kiểm tra mức khác biệt trên bộ 3 PCB hiện có. Chọn ngưỡng dùng trên PCB khác "
        "cần dữ liệu xác minh riêng. Kiểm chứng độ phủ cần đường bao pad và vùng thiếc trên các cặp OK và thiếu thiếc cùng ROI.",
    ]
    (out / "BAO_CAO_DAC_TRUNG_ANH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cv2.setNumThreads(4)
    rows = list(input_rows())
    overlays = {}
    for row in rows:
        gray = cv2.imdecode(np.fromfile(row["crop_path"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Không đọc được crop: {row['crop_path']}")
        measured, overlays[row["sample_id"]] = features(gray)
        row.update(measured)
    scores, matched, within = comparisons(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = RESULTS / f"solder_image_features_{stamp}_{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_csv(out / "crop_features.csv", rows)
    write_csv(out / "feature_summary_by_pcb_roi.csv", grouped_summary(rows))
    write_csv(out / "feature_discrimination.csv", scores)
    write_csv(out / "same_roi_comparisons.csv", matched)
    write_csv(out / "same_joint_fn_vs_tp.csv", within)
    plot_features(out, rows, matched)
    plot_examples(out, rows, overlays)
    report(out, rows, scores, matched, within)
    print(out)


if __name__ == "__main__":
    main()
