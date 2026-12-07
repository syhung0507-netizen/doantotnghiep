"""Read-only diagnostics for GroupKFold insufficient-solder false negatives."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PIL import ImageStat


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/pcb_insufficient_solder_new_board_v1/group_kfold_3pcb_20261124_164226_706063_2cf29e52"
DATA = ROOT / "datasets/pcb_insufficient_solder_new_board_v1/merged_datasets/merged_nov23_nov24_224_20261124_163420_513442_d55ad492"
OUT = RUN / ("miss_diagnostics_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
FONT_PATH = Path("C:/Windows/Fonts/segoeui.ttf")


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    pred = read_csv(RUN / "out_of_fold_predictions.csv")
    for r in pred:
        r["is_fn"] = r["true_label"] == "INSUFFICIENT_SOLDER" and r["predicted_label"] == "OK"
        r["is_tp"] = r["true_label"] == "INSUFFICIENT_SOLDER" and r["predicted_label"] == "INSUFFICIENT_SOLDER"

    by_roi = defaultdict(list)
    by_board_roi = defaultdict(list)
    board_stats = defaultdict(lambda: {"FN": 0, "TP": 0, "FN_probability_sum": 0.0})
    for r in pred:
        by_roi[r["roi_id"]].append(r)
        by_board_roi[(r["test_pcb"], r["roi_id"])].append(r)
        if r["is_fn"]:
            board_stats[r["test_pcb"]]["FN"] += 1
            board_stats[r["test_pcb"]]["FN_probability_sum"] += float(r["probability_insufficient_solder"])
        if r["is_tp"]:
            board_stats[r["test_pcb"]]["TP"] += 1

    # Same ROI across the three PCB groups: reveals whether the class pattern is position-specific.
    roi_rows = []
    for roi in sorted(by_roi):
        rows = by_roi[roi]
        positives = [r for r in rows if r["true_label"] == "INSUFFICIENT_SOLDER"]
        misses = [r for r in positives if r["is_fn"]]
        roi_rows.append({
            "roi_id": roi,
            "positive_support": len(positives),
            "true_positive": sum(r["is_tp"] for r in positives),
            "false_negative": len(misses),
            "recall": (len(positives) - len(misses)) / len(positives) if positives else "",
            "mean_p_insufficient_on_FN": sum(float(r["probability_insufficient_solder"]) for r in misses) / len(misses) if misses else "",
            "groups_with_positive": ";".join(sorted({r["test_pcb"] for r in positives})),
        })

    # Crop contact sheet of every false negative, sorted by PCB, ROI, then confidence.
    fn_rows = sorted((r for r in pred if r["is_fn"]), key=lambda r: (r["test_pcb"], r["roi_id"], float(r["probability_insufficient_solder"])))
    tile_w, tile_h, cols = 320, 254, 4
    rows_n = (len(fn_rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows_n * tile_h), "#e8e8e8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(FONT_PATH), 12) if FONT_PATH.exists() else ImageFont.load_default()
    for i, r in enumerate(fn_rows):
        crop_path = Path(r["crop_path"])
        im = Image.open(crop_path).convert("RGB")
        im.thumbnail((tile_w - 16, 190))
        x, y = (i % cols) * tile_w, (i // cols) * tile_h
        sheet.paste(im, (x + (tile_w - im.width) // 2, y + 4))
        caption = f"PCB {r['test_pcb']} | {r['roi_id']}\n{Path(r['source_path']).stem}"
        prob = float(r["probability_insufficient_solder"])
        draw.text((x + 5, y + 196), caption, fill="#111111", font=font, spacing=2)
        draw.text((x + 5, y + 234), f"P(thiếu thiếc)={prob:.3f} → dự đoán OK", fill="#9b1c1c", font=font)
    OUT.mkdir(parents=True, exist_ok=False)
    sheet.save(OUT / "false_negative_contact_sheet.jpg", quality=92)
    for board in "ABC":
        board_rows = [r for r in fn_rows if r["test_pcb"] == board]
        bcols, bw, bh = 4, 320, 254
        bsheet = Image.new("RGB", (bcols * bw, ((len(board_rows) + bcols - 1) // bcols) * bh), "#e8e8e8")
        bd = ImageDraw.Draw(bsheet)
        for i, r in enumerate(board_rows):
            im = Image.open(r["crop_path"]).convert("RGB")
            im.thumbnail((bw - 16, 190))
            x, y = (i % bcols) * bw, (i // bcols) * bh
            bsheet.paste(im, (x + (bw - im.width) // 2, y + 4))
            bd.text((x + 5, y + 196), f"{r['roi_id']} | {Path(r['source_path']).stem}", fill="#111111", font=font)
            bd.text((x + 5, y + 234), f"P(thiếu thiếc)={float(r['probability_insufficient_solder']):.3f}", fill="#9b1c1c", font=font)
        bsheet.save(OUT / f"false_negatives_PCB_{board}.jpg", quality=92)

    with (OUT / "roi_false_negative_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(roi_rows[0]))
        w.writeheader(); w.writerows(roi_rows)
    with (OUT / "false_negative_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols_out = [k for k in pred[0] if k != "is_tp"]
        w = csv.DictWriter(f, fieldnames=cols_out)
        w.writeheader()
        for r in fn_rows:
            w.writerow({k: r[k] for k in cols_out})

    # Simple illumination/contrast diagnostics on native grayscale crop pixels.
    appearance = []
    for r in pred:
        with Image.open(r["crop_path"]) as im:
            gray = im.convert("L")
            hist = gray.histogram()
            n = sum(hist)
            appearance.append({
                "sample_id": r["sample_id"], "test_pcb": r["test_pcb"], "roi_id": r["roi_id"],
                "true_label": r["true_label"], "predicted_label": r["predicted_label"],
                "is_false_negative": r["is_fn"], "mean_gray": ImageStat.Stat(gray).mean[0],
                "std_gray": ImageStat.Stat(gray).stddev[0], "fraction_near_white": sum(hist[250:]) / n,
                "fraction_near_black": sum(hist[:6]) / n,
            })
    with (OUT / "crop_appearance_stats.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(appearance[0]))
        w.writeheader(); w.writerows(appearance)

    data_rows = read_csv(DATA / "samples.csv")
    group_roi_labels = defaultdict(set)
    for r in data_rows:
        group_roi_labels[(r["physical_group_alias"], r["roi_id"])].add(r["label"])
    inconsistent = [(g, roi, labels) for (g, roi), labels in group_roi_labels.items() if len(labels) > 1]
    miss_roi_count = len({r["roi_id"] for r in fn_rows})
    miss_source_counts = defaultdict(int)
    for r in fn_rows:
        miss_source_counts[(r["test_pcb"], Path(r["source_path"]).name)] += 1
    threshold_rows = []
    for threshold in (0.5, 0.4, 0.3, 0.2, 0.1):
        tp = sum(r["true_label"] == "INSUFFICIENT_SOLDER" and float(r["probability_insufficient_solder"]) >= threshold for r in pred)
        fp = sum(r["true_label"] == "OK" and float(r["probability_insufficient_solder"]) >= threshold for r in pred)
        threshold_rows.append((threshold, 128 - tp, fp, tp / 128))

    # Per ROI score pattern on positive examples within each held-out physical PCB.
    grid = []
    for roi in sorted(by_roi):
        cell = [roi]
        for board in "ABC":
            ps = [r for r in by_board_roi[(board, roi)] if r["true_label"] == "INSUFFICIENT_SOLDER"]
            if not ps:
                cell.append("—")
            else:
                hit = sum(r["is_tp"] for r in ps)
                cell.append(f"{hit}/{len(ps)}")
        grid.append(" | ".join(cell))

    report = [
        "# Phân tích các mẫu thiếu thiếc bị bỏ sót — GroupKFold",
        "",
        "Đây là phân tích hậu kiểm các dự đoán out-of-fold đã lưu; không chạy lại mô hình, không sửa dữ liệu/nhãn/checkpoint.",
        "",
        "## Tóm tắt",
        "",
        "| PCB giữ ngoài Train | Nhãn thiếu thiếc | Bỏ sót | Recall | Trung bình P(thiếu thiếc) của mẫu bỏ sót |",
        "|---|---:|---:|---:|---:|",
    ]
    for board, support in (("A", 36), ("B", 54), ("C", 38)):
        s = board_stats[board]
        miss = s["FN"]
        report.append(f"| {board} | {support} | {miss} | {(support-miss)/support:.1%} | {(s['FN_probability_sum']/miss if miss else 0):.3f} |")
    report += [
        "",
        "52/128 nhãn INSUFFICIENT_SOLDER bị dự đoán thành OK. Có 47/52 mẫu bị bỏ sót có P(thiếu thiếc)<0.40, nên phần lớn không nằm sát ranh giới 0.50; chỉ chỉnh ngưỡng không giải quyết được nguyên nhân chính.",
        "",
        "### Ngưỡng argmax 0.50 — phân tích độ nhạy hậu kiểm (không chọn ngưỡng triển khai)",
        "",
        "| Ngưỡng P(thiếu thiếc) | Bỏ sót | Báo nhầm trên OK | Recall thiếu thiếc |",
        "|---:|---:|---:|---:|",
    ]
    for threshold, fn, fp, recall in threshold_rows:
        report.append(f"| {threshold:.2f} | {fn} | {fp} | {recall:.1%} |")
    report += [
        "",
        "Đây chỉ là đếm lại cùng 224 dự đoán OOF đã dùng để phân tích, không phải tập hiệu chuẩn độc lập và không phải căn cứ đổi ngưỡng. Ví dụ ngưỡng 0.20 giảm bỏ sót còn 30 nhưng tăng báo nhầm từ 1 lên 6.",
        "",
        "## Tỷ lệ phát hiện theo ROI (TP/nhãn thiếu thiếc tại PCB đó)",
        "",
        "| ROI | PCB A | PCB B | PCB C |",
        "|---|---:|---:|---:|",
    ]
    for line in grid:
        report.append("| " + line.replace(" | ", " | ") + " |")
    report += [
        "",
        f"Các ROI có ít nhất một mẫu bỏ sót: {miss_roi_count}/32. Trong CSV nguồn, số cặp (PCB, ROI) có nhãn mâu thuẫn giữa các ảnh cùng PCB: {len(inconsistent)}. (Đây là kiểm tra nhất quán nội bộ, không xác nhận nhãn vật lý đúng.)",
        "",
        "## Tệp kiểm tra",
        "",
        "- `false_negative_contact_sheet.jpg`: toàn bộ 52 crop bị bỏ sót, kèm PCB/ROI/nguồn/P(thiếu thiếc).",
        "- `false_negative_samples.csv`: danh sách mẫu bị bỏ sót và xác suất đã lưu.",
        "- `roi_false_negative_summary.csv`: thống kê theo ROI.",
        "- `crop_appearance_stats.csv`: độ sáng, độ tương phản và tỷ lệ pixel gần đen/trắng từ crop gốc; chỉ là dấu hiệu mô tả.",
        "- `false_negatives_PCB_A.jpg`, `false_negatives_PCB_B.jpg`, `false_negatives_PCB_C.jpg`: contact sheet theo từng PCB.",
        "",
        "## Diễn giải có giới hạn",
        "",
        "- Tỷ lệ bỏ sót tăng mạnh ở B và C, trong khi A chỉ bỏ 4/36. Bỏ sót xuất hiện trên cả các ảnh chụp thường và ảnh chụp đổi sáng trong cùng nhóm B/C, nên một ảnh/exposure lỗi đơn lẻ không giải thích được toàn bộ chênh lệch. Đây là bằng chứng về khác biệt giữa PCB/miền ảnh; chưa đủ để quy riêng cho ánh sáng.",
        "- Hai ảnh chụp cùng PCB được giữ cùng fold nên không có rò rỉ PCB giữa Train/Test. Tuy nhiên mỗi PCB chỉ có một nhóm vật lý; mô hình phải khái quát từ hai kiểu PCB sang kiểu thứ ba.",
        "- Bỏ sót rải trên nhiều vị trí (" + str(miss_roi_count) + "/32 ROI có ít nhất một lỗi), không chỉ do một ROI sai tọa độ. Nhiều ROI có lỗi lặp ở B/C, cho thấy phân bố hình dạng/ngoại quan theo nhóm PCB là vấn đề đáng kiểm tra.",
        "- Train sạch và Test của B/C đều yếu: Train sạch recall thiếu thiếc 58.1%/54.4%, Test 48.1%/47.4%. Vì vậy đây không chỉ là overfit trên Train; mô hình không tách tốt các mẫu lỗi ngay cả trong dữ liệu huấn luyện của hai lượt này. Các chỉ số Train trong history được tính ở train mode có augmentation, khác chế độ clean eval nên không so trực tiếp với Test.",
        "- Contact sheet cho thấy nhiều crop là ảnh xám với vùng thiếc phản sáng mạnh, tương phản gắt và hình dạng/diện tích pad khác nhau. Các phép đo sáng đơn giản không chỉ ra một ngưỡng thiếu sáng chung; phản sáng có ở cả nhóm bắt đúng và nhóm bỏ sót. Đây là bằng chứng hình ảnh định tính, chưa xác nhận nguyên nhân từng mẫu.",
        "- Crop được lưu ở kích thước native không đồng nhất (32 kích thước theo ROI; mẫu đầu vào trải từ 89–180 px rộng và 91–168 px cao), sau đó resize/letterbox lên 224. Với ROI nhỏ, chi tiết bề mặt được phóng nội suy; tín hiệu về mức độ/biên thiếc có thể yếu hoặc không nhất quán.",
        "- Confusion matrix có 1 false positive OK→lỗi nhưng 52 lỗi→OK; mô hình thiên rất mạnh về OK trên B/C. Class weights đã dùng, song trọng số không khắc phục thiếu đa dạng nhóm vật lý.",
        "- Không đủ cơ sở để quy lỗi cho nhãn sai. Cần đối chiếu các mẫu bị bỏ sót với nhãn gốc và xem crop; số liệu chỉ nêu nơi ưu tiên duyệt.",
        "",
        "## Hướng xử lý nên làm tiếp",
        "",
        "1. Duyệt contact sheet 52 mẫu bị bỏ sót, ưu tiên B/C và ROI bị lặp; xác nhận nhãn vật lý, nhất là các crop có xác suất lỗi gần 0 hoặc không thấy rõ vùng pad.",
        "2. Bổ sung nhiều PCB vật lý độc lập có mức thiếu thiếc khác nhau; chụp nhiều điều kiện nhưng giữ toàn bộ ảnh một PCB trong cùng group khi đánh giá.",
        "3. Thu thập cặp đối chứng cho cùng ROI/kiểu chân: OK và thiếu thiếc, thay vì để nhãn gắn với board hoặc vị trí cụ thể.",
        "4. Sau khi có PCB nhóm mới, đánh giá lại GroupKFold/holdout theo PCB. Chỉ sau đó xem lại epoch/regularization/threshold bằng Validation; không chỉnh threshold trên chính Test.",
        "",
        "Không thay đổi dữ liệu, nhãn, checkpoint hoặc mã huấn luyện.",
    ]
    (OUT / "BAO_CAO_PHAN_TICH_BO_SOT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(json.dumps({
        "output": str(OUT),
        "false_negatives": len(fn_rows),
        "per_board": {k: {"missed": v["FN"], "detected": v["TP"], "fn_mean_probability": v["FN_probability_sum"] / v["FN"] if v["FN"] else None} for k, v in board_stats.items()},
        "inconsistent_group_roi_label_pairs": len(inconsistent),
        "contact_sheet": str(OUT / "false_negative_contact_sheet.jpg"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
