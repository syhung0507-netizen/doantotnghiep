"""Run from VS Code terminal: python -B src/experiment_pcb_outline.py."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import detect_outline, read_image, write_image, verify_alignment


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "images" / "PCB_20261024_103537_447799.bmp"


def make_preview(images):
    names = [name for name in ("01_original", "04_edges", "05_outline", "07_board_aligned")
             if name in images]
    panels = []
    for name in names:
        image = images[name]
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        scale = min(600/image.shape[1], 400/image.shape[0])
        small = cv2.resize(image, (round(image.shape[1]*scale), round(image.shape[0]*scale)))
        panel = np.full((440, 620, 3), 35, np.uint8)
        h, w = small.shape[:2]
        panel[35:35+h, (620-w)//2:(620-w)//2+w] = small
        cv2.putText(panel, name, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
        panels.append(panel)
    while len(panels) < 4:
        panel = np.full((440, 620, 3), 35, np.uint8)
        cv2.putText(panel, "NO RELIABLE PCB CROP", (30, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 160, 255), 2)
        panels.append(panel)
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])])


def make_comparison(before, after):
    """Show the unrectified crop and normalized board, preserving display aspect ratios."""
    panels = []
    for label, image in (("BEFORE - original board crop", before),
                         ("AFTER - fixed reference size", after)):
        panel = np.full((680, 640, 3), 35, np.uint8)
        scale = min(620/image.shape[1], 620/image.shape[0])
        small = cv2.resize(image, (round(image.shape[1]*scale), round(image.shape[0]*scale)))
        h, w = small.shape[:2]
        panel[45:45+h, (640-w)//2:(640-w)//2+w] = small
        cv2.putText(panel, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
        panels.append(panel)
    return np.hstack(panels)


def main():
    parser = argparse.ArgumentParser(description="Offline PCB outline diagnostic (no camera access).")
    parser.add_argument("--image", type=Path, default=SAMPLE)
    parser.add_argument("--reference", type=Path, default=SAMPLE,
                        help="Approved board reference; defines output dimensions and physical orientation.")
    parser.add_argument("--no-show", action="store_true", help="Save results without opening a GUI window.")
    args = parser.parse_args()
    try:
        image = read_image(args.image)
        reference = image if args.reference.resolve() == args.image.resolve() else read_image(args.reference)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print(f"Image: {args.image.resolve()}")
    print(f"OpenCV read OK: {image.shape[1]} x {image.shape[0]}, {image.shape[2]} channels, {image.dtype}")
    reference_images, reference_report = detect_outline(reference)
    size = ((reference_report["aligned_width"], reference_report["aligned_height"])
            if reference_report["success"] else None)
    if args.reference.resolve() == args.image.resolve():
        images, report = reference_images.copy(), reference_report.copy()
    else:
        images, report = detect_outline(image, output_size=size)
    report["outline_and_geometry_passed"] = report["success"]
    report["alignment_success"] = False
    if not reference_report["success"]:
        report.update(success=False, reason="Reference outline/corner validation failed: " + reference_report["reason"])
    elif report["success"]:
        verification = verify_alignment(images["07_board_aligned"], reference_images["07_board_aligned"])
        report["reference_verification"] = verification
        report.update(success=verification["passed"], alignment_success=verification["passed"],
                      reason=verification["reason"])
    if not report["success"]:
        # Never publish a candidate warp as a confirmed alignment.
        images.pop("07_board_aligned", None)
        overlay = images["05_outline"].copy()
        scale = overlay.shape[1]/1200
        cv2.putText(overlay, "ALIGNMENT NOT CONFIRMED - see report.json", (20, int(40*scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7*scale, (0, 0, 255), max(1, round(2*scale)))
        images["05_outline"] = overlay
    # Separate run directories prevent stale successful crops appearing after a failed run.
    output = ROOT / "results" / "pcb_outline" / args.image.stem / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    for name, diagnostic in images.items():
        write_image(output / f"{name}.png", diagnostic)
    preview = make_preview(images)
    write_image(output / "08_overview.png", preview)
    comparison = None
    if report["alignment_success"]:
        comparison = make_comparison(images["06_board_crop"], images["07_board_aligned"])
        write_image(output / "09_before_after.png", comparison)
    report.update(input_image=str(args.image.resolve()), opencv_version=cv2.__version__,
                  reference_image=str(args.reference.resolve()),
                  reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  canonical_size=list(size) if size else None,
                  orientation_policy="Image-relative TL/TR/BR/BL for small rotations; physical orientation checked against reference content.",
                  status="ALIGNED_CHECKS_PASSED" if report["success"] else "ALIGNMENT_NOT_CONFIRMED",
                  visual_review_required=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["status"] + " (visual verification required)")
    print(report["reason"])
    if report["success"]:
        for i, point in enumerate(report["corners_original"], 1):
            print(f"Corner {i}: ({point[0]:.1f}, {point[1]:.1f})")
        print("Edge support:", report["metrics"]["edge_support"])
        print("Outside - inside contrast:", report["metrics"]["outside_minus_inside"])
        print(f"Fixed reference output: {report['aligned_width']} x {report['aligned_height']}")
        print("Reference verification:", report["reference_verification"])
    print(f"Results: {output}")
    if not args.no_show:
        try:
            cv2.namedWindow("PCB outline diagnostics - press any key to close", cv2.WINDOW_NORMAL)
            cv2.imshow("PCB outline diagnostics - press any key to close", preview)
            if comparison is not None:
                cv2.namedWindow("Before / after alignment", cv2.WINDOW_NORMAL)
                cv2.imshow("Before / after alignment", comparison)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error as exc:
            print(f"Preview window unavailable: {exc}\nOpen 08_overview.png in VS Code instead.")
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
