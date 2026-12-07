"""Validate and crop the 34 manually selected individual solder ROIs.

Run from the project root:
    python -B src/inspect_individual_solder_rois.py --rois path/to/individual_rois.json

No segmentation, solder detection, or quality classification is performed.
Individual PNG crops retain the exact source pixels. Only montage previews
may be downscaled, preserving their aspect ratios.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import read_image, write_image
from test_pcb_rois import load_and_validate


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROI_COUNT = 34
EXPECTED_IMAGE_SIZE = (2258, 2258)  # width, height


def load_inputs(json_path):
    """Check every ROI before creating an output directory; do not clip boxes."""
    json_path = Path(json_path).resolve()
    document = json.loads(json_path.read_text(encoding='utf-8-sig'))
    if not isinstance(document, dict) or document.get('selection_target') != 'individual_solder':
        raise ValueError('Expected an individual-solder ROI JSON, not the discarded nine-ROI set.')
    source, image, rois = load_and_validate(json_path)
    if len(rois) != EXPECTED_ROI_COUNT:
        raise ValueError(f'Expected exactly {EXPECTED_ROI_COUNT} ROIs; found {len(rois)}.')
    rois = sorted(rois, key=lambda roi: roi['id'])
    if [roi['id'] for roi in rois] != list(range(1, EXPECTED_ROI_COUNT+1)):
        raise ValueError('ROI IDs must be unique and cover 1..34. No IDs were changed.')
    height, width = image.shape[:2]
    if (width, height) != EXPECTED_IMAGE_SIZE:
        raise ValueError(f'Expected image {EXPECTED_IMAGE_SIZE}; actual width,height={(width, height)}.')
    overlay_name = document.get('overlay_file')
    if not isinstance(overlay_name, str) or not overlay_name:
        raise ValueError('Missing or invalid overlay_file in ROI JSON.')
    overlay = Path(overlay_name)
    if not overlay.is_absolute():
        overlay = json_path.parent / overlay
    overlay = overlay.resolve()
    if not overlay.is_file():
        raise FileNotFoundError(f'Saved ROI overlay does not exist: {overlay}')
    return json_path, source, overlay, image, rois


def make_montage(crops, rois):
    columns, cell_w, cell_h = 6, 240, 220
    rows = (len(crops)+columns-1)//columns
    canvas = np.full((rows*cell_h, columns*cell_w, 3), 28, np.uint8)
    for index, (crop, roi) in enumerate(zip(crops, rois)):
        left, top = (index % columns)*cell_w, (index//columns)*cell_h
        height, width = crop.shape[:2]
        scale = min(1., (cell_w-20)/width, (cell_h-75)/height)
        preview = cv2.resize(crop, (max(1, round(width*scale)), max(1, round(height*scale))),
                             interpolation=cv2.INTER_AREA)
        ph, pw = preview.shape[:2]
        x, y = left+(cell_w-pw)//2, top+65+(cell_h-75-ph)//2
        canvas[y:y+ph, x:x+pw] = preview
        lines = [f'ROI {roi["id"]:02d} | {width} x {height} px',
                 f'x={roi["x"]} y={roi["y"]} | view {scale:.2f}x']
        for line_index, line in enumerate(lines):
            cv2.putText(canvas, line, (left+8, top+22+22*line_index),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, top), (left+cell_w-1, top+cell_h-1), (75, 75, 75), 1)
    return canvas


def export_crops(json_path, output_root):
    json_path, source, overlay, image, rois = load_inputs(json_path)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    json_hash = hashlib.sha256(json_path.read_bytes()).hexdigest()
    crops = []
    for roi in rois:
        x, y, width, height = (roi[key] for key in ('x', 'y', 'width', 'height'))
        crop = image[y:y+height, x:x+width].copy()
        if crop.shape[:2] != (height, width):
            raise ValueError(f'ROI #{roi["id"]}: crop dimensions differ from saved width/height.')
        crops.append(crop)
    montage = make_montage(crops, rois)
    board = source.parent.parent.name if source.stem == '07_board_aligned' else source.stem
    now = datetime.now().astimezone()
    output = Path(output_root).resolve() / board / now.strftime('%Y%m%d_%H%M%S_%f')
    # Exclusive directory creation prevents reuse/overwrite of any earlier run.
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for crop, roi in zip(crops, rois):
        path = output / f'ROI_{roi["id"]:02d}.png'
        write_image(path, crop)
        reloaded = read_image(path)
        if not np.array_equal(reloaded, crop):
            raise RuntimeError(f'ROI #{roi["id"]}: saved PNG pixels differ from the source crop: {path}')
        records.append(dict(id=roi['id'], x=roi['x'], y=roi['y'],
                            width=roi['width'], height=roi['height'],
                            crop_width=crop.shape[1], crop_height=crop.shape[0],
                            channels=crop.shape[2], coordinate_check='within_image_bounds',
                            crop_size_matches_roi=True, saved_pixels_match_source=True,
                            output_image=str(path)))
    montage_path = output / 'individual_rois_montage.png'
    write_image(montage_path, montage)
    report = dict(
        schema_version=1, operation='crop_individual_solder_rois', created_at=now.isoformat(),
        roi_json=str(json_path), roi_json_sha256=json_hash,
        source_image=str(source), source_sha256=source_hash, source_overlay=str(overlay),
        image_width=image.shape[1], image_height=image.shape[0],
        coordinate_space='full_resolution_aligned_image', units='pixels', origin='top_left',
        x_axis='right', y_axis='down',
        rectangle_convention='[x,x+width), [y,y+height); image[y:y+height, x:x+width]',
        expected_roi_count=EXPECTED_ROI_COUNT, roi_count=len(rois), saved_crop_count=len(records),
        validation=dict(source_sha256_matches_roi_json=True, source_dimensions_match_roi_json=True,
                        expected_image_size_matches=True, ids_unique_and_cover_1_to_34=True,
                        all_coordinates_valid=True, all_crop_sizes_match=True,
                        all_saved_pixels_match_source=True),
        montage_image=str(montage_path), montage_preview_policy='Aspect ratio preserved; no upscaling.',
        opencv_version=cv2.__version__, quality_classification_performed=False,
        rois=records,
    )
    # Report describes a completed export, including verified PNG round trips.
    report_path = output / 'crop_report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'ROI JSON: {json_path}\nSource: {source}\nImage: {image.shape[1]} x {image.shape[0]} pixels')
    print(f'Validated and saved all {len(records)} ROIs. No quality classification performed.')
    for record in records:
        print(f'{record["output_image"]} ({record["crop_width"]} x {record["crop_height"]})')
    print(f'Montage: {montage_path}\nReport: {report_path}')
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rois', type=Path, required=True, help='Existing individual_rois.json containing IDs 1..34.')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results' / 'individual_solder_crops')
    args = parser.parse_args()
    try:
        export_crops(args.rois, args.output_root)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
