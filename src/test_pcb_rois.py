"""Validate and export manually selected PCB ROIs; no solder classification.

Run from the project root:
    python -B src/test_pcb_rois.py --rois path/to/rois.json

Only the montage scales previews. Individual PNG crops retain source pixels.
Relative source_image paths, if supplied, are resolved beside the JSON file.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import read_image, write_image


ROOT = Path(__file__).resolve().parents[1]


def load_and_validate(json_path):
    """Validate the entire input before creating any output directory."""
    json_path = Path(json_path).resolve()
    document = json.loads(json_path.read_text(encoding='utf-8-sig'))
    if not isinstance(document, dict):
        raise ValueError('JSON must contain an object.')
    if type(document.get('schema_version')) is not int or document['schema_version'] != 1:
        raise ValueError('Unsupported or missing schema_version; expected 1.')
    for key, expected in (
        ('coordinate_space', 'full_resolution_aligned_image'),
        ('units', 'pixels'), ('origin', 'top_left'),
        ('x_axis', 'right'), ('y_axis', 'down'),
    ):
        if document.get(key) != expected:
            raise ValueError(f'{key} must be {expected!r}.')
    source = document.get('source_image')
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Missing or invalid source_image path.')
    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = json_path.parent / source_path
    source_path = source_path.resolve()
    image = read_image(source_path)
    height, width = image.shape[:2]
    for key, actual in (('image_width', width), ('image_height', height)):
        if type(document.get(key)) is not int or document[key] != actual:
            raise ValueError(f'{key}: JSON={document.get(key)!r}; actual image={actual}.')
    expected_hash = document.get('source_sha256')
    actual_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if not isinstance(expected_hash, str) or expected_hash.lower() != actual_hash:
        raise ValueError(f'source_sha256 mismatch or missing: image differs from saved ROI source: {source_path}')
    rois = document.get('rois')
    if not isinstance(rois, list) or not rois:
        raise ValueError('rois must be a nonempty list.')
    if type(document.get('roi_count')) is not int or document['roi_count'] != len(rois):
        raise ValueError(f'roi_count={document.get("roi_count")!r}; actual list length={len(rois)}.')
    seen_ids = set()
    for index, roi in enumerate(rois, 1):
        if not isinstance(roi, dict):
            raise ValueError(f'ROI at list position {index} must be an object.')
        roi_id = roi.get('id')
        if type(roi_id) is not int or roi_id <= 0 or roi_id in seen_ids:
            raise ValueError(f'ROI at list position {index}: id={roi_id!r} must be a unique positive integer.')
        seen_ids.add(roi_id)
        values = [roi.get(key) for key in ('x', 'y', 'width', 'height')]
        description = f'ROI #{roi_id}: x={values[0]!r}, y={values[1]!r}, width={values[2]!r}, height={values[3]!r}'
        if any(type(value) is not int for value in values):
            raise ValueError(f'{description}; coordinates and sizes must be integers.')
        x, y, rw, rh = values
        if x < 0 or y < 0 or rw <= 0 or rh <= 0:
            raise ValueError(f'{description}; require x,y >= 0 and width,height > 0.')
        if x+rw > width or y+rh > height:
            raise ValueError(f'{description}; outside image {width} x {height}: '
                             f'right={x+rw}, bottom={y+rh}. Coordinates were not adjusted.')
    return source_path, image, rois


def make_montage(crops, rois):
    """Number previews by the original JSON IDs and preserve aspect ratios."""
    cell_w, cell_h = 420, 300
    columns = min(3, len(crops))
    rows = (len(crops)+columns-1)//columns
    montage = np.full((rows*cell_h, columns*cell_w, 3), 30, np.uint8)
    for index, (crop, roi) in enumerate(zip(crops, rois)):
        left, top = (index % columns)*cell_w, (index//columns)*cell_h
        height, width = crop.shape[:2]
        scale = min(1., (cell_w-24)/width, (cell_h-80)/height)
        preview = cv2.resize(crop, (max(1, round(width*scale)), max(1, round(height*scale))),
                             interpolation=cv2.INTER_AREA)
        ph, pw = preview.shape[:2]
        x = left+(cell_w-pw)//2
        y = top+60+(cell_h-80-ph)//2
        montage[y:y+ph, x:x+pw] = preview
        for line, text in enumerate((f'ROI #{roi["id"]} | {width} x {height} px',
                                     f'x={roi["x"]} y={roi["y"]} | preview {scale:.2f}x')):
            cv2.putText(montage, text, (left+12, top+23+line*23),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(montage, (left, top), (left+cell_w-1, top+cell_h-1), (70, 70, 70), 1)
    return montage


def export_rois(json_path, output_root):
    source_path, image, rois = load_and_validate(json_path)
    crops = []
    for roi in rois:
        x, y, width, height = (roi[key] for key in ('x', 'y', 'width', 'height'))
        crop = image[y:y+height, x:x+width]
        if crop.shape[:2] != (height, width):
            raise ValueError(f'ROI #{roi["id"]}: unexpected crop size {crop.shape[:2]}.')
        crops.append(crop)
    montage = make_montage(crops, rois)
    board_name = (source_path.parent.parent.name if source_path.stem == '07_board_aligned'
                  else source_path.stem)
    stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    output = Path(output_root).resolve() / board_name / stamp
    output.mkdir(parents=True, exist_ok=False)
    print(f'ROI JSON: {Path(json_path).resolve()}')
    print(f'Source: {source_path}')
    print(f'Coordinate basis: {image.shape[1]} x {image.shape[0]} pixels; source SHA-256 matches.')
    print(f'Output: {output}')
    for crop, roi in zip(crops, rois):
        filename = f'roi_{roi["id"]:03d}.png'
        write_image(output / filename, crop)
        print(f'ROI #{roi["id"]}: x={roi["x"]}, y={roi["y"]}, '
              f'width={roi["width"]}, height={roi["height"]} -> {filename}')
    write_image(output / 'rois_montage.png', montage)
    print(f'Saved {len(crops)} ROI crops and rois_montage.png. No solder classification performed.')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rois', type=Path, required=True, help='Saved manual rois.json.')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results' / 'pcb_roi_tests',
                        help='Parent folder for a new timestamped result directory.')
    args = parser.parse_args()
    try:
        export_rois(args.rois, args.output_root)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
