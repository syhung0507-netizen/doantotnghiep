"""Manual ROI selection on an existing aligned PCB image (no camera access).

Run with --image pointing to 07_board_aligned.png. Drag with the left mouse
button, Enter to confirm, C to cancel, U to undo, S to save, Esc to exit.
Wheel or +/- zooms; right-drag pans; F fits the complete board.
All saved coordinates refer to the full-resolution input, never the preview.
"""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pcb_outline import read_image, write_image


ROOT = Path(__file__).resolve().parents[1]
WINDOW = "Manual PCB ROIs"


def rectangle_from_points(start, end, width, height):
    """Pixel-edge rectangle; right/bottom are exclusive, as in NumPy slicing."""
    left, right = sorted((start[0], end[0]))
    top, bottom = sorted((start[1], end[1]))
    if right - left < 1e-6 or bottom - top < 1e-6:
        return None
    x = max(0, min(width, math.floor(left)))
    y = max(0, min(height, math.floor(top)))
    x2 = max(0, min(width, math.ceil(right)))
    y2 = max(0, min(height, math.ceil(bottom)))
    if x2 <= x or y2 <= y:
        return None
    return dict(x=x, y=y, width=x2-x, height=y2-y)


def roi_text(number, roi):
    return (f"#{number}: x={roi['x']} y={roi['y']} "
            f"w={roi['width']} h={roi['height']}")


def save_rois(image_path, image, rois, output_root):
    """Save only user-confirmed rectangles, without modifying the source image."""
    height, width = image.shape[:2]
    if not rois:
        raise ValueError("No confirmed ROIs. Select and confirm a region first.")
    for roi in rois:
        x, y, w, h = (roi[key] for key in ('x', 'y', 'width', 'height'))
        if (any(type(value) is not int for value in (x, y, w, h)) or
                x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > width or y+h > height):
            raise ValueError("ROI is outside the full-resolution image or invalid.")
    image_path = Path(image_path).resolve()
    name = (image_path.parent.parent.name if image_path.stem == '07_board_aligned'
            else image_path.stem)
    now = datetime.now().astimezone()
    output = Path(output_root).resolve() / name / now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    records = [dict(id=i, **roi) for i, roi in enumerate(rois, 1)]
    document = dict(
        schema_version=1, created_at=now.isoformat(), selection_method='manual',
        source_image=str(image_path),
        source_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        coordinate_space='full_resolution_aligned_image',
        image_width=width, image_height=height, units='pixels',
        origin='top_left', x_axis='right', y_axis='down',
        rectangle_convention='[x, x+width) and [y, y+height); image[y:y+height, x:x+width]',
        roi_count=len(records), rois=records,
    )
    overlay = image.copy()
    thickness = max(1, round(max(width, height)/1000))
    font_scale = max(.5, max(width, height)/2200)
    for record in records:
        x, y, w, h = (record[key] for key in ('x', 'y', 'width', 'height'))
        cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), (0, 255, 0), thickness)
        label = f"#{record['id']}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                            font_scale, thickness)
        tx = max(0, min(x, width-tw-1))
        ty = min(height-baseline-1, max(th+2, y-5))
        cv2.putText(overlay, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
        cv2.putText(overlay, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 255, 255), thickness, cv2.LINE_AA)
    write_image(output / 'rois_overlay.png', overlay)
    (output / 'rois.json').write_text(json.dumps(document, indent=2, ensure_ascii=False),
                                    encoding='utf-8')
    return output


class RoiSelector:
    VIEW_W, VIEW_H, PANEL_H = 1000, 600, 180

    def __init__(self, image_path, image, output_root):
        self.image_path = image_path
        self.image = image
        self.output_root = output_root
        self.height, self.width = image.shape[:2]
        self.rois = []
        self.pending = None
        self.drag_start = None
        self.pan_start = None
        self.dirty = True
        self.unsaved = False
        self.status = 'Drag left mouse to select a region.'
        self.fit()

    def fit(self):
        self.fit_scale = min(self.VIEW_W/self.width, self.VIEW_H/self.height)
        self.scale = self.fit_scale
        self.offset = np.array([(self.VIEW_W-self.width*self.scale)/2,
                                (self.VIEW_H-self.height*self.scale)/2], dtype=float)
        self.dirty = True

    def image_point(self, x, y, clamp=False):
        px, py = (np.array([x, y])-self.offset)/self.scale
        if clamp:
            return (float(np.clip(px, 0, self.width)),
                    float(np.clip(py, 0, self.height)))
        if 0 <= y < self.VIEW_H and 0 <= px < self.width and 0 <= py < self.height:
            return float(px), float(py)
        return None

    def zoom(self, factor, x, y):
        if self.drag_start is not None or self.pan_start is not None:
            return
        anchor = np.array([x, y], dtype=float)
        point = (anchor-self.offset)/self.scale
        self.scale = float(np.clip(self.scale*factor, self.fit_scale, max(8., self.fit_scale)))
        self.offset = anchor-point*self.scale
        self.dirty = True

    def mouse(self, event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.pending is not None:
                self.status = 'Enter confirms the pending ROI; C cancels it.'
            elif self.pan_start is None:
                self.drag_start = self.image_point(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag_start is not None:
                self.pending = rectangle_from_points(self.drag_start,
                                                     self.image_point(x, y, True),
                                                     self.width, self.height)
            elif self.pan_start is not None:
                previous, offset = self.pan_start
                self.offset = offset + np.array([x, y])-previous
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.pending = rectangle_from_points(self.drag_start,
                                                 self.image_point(x, y, True),
                                                 self.width, self.height)
            self.drag_start = None
            self.status = ('Enter: confirm ROI. C: cancel ROI.' if self.pending
                           else 'Empty selection ignored. Drag to select again.')
        elif event == cv2.EVENT_RBUTTONDOWN and y < self.VIEW_H and self.drag_start is None:
            self.pan_start = (np.array([x, y]), self.offset.copy())
        elif event == cv2.EVENT_RBUTTONUP:
            self.pan_start = None
        elif event == cv2.EVENT_MOUSEWHEEL and y < self.VIEW_H:
            delta = (flags >> 16) & 0xffff
            if delta >= 0x8000:
                delta -= 0x10000
            if delta:
                self.zoom(1.25 if delta > 0 else .8, x, y)
        self.dirty = True

    def render(self):
        matrix = np.array([[self.scale, 0, self.offset[0]],
                           [0, self.scale, self.offset[1]]], dtype=np.float64)
        view = cv2.warpAffine(self.image, matrix, (self.VIEW_W, self.VIEW_H),
                              flags=cv2.INTER_LINEAR, borderValue=(35, 35, 35))
        entries = [(i, roi, (0, 255, 0)) for i, roi in enumerate(self.rois, 1)]
        if self.pending:
            entries.append((len(self.rois)+1, self.pending, (0, 200, 255)))
        for number, roi, color in entries:
            p1 = np.rint(np.array([roi['x'], roi['y']])*self.scale+self.offset).astype(int)
            p2 = np.rint(np.array([roi['x']+roi['width'], roi['y']+roi['height']])
                          *self.scale+self.offset).astype(int)
            cv2.rectangle(view, tuple(p1), tuple(p2), color, 2)
            if p2[0] >= 0 and p2[1] >= 0 and p1[0] < self.VIEW_W and p1[1] < self.VIEW_H:
                pos = (int(np.clip(p1[0], 2, self.VIEW_W-65)),
                       int(np.clip(p1[1]-5, 20, self.VIEW_H-5)))
                cv2.putText(view, f'#{number}', pos, cv2.FONT_HERSHEY_SIMPLEX,
                            .6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, f'#{number}', pos, cv2.FONT_HERSHEY_SIMPLEX,
                            .6, color, 1, cv2.LINE_AA)
        panel = np.full((self.PANEL_H, self.VIEW_W, 3), 25, np.uint8)
        details = (roi_text(len(self.rois)+1, self.pending) + ' [PENDING]' if self.pending
                   else roi_text(len(self.rois), self.rois[-1]) if self.rois
                   else 'No ROIs confirmed.')
        lines = [f'FULL IMAGE: {self.width} x {self.height} px | origin: top-left | '
                 f'view: {self.scale:.2f}x | confirmed: {len(self.rois)}',
                 'Left drag: select | Enter: confirm | C: cancel | U: undo | S: save | Esc: exit',
                 'Wheel / +/-: zoom | Right drag: pan | F: fit full board',
                 details, self.status,
                 'UNSAVED confirmed changes' if self.unsaved else 'Coordinates always use full-resolution image pixels.']
        for index, line in enumerate(lines):
            cv2.putText(panel, line, (10, 24+index*28), cv2.FONT_HERSHEY_SIMPLEX,
                        .51, (230, 230, 230), 1, cv2.LINE_AA)
        return np.vstack((view, panel))

    def run(self):
        print(f'Image: {self.image_path}\nCoordinate basis: {self.width} x {self.height} pixels')
        print(__doc__)
        # Fixed window size keeps callback coordinates identical to preview pixels.
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.mouse)
        try:
            while True:
                if self.dirty:
                    cv2.imshow(WINDOW, self.render())
                    self.dirty = False
                key = cv2.waitKeyEx(20)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key < 0:
                    continue
                if key == 27:
                    break
                if key in (10, 13) and self.pending and self.drag_start is None:
                    self.rois.append(self.pending.copy())
                    print('Confirmed ' + roi_text(len(self.rois), self.pending))
                    self.pending = None
                    self.unsaved = True
                    self.status = 'ROI confirmed. Drag to select the next region.'
                elif key in (ord('c'), ord('C')):
                    self.pending = None
                    self.drag_start = None
                    self.status = 'Pending selection cancelled.'
                elif key in (ord('u'), ord('U')):
                    if self.pending is not None or self.drag_start is not None:
                        self.status = 'Confirm or cancel the pending selection before undo.'
                    elif self.rois:
                        removed = self.rois.pop()
                        print('Removed ' + roi_text(len(self.rois)+1, removed))
                        self.unsaved = True
                        self.status = 'Last confirmed ROI removed.'
                elif key in (ord('s'), ord('S')):
                    if self.pending is not None or self.drag_start is not None:
                        self.status = 'Confirm (Enter) or cancel (C) the pending selection before saving.'
                    else:
                        try:
                            output = save_rois(self.image_path, self.image, self.rois, self.output_root)
                        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                            self.status = 'Save failed; see terminal.'
                            print(f'ERROR: {exc}')
                        else:
                            self.unsaved = False
                            self.status = f'Saved {len(self.rois)} ROIs. See terminal for output path.'
                            print(f'Saved: {output}\n  rois.json\n  rois_overlay.png')
                elif key in (ord('+'), ord('='), ord('-'), ord('_')):
                    self.zoom(.8 if key in (ord('-'), ord('_')) else 1.25,
                              self.VIEW_W/2, self.VIEW_H/2)
                elif key in (ord('f'), ord('F')) and self.drag_start is None and self.pan_start is None:
                    self.fit()
                self.dirty = True
        finally:
            cv2.destroyAllWindows()
        if self.unsaved or self.pending is not None:
            print('Exited with unsaved changes. Previously saved files are retained.')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', type=Path, required=True,
                        help='Existing full-resolution aligned PCB image (07_board_aligned.png).')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results' / 'pcb_rois')
    args = parser.parse_args()
    try:
        image_path = args.image.resolve()
        image = read_image(image_path)
        RoiSelector(image_path, image, args.output_root).run()
    except (OSError, ValueError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
