"""Manually draw one ROI per solder joint on the complete aligned PCB.

python -B src/select_individual_solder_rois.py --image path/to/07_board_aligned.png
python -B src/select_individual_solder_rois.py --resume path/to/individual_rois.json

Left drag: select | Enter: confirm | C: cancel | U: undo | S: save | Esc: request exit
Wheel or +/-: zoom | Right drag: pan | F: fit the whole board

There is no fixed ROI count and no automatic solder detection. Every rectangle
comes from the user's mouse selection. Coordinates use full-resolution pixels.
Include the entire solder joint and a small background margin in each ROI.
Every save creates a new snapshot containing all confirmed ROIs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from pcb_outline import read_image
from select_pcb_rois import RoiSelector, roi_text, save_rois
from test_pcb_rois import load_and_validate


ROOT = Path(__file__).resolve().parents[1]
WINDOW = 'Individual solder ROIs - one joint per rectangle'


class IndividualSolderSelector(RoiSelector):
    """Reuse the existing coordinate mapping without changing the old tool."""

    def __init__(self, image_path, image, output_root):
        super().__init__(image_path, image, output_root)
        self.source_hash = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
        self.resumed_from = None
        self.exit_confirmation = False
        self.status = 'Select ONE complete joint plus a small background margin.'

    def save(self):
        if self.pending is not None or self.drag_start is not None:
            raise ValueError('Confirm (Enter) or cancel (C) the pending ROI before saving.')
        if hashlib.sha256(Path(self.image_path).read_bytes()).hexdigest() != self.source_hash:
            raise ValueError('Source image changed since opening. Reopen the unchanged aligned image.')
        output = save_rois(self.image_path, self.image, self.rois, self.output_root)
        json_path = output / 'rois.json'
        document = json.loads(json_path.read_text(encoding='utf-8'))
        document.update(
            selection_target='individual_solder',
            selection_instruction='One manually selected solder joint per ROI; content not automatically verified.',
            tool='select_individual_solder_rois.py',
            resumed_from=str(self.resumed_from) if self.resumed_from else None,
            overlay_file='individual_rois_overlay.png',
        )
        # Both paths belong to the new snapshot, never an existing saved set.
        individual_json = output / 'individual_rois.json'
        individual_json.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding='utf-8')
        (output / 'rois_overlay.png').rename(output / 'individual_rois_overlay.png')
        json_path.unlink()
        self.unsaved = False
        self.status = f'Saved {len(self.rois)} individual ROIs. Output path in terminal.'
        print(f'Saved: {output}\n  individual_rois.json\n  individual_rois_overlay.png')
        return output

    def request_exit(self):
        if not (self.unsaved or self.pending is not None or self.drag_start is not None):
            return True
        self.exit_confirmation = True
        self.pan_start = None
        self.dirty = True
        print('Unsaved selection: Y = discard and exit; N/Esc = return; S = save and exit.')
        return False

    def mouse(self, event, x, y, flags, param):
        if not self.exit_confirmation:
            super().mouse(event, x, y, flags, param)

    def render(self):
        frame = super().render()
        if self.exit_confirmation:
            y = self.VIEW_H + self.PANEL_H - 28
            cv2.rectangle(frame, (0, y), (self.VIEW_W-1, frame.shape[0]-1), (35, 35, 90), -1)
            cv2.putText(frame, 'UNSAVED: Y = discard & exit | N/Esc = return | S = save & exit',
                        (10, y+19), cv2.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def handle_key(self, key):
        """Keep the key actions separate so saving can be checked without a GUI."""
        if self.exit_confirmation:
            if key in (ord('y'), ord('Y')):
                return True
            if key in (27, ord('n'), ord('N')):
                self.exit_confirmation = False
                # A button release may have happened while confirmation was open.
                self.drag_start = None
                self.status = 'Returned to selection. Confirm or cancel any pending ROI.'
            elif key in (ord('s'), ord('S')):
                try:
                    self.save()
                except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                    self.status = 'Not saved. N to return, then confirm/cancel pending ROI; see terminal.'
                    print(f'ERROR: {exc}')
                else:
                    return True
            self.dirty = True
            return False
        if key == 27:
            return self.request_exit()
        if key in (10, 13):
            if self.pending is not None and self.drag_start is None:
                self.rois.append(self.pending.copy())
                print('Confirmed ' + roi_text(len(self.rois), self.pending))
                self.pending = None
                self.unsaved = True
                self.status = 'Confirmed. Select the next individual solder joint.'
        elif key in (ord('c'), ord('C')):
            self.pending = None
            self.drag_start = None
            self.status = 'Pending selection cancelled.'
        elif key in (ord('u'), ord('U')):
            if self.pending is not None or self.drag_start is not None:
                self.status = 'Confirm or cancel the pending ROI before undo.'
            elif self.rois:
                removed = self.rois.pop()
                print('Removed ' + roi_text(len(self.rois)+1, removed))
                self.unsaved = True
                self.status = 'Last confirmed ROI removed.'
        elif key in (ord('s'), ord('S')):
            try:
                self.save()
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                self.status = 'Not saved; see terminal for the reason.'
                print(f'ERROR: {exc}')
        elif key in (ord('+'), ord('='), ord('-'), ord('_')):
            self.zoom(.8 if key in (ord('-'), ord('_')) else 1.25,
                      self.VIEW_W/2, self.VIEW_H/2)
        elif key in (ord('f'), ord('F')) and self.drag_start is None and self.pan_start is None:
            self.fit()
        self.dirty = True
        return False

    def run(self):
        print(__doc__)
        print(f'Image: {self.image_path}')
        print(f'Coordinate basis: {self.width} x {self.height} pixels; origin: top-left.')
        print('Use the separate window titled: ' + WINDOW)
        print(f'Loaded ROIs: {len(self.rois)}. Each save retains all confirmed ROIs in a new snapshot.')
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.mouse)
        try:
            while True:
                if self.dirty:
                    cv2.imshow(WINDOW, self.render())
                    self.dirty = False
                key = cv2.waitKeyEx(20)
                try:
                    visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    visible = False
                if not visible:
                    if self.request_exit():
                        break
                    # Reopen for confirmation if the user closed the native window.
                    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                    cv2.setMouseCallback(WINDOW, self.mouse)
                    self.dirty = True
                    continue
                if key >= 0 and self.handle_key(key):
                    break
        finally:
            cv2.destroyAllWindows()
        if self.unsaved or self.pending is not None:
            print('Exited with unsaved changes. Previously saved snapshots are retained.')


def create_selector(image_path, resume_path, output_root):
    if resume_path is not None:
        resume_path = Path(resume_path).resolve()
        document = json.loads(resume_path.read_text(encoding='utf-8-sig'))
        if not isinstance(document, dict) or document.get('selection_target') != 'individual_solder':
            raise ValueError('Resume requires an individual-solder ROI set, not the discarded nine-ROI set.')
        source, image, rois = load_and_validate(resume_path)
        if image_path is not None and Path(image_path).resolve() != source:
            raise ValueError('--image differs from source_image in the resumed JSON. No image was substituted.')
        if [roi['id'] for roi in rois] != list(range(1, len(rois)+1)):
            raise ValueError('Resume requires consecutive ROI IDs 1..N in saved order; IDs were not changed.')
        selector = IndividualSolderSelector(source, image, output_root)
        selector.rois = [{key: roi[key] for key in ('x', 'y', 'width', 'height')} for roi in rois]
        selector.resumed_from = resume_path
        selector.status = f'Resumed {len(rois)} ROIs. Add one complete joint per new rectangle.'
        return selector
    image_path = Path(image_path).resolve()
    return IndividualSolderSelector(image_path, read_image(image_path), output_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image', type=Path,
                        help='Full aligned PCB image, not a crop from the discarded ROI set.')
    parser.add_argument('--resume', type=Path,
                        help='Saved individual_rois.json; validates source hash, size and all ROI coordinates.')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results' / 'individual_solder_rois')
    args = parser.parse_args()
    if args.image is None and args.resume is None:
        parser.error('Provide --image to start, or --resume to continue a saved individual ROI set.')
    try:
        create_selector(args.image, args.resume, args.output_root).run()
    except (OSError, ValueError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        if isinstance(exc, FileNotFoundError):
            alternatives = sorted((ROOT / 'results' / 'pcb_outline').rglob('07_board_aligned.png'))
            print('Available aligned images (none automatically selected):')
            for path in alternatives:
                print(f'  {path.resolve()}')
            if not alternatives:
                print('  No 07_board_aligned.png found under results/pcb_outline/.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
