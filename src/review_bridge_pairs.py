"""Review geometric pin-pair suggestions before any bridge experiment.

Export: python -B src/review_bridge_pairs.py --rois individual_rois.json --pairs pairs.json
Review: python -B src/review_bridge_pairs.py --resume pair_review.json --interactive

A: request check | X: exclude | ?: unsure | O: manually no bridge observed
B: manually bridge | R: clear manual label | J/K: previous/next | [/]: width
S: save a NEW snapshot | Esc: exit (Y/N confirmation if unsaved)
Pair selection and manual labels are separate. No labels are inferred.
"""
import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from inspect_individual_solder_rois import load_inputs
from pcb_outline import write_image


ROOT = Path(__file__).resolve().parents[1]
CONFIG = {'context_padding_px': 8, 'corridor_width_factor': 1.0}
DECISIONS = ('pending', 'include', 'exclude', 'unsure')
LABELS = ('unknown', 'no_bridge_observed', 'bridge')
WINDOW = 'Review bridge pairs - human decisions only'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bbox_mask(roi, box, shape, inset=0):
    mask = np.zeros(shape[:2], np.uint8)
    x1, y1 = roi['x']-box['x']+inset, roi['y']-box['y']+inset
    x2 = roi['x']+roi['width']-box['x']-inset
    y2 = roi['y']+roi['height']-box['y']-inset
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(shape[1], x2), min(shape[0], y2)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return mask


def geometry(pair, by_id, board_shape):
    """All geometry derives from saved ROI boxes, never new solder coordinates."""
    a, b = (by_id[i] for i in pair['roi_ids'])
    pad = CONFIG['context_padding_px']
    height, width = board_shape[:2]
    x, y = max(0, min(a['x'], b['x'])-pad), max(0, min(a['y'], b['y'])-pad)
    right = min(width, max(a['x']+a['width'], b['x']+b['width'])+pad)
    bottom = min(height, max(a['y']+a['height'], b['y']+b['height'])+pad)
    box = dict(x=x, y=y, width=right-x, height=bottom-y)
    ca = np.array([a['x']+a['width']/2, a['y']+a['height']/2], float)
    cb = np.array([b['x']+b['width']/2, b['y']+b['height']/2], float)
    distance = float(np.linalg.norm(cb-ca))
    if distance < 1e-6:
        raise ValueError(f'{pair["pair_id"]}: coincident ROI centers.')
    direction = (cb-ca)/distance
    def exit_distance(roi):
        return min((roi['width']/2)/abs(direction[0]) if abs(direction[0]) > 1e-9 else float('inf'),
                   (roi['height']/2)/abs(direction[1]) if abs(direction[1]) > 1e-9 else float('inf'))
    start = exit_distance(a)
    end = distance-exit_distance(b)
    corridor_width = min(a['width'], a['height'], b['width'], b['height'])*pair['corridor_width_factor']
    normal = np.array([-direction[1], direction[0]])
    corners = np.array([center+sign*normal*corridor_width/2 for center in (ca, cb) for sign in (-1, 1)])
    clipped = bool(corners[:, 0].min() < x or corners[:, 1].min() < y or
                   corners[:, 0].max() > right or corners[:, 1].max() > bottom)
    yy, xx = np.indices((bottom-y, right-x))
    px, py = xx+x+.5-ca[0], yy+y+.5-ca[1]
    along = px*direction[0]+py*direction[1]
    across = -px*direction[1]+py*direction[0]
    corridor = ((along >= 0) & (along <= distance) & (np.abs(across) <= corridor_width/2)).astype(np.uint8)*255
    gap = ((corridor > 0) & (along >= start) & (along < end)).astype(np.uint8)*255
    third_context, third_corridor = [], []
    for roi_id, roi in by_id.items():
        if roi_id in pair['roi_ids']:
            continue
        mask = bbox_mask(roi, box, corridor.shape)
        if np.any(mask):
            third_context.append(roi_id)
        if np.any((mask > 0) & (corridor > 0)):
            third_corridor.append(roi_id)
    warnings = []
    if end <= start:
        warnings.append('NO_POSITIVE_GEOMETRIC_GAP')
    if third_context:
        warnings.append('THIRD_ROI_IN_CONTEXT')
    if third_corridor:
        warnings.append('THIRD_ROI_IN_CORRIDOR')
    if clipped:
        warnings.append('CORRIDOR_CLIPPED_TO_CONTEXT')
    info = dict(context_bbox_aligned_image=box, center_distance_px=distance,
                center_line_box_gap_px=end-start, corridor_width_px=float(corridor_width),
                third_roi_ids_in_context=third_context, third_roi_ids_in_corridor=third_corridor,
                corridor_clipped_to_context=clipped, warnings=warnings)
    return info, corridor, gap, along, (start, end)


def validate_pair(pair, by_id):
    ids = pair.get('roi_ids')
    if (not isinstance(ids, list) or len(ids) != 2 or
            any(type(v) is not int or v not in by_id for v in ids) or ids[0] >= ids[1]):
        raise ValueError('Each pair requires two different saved ROI IDs in ascending order.')
    if pair.get('pair_id') != f'P_{ids[0]:02d}_{ids[1]:02d}':
        raise ValueError('Pair ID differs from its ROI IDs.')
    if pair.get('review_decision') not in DECISIONS or pair.get('manual_label') not in LABELS:
        raise ValueError('Invalid human review decision or manual label.')
    factor = pair.get('corridor_width_factor')
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not np.isfinite(factor) or not .2 <= factor <= 2.:
        raise ValueError('Corridor width factor must be within 0.2..2.0.')


def new_pair(a, b, origin):
    a, b = sorted((a, b))
    return dict(pair_id=f'P_{a:02d}_{b:02d}', roi_ids=[a, b], origin=origin,
                review_decision='pending', manual_label='unknown',
                corridor_width_factor=CONFIG['corridor_width_factor'])


def load_dataset(rois_path=None, pairs_path=None, resume=None, additions=()):
    if resume is not None:
        saved = json.loads(Path(resume).read_text(encoding='utf-8-sig'))
        if saved.get('operation') != 'human_bridge_pair_review':
            raise ValueError('Resume requires pair_review.json from this tool.')
        provenance = saved['inputs']
        rois_path, pairs_path = Path(provenance['roi_json']), Path(provenance['candidate_pairs'])
        pairs = copy.deepcopy(saved['pairs'])
    else:
        saved = None
    jp, source, _, board, rois = load_inputs(rois_path)
    pairs_path = Path(pairs_path).resolve()
    original = json.loads(pairs_path.read_text(encoding='utf-8-sig'))
    if (original.get('coordinate_space') != 'full_resolution_aligned_image' or
            Path(original['source_image']).resolve() != source or
            original.get('pair_count') != len(original['pairs'])):
        raise ValueError('Candidate-pair source, coordinates or pair count mismatch.')
    provenance = dict(roi_json=str(jp), roi_json_sha256=sha256(jp), source_image=str(source),
                      source_sha256=sha256(source), candidate_pairs=str(pairs_path),
                      candidate_pairs_sha256=sha256(pairs_path), image_width=board.shape[1], image_height=board.shape[0])
    if saved:
        if any(saved['inputs'].get(k) != v for k, v in provenance.items()):
            raise ValueError('Saved review inputs have changed; source hashes or paths do not match.')
    else:
        pairs = [new_pair(*p['roi_ids'], 'geometric_suggestion') for p in original['pairs']]
    by_id = {r['id']: r for r in rois}
    # Validate the original list even if only a subset is retained in a saved review.
    original_seen = set()
    for raw in original['pairs']:
        pair = new_pair(*raw['roi_ids'], 'geometric_suggestion')
        validate_pair(pair, by_id)
        key = pair['pair_id']
        if key in original_seen:
            raise ValueError('Duplicate original candidate pair.')
        original_seen.add(key)
        box = raw['context_bbox_aligned_image']
        if any(type(box.get(k)) is not int for k in ('x', 'y', 'width', 'height')):
            raise ValueError('Invalid candidate context coordinates.')
        if box['x'] < 0 or box['y'] < 0 or box['width'] <= 0 or box['height'] <= 0 or box['x']+box['width'] > board.shape[1] or box['y']+box['height'] > board.shape[0]:
            raise ValueError('Candidate context extends beyond the aligned image.')
        for roi_id in pair['roi_ids']:
            r = by_id[roi_id]
            if not (box['x'] <= r['x'] and box['y'] <= r['y'] and box['x']+box['width'] >= r['x']+r['width'] and box['y']+box['height'] >= r['y']+r['height']):
                raise ValueError('Candidate context does not contain both saved ROI boxes.')
    added_count = 0
    for a, b in additions:
        pair = new_pair(a, b, 'user_supplied_roi_ids')
        if pair['pair_id'] not in {p['pair_id'] for p in pairs}:
            pairs.append(pair)
            added_count += 1
    seen = set()
    for pair in pairs:
        validate_pair(pair, by_id)
        if pair['pair_id'] in seen:
            raise ValueError('Duplicate pair in review.')
        seen.add(pair['pair_id'])
        geometry(pair, by_id, board.shape)
    if not pairs:
        raise ValueError('No pairs to review.')
    return dict(inputs=provenance, board=board, rois=by_id, pairs=pairs,
                resumed_from=str(Path(resume).resolve()) if resume else None,
                added_unsaved_pairs=added_count)


def draw_context(data, pair):
    info, corridor, gap, _, _ = geometry(pair, data['rois'], data['board'].shape)
    box = info['context_bbox_aligned_image']
    x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
    raw = data['board'][y:y+h, x:x+w].copy()
    overlay = raw.copy()
    for mask, color in ((corridor, (255, 180, 0)), (gap, (0, 200, 255))):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 1)
    for roi_id in pair['roi_ids']+info['third_roi_ids_in_context']:
        r = data['rois'][roi_id]
        a, b = (r['x']-x, r['y']-y), (r['x']-x+r['width']-1, r['y']-y+r['height']-1)
        color = (0, 230, 255) if roi_id in pair['roi_ids'] else (180, 150, 180)
        cv2.rectangle(overlay, a, b, color, 1)
        cv2.putText(overlay, f'#{roi_id}', (a[0], max(15, a[1]-2)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    return raw, overlay, info


def contact_sheet(entries, columns=3, cell_w=420, cell_h=290):
    sheet = np.full((max(1, (len(entries)+columns-1)//columns)*cell_h, columns*cell_w, 3), 25, np.uint8)
    for i, (title, details, pixels) in enumerate(entries):
        left, top = i % columns*cell_w, i//columns*cell_h
        for j, text in enumerate((title, details)):
            scale = .43
            while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > cell_w-16 and scale > .24:
                scale -= .02
            cv2.putText(sheet, text, (left+8, top+22+22*j), cv2.FONT_HERSHEY_SIMPLEX, scale, (230, 230, 230), 1, cv2.LINE_AA)
        h, w = pixels.shape[:2]
        scale = min(1., (cell_w-20)/w, (cell_h-70)/h)
        small = cv2.resize(pixels, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        ph, pw = small.shape[:2]
        x, y = left+(cell_w-pw)//2, top+60+(cell_h-70-ph)//2
        sheet[y:y+ph, x:x+pw] = small
        cv2.rectangle(sheet, (left, top), (left+cell_w-1, top+cell_h-1), (70, 70, 70), 1)
    return sheet


def export_review(data, output_root):
    for key, hash_key in (('roi_json', 'roi_json_sha256'), ('source_image', 'source_sha256'),
                          ('candidate_pairs', 'candidate_pairs_sha256')):
        if sha256(data['inputs'][key]) != data['inputs'][hash_key]:
            raise ValueError('Input changed during review; nothing saved.')
    now = datetime.now().astimezone()
    source = Path(data['inputs']['source_image'])
    board_name = source.parent.parent.name
    output = Path(output_root).resolve()/board_name/now.strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    image_dir = output/'pair_images'
    image_dir.mkdir()
    pairs, tiles = [], []
    for pair in data['pairs']:
        validate_pair(pair, data['rois'])
        raw, overlay, info = draw_context(data, pair)
        prefix = image_dir/pair['pair_id']
        write_image(prefix.with_name(prefix.name+'_original.png'), raw)
        image_path = prefix.with_name(prefix.name+'_context.png')
        write_image(image_path, overlay)
        pairs.append(dict(pair, geometry=info, context_image=str(image_path)))
        tiles.append((f'{pair["pair_id"]} | {pair["review_decision"]}',
                      f'label: {pair["manual_label"]} | third ROIs: {info["third_roi_ids_in_context"]}', overlay))
    sheets = output/'contact_sheets'
    sheets.mkdir()
    for start in range(0, len(tiles), 12):
        write_image(sheets/f'pairs_{start//12+1:02d}.png', contact_sheet(tiles[start:start+12]))
    with (output/'candidate_pairs.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['pair_id', 'roi_a', 'roi_b', 'review_decision', 'manual_label',
                                                   'corridor_width_factor', 'third_roi_ids_in_context', 'third_roi_ids_in_corridor'])
        writer.writeheader()
        for pair in pairs:
            writer.writerow(dict(pair_id=pair['pair_id'], roi_a=pair['roi_ids'][0], roi_b=pair['roi_ids'][1],
                                 review_decision=pair['review_decision'], manual_label=pair['manual_label'],
                                 corridor_width_factor=pair['corridor_width_factor'],
                                 **{k: ';'.join(map(str, pair['geometry'][k])) for k in ('third_roi_ids_in_context', 'third_roi_ids_in_corridor')}))
    report = dict(schema_version=1, operation='human_bridge_pair_review', created_at=now.isoformat(),
                  inputs=data['inputs'], resumed_from=data['resumed_from'], config=CONFIG,
                  pair_count=len(pairs), included_pair_count=sum(p['review_decision'] == 'include' for p in pairs),
                  pair_selection_is_not_electrical_adjacency=True,
                  manual_labels_are_user_entered=True, automatic_bridge_classification=False,
                  geometry_note='Cyan = center-line corridor; amber = between ROI box edges. '
                                'ROI centers and box edges are approximations, not confirmed solder boundaries.',
                  pairs=pairs)
    path = output/'pair_review.json'
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Review snapshot: {path}\nPairs: {len(pairs)}; included by user: {report["included_pair_count"]}')
    return path


class PairReviewer:
    def __init__(self, data, output_root):
        self.data, self.output_root = data, output_root
        self.index, self.dirty, self.confirm_exit = 0, bool(data.get('added_unsaved_pairs')), False
        self.last_saved = None
        self.status = 'Decisions and labels change only when you press their keys.'

    def key(self, key):
        if self.confirm_exit:
            if key in (ord('y'), ord('Y')):
                return True
            if key in (ord('n'), ord('N'), 27):
                self.confirm_exit = False
            return False
        if key == 27:
            if not self.dirty:
                return True
            self.confirm_exit = True
            return False
        pair = self.data['pairs'][self.index]
        if key in (ord('a'), ord('A'), ord('x'), ord('X'), ord('?')):
            pair['review_decision'] = 'include' if key in (ord('a'), ord('A')) else 'exclude' if key in (ord('x'), ord('X')) else 'unsure'
            self.dirty = True
        elif key in (ord('o'), ord('O'), ord('b'), ord('B'), ord('r'), ord('R')):
            pair['manual_label'] = 'no_bridge_observed' if key in (ord('o'), ord('O')) else 'bridge' if key in (ord('b'), ord('B')) else 'unknown'
            self.dirty = True
        elif key in (ord('['), ord(']')):
            pair['corridor_width_factor'] = float(np.clip(round(pair['corridor_width_factor']+(.1 if key == ord(']') else -.1), 2), .2, 2.))
            self.dirty = True
        elif key in (ord('j'), ord('J')):
            self.index = (self.index-1) % len(self.data['pairs'])
        elif key in (ord('k'), ord('K'), 32):
            self.index = (self.index+1) % len(self.data['pairs'])
        elif key in (ord('s'), ord('S')):
            try:
                self.last_saved = export_review(self.data, self.output_root)
            except (OSError, ValueError, cv2.error) as exc:
                self.status = 'SAVE FAILED; selections retained. See terminal.'
                print(f'ERROR: {exc}')
            else:
                self.dirty = False
                self.status = 'Saved a new snapshot. Full path in terminal.'
        return False

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            while True:
                pair = self.data['pairs'][self.index]
                _, image, info = draw_context(self.data, pair)
                canvas = np.full((780, 1100, 3), 25, np.uint8)
                scale = min(1080/image.shape[1], 560/image.shape[0])
                image = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))))
                h, w = image.shape[:2]
                canvas[10:10+h, (1100-w)//2:(1100-w)//2+w] = image
                lines = [f'{self.index+1}/{len(self.data["pairs"])} {pair["pair_id"]} | decision: {pair["review_decision"]} | manual: {pair["manual_label"]}',
                         'A: check | X: exclude | ?: unsure | J/K/Space: previous/next | [/]: corridor width',
                         'O: MANUAL no bridge observed | B: MANUAL bridge | R: clear label | S: new snapshot | Esc: exit',
                         f'Corridor factor: {pair["corridor_width_factor"]:.1f}; third ROIs in corridor: {info["third_roi_ids_in_corridor"]}',
                         self.status,
                         'UNSAVED: Y discard and exit / N return' if self.confirm_exit else 'UNSAVED changes' if self.dirty else 'Snapshot saved / no unsaved changes']
                for i, text in enumerate(lines):
                    cv2.putText(canvas, text, (10, 600+i*28), cv2.FONT_HERSHEY_SIMPLEX, .49, (230, 230, 230), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKeyEx(30)
                try:
                    visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    visible = False
                if not visible:
                    if self.key(27):
                        break
                    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                    continue
                if key >= 0 and self.key(key):
                    break
        finally:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rois', type=Path)
    parser.add_argument('--pairs', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--add-pair', nargs=2, type=int, action='append', default=[], metavar=('ROI_A', 'ROI_B'))
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--output-root', type=Path, default=ROOT/'results'/'bridge_pair_review')
    args = parser.parse_args()
    if args.resume and (args.rois or args.pairs):
        parser.error('--resume supplies input paths; do not combine with --rois or --pairs.')
    if not args.resume and not (args.rois and args.pairs):
        parser.error('Provide --rois and --pairs, or --resume.')
    try:
        data = load_dataset(args.rois, args.pairs, args.resume, args.add_pair)
        if args.interactive:
            PairReviewer(data, args.output_root).run()
        else:
            export_review(data, args.output_root)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
