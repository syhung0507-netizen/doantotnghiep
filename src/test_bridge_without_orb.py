"""Independent camera-crop experiment with its own manually marked solder ROIs.

No reference registration, canonical resize, old ROI coordinates or hash
confirmation. Use --select-rois on this crop. Reuse boxes only on the SAME saved
crop via --input-mode cropped --rois PATH. No automatic solder localization.
"""
import argparse
import base64
import copy
import json
import shutil
import sys
import traceback
import uuid
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import capture_bridge_inspection as capture
import blind_solder_bridge_test as detector
from pcb_outline import detect_outline, read_image, write_image
import pcb_outline as outline_tools


OUTPUT_ROOT = capture.ROOT/'results'/'bridge_without_orb'
WARNING = 'EXPERIMENT: native PCB crop, independent ROIs, NO ORB/reference registration; accuracy NOT validated.'
ROI_OPERATION = 'manual_solder_rois_on_experimental_pcb_crop'


def progress(message):
    print('[PCB experiment] '+message, flush=True)


def outer_outline_fallback(image):
    """Experimental crop only: retain outer Hough lines lost to the main line cap.

    Reuses the exact edge/contrast/geometry tests; no solder thresholds change.
    Largest supported boundary is considered before internal track rectangles.
    """
    h, w = image.shape[:2]
    scale = min(1., 1200/max(h, w))
    small = cv2.resize(image, (round(w*scale), round(h*scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 10, 30)
    distance = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
    sh, sw = gray.shape
    segments = cv2.HoughLinesP(edges, 1, np.pi/1800, 80,
                              minLineLength=int(.22*min(sh, sw)), maxLineGap=30)
    groups = [[], []]
    center = np.array([sw/2, sh/2, 1.])
    if segments is not None:
        for segment in sorted(segments[:, 0], key=lambda s: -np.hypot(s[2]-s[0], s[3]-s[1])):
            angle = np.degrees(np.arctan2(float(segment[3]-segment[1]), float(segment[2]-segment[0]))) % 180
            direction = 0 if min(angle, 180-angle) <= 20 else 1 if abs(angle-90) <= 20 else None
            if direction is None:
                continue
            line = outline_tools._line(segment)
            if line[1 if direction == 0 else 0] < 0:
                line = -line
            group = groups[direction]
            if not any(abs(line@center-old@center) < 8 and abs(line[:2]@old[:2]) > np.cos(np.radians(2)) for old in group):
                group.append(line)
    record = dict(success=False, source='experiment_outer_hough', line_counts=[len(g) for g in groups],
                  reason='No additional supported outer boundary.', candidates=[])
    # Bound work explicitly rather than silently discarding possible outer edges.
    if any(len(g) > 36 for g in groups):
        record['reason'] = 'Too many distinct lines for bounded experimental fallback; no boundary forced.'
        return {}, record
    for a, b in combinations(groups[0], 2):
        for c, d in combinations(groups[1], 2):
            points = [outline_tools._intersection(x, y) for x, y in ((a, c), (a, d), (b, d), (b, c))]
            if any(p is None for p in points):
                continue
            points = outline_tools._cyclic_corners(points)
            reasons = []
            metrics = outline_tools._measure(points, gray, distance, reasons)
            if metrics is None or not metrics['accepted']:
                continue
            full = points*np.float32([w/sw, h/sh])
            try:
                full, _ = outline_tools._rectification_geometry(image, full, None)
            except (ValueError, cv2.error):
                continue
            record['candidates'].append(dict(corners_original=full.tolist(), metrics=metrics))
    candidates = sorted(record['candidates'], key=lambda c: c['metrics']['area_fraction'], reverse=True)
    if not candidates:
        return {}, record
    best = candidates[0]
    points = np.float32(best['corners_original'])
    for other in candidates[1:]:
        if other['metrics']['area_fraction'] < .85*best['metrics']['area_fraction']:
            continue
        other_points = np.float32(other['corners_original'])
        intersection, _ = cv2.intersectConvexConvex(points, other_points)
        if intersection/min(cv2.contourArea(points), cv2.contourArea(other_points)) < .8:
            record['reason'] = 'Ambiguous outer boundaries remain; crop not forced.'
            return {}, record
    x, y, bw, bh = cv2.boundingRect(points)
    overlay = image.copy()
    cv2.polylines(overlay, [np.rint(points).astype(np.int32)], True, (0, 255, 0), 6)
    record.update(success=True, reason='Largest outer boundary passed unchanged edge/contrast/geometry checks.',
                  corners_original=points.tolist(), metrics=best['metrics'],
                  crop_bbox_original=dict(x=x, y=y, width=bw, height=bh))
    return {'05_experiment_outer_outline': overlay}, record


def pair_scope():
    """Read IDs/pairs only; never load old individual ROI coordinates."""
    source = json.loads(capture.SCOPE_PATH.read_text(encoding='utf-8-sig'))
    if (source.get('operation') != 'geometric_pair_list_filtered_by_user_scope' or
            source.get('pair_count') != 29 or len(source.get('pairs', [])) != 29 or
            set(source.get('excluded_roi_ids', [])) != {30, 31, 32}):
        raise ValueError('Expected unchanged 29-pair scope excluding ROI 30..32.')
    pairs, seen = [], set()
    required = source['roi_ids_in_scope']
    if len(required) != len(set(required)) or set(required) != set(range(1, 30)) | {33, 34}:
        raise ValueError('Unexpected retained/context ROI IDs.')
    for raw in source['pairs']:
        ids = raw['roi_ids']
        if (len(ids) != 2 or any(type(i) is not int or i not in required for i in ids) or
                ids[0] >= ids[1] or {30, 31, 32}.intersection(ids)):
            raise ValueError('Invalid retained pair endpoints.')
        name = f'P_{ids[0]:02d}_{ids[1]:02d}'
        if name in seen:
            raise ValueError('Duplicate retained pair.')
        seen.add(name)
        pairs.append(dict(pair_id=name, roi_ids=list(ids), corridor_width_factor=1.0))
    covered = sorted({i for pair in pairs for i in pair['roi_ids']})
    if covered != source['covered_roi_ids'] or covered != list(range(1, 30)):
        raise ValueError('Retained pair coverage changed.')
    return dict(pairs=pairs, required_roi_ids=sorted(required), covered_roi_ids=covered,
                context_only_roi_ids=[33, 34], excluded_roi_ids=[30, 31, 32])


def validate_crop_rois(document, crop_path, shape, required_ids):
    """Crop-relative geometry with source path/dimensions, no hash approval."""
    if (document.get('operation') != ROI_OPERATION or document.get('schema_version') != 1 or
            document.get('coordinate_space') != 'experimental_pcb_crop_pixels'):
        raise ValueError('ROI_SCHEMA_INVALID: use crop ROIs, not individual_rois.json.')
    if Path(document.get('source_image', '')).resolve() != Path(crop_path).resolve():
        raise ValueError('ROI_SOURCE_MISMATCH: select ROIs on this crop, not another capture.')
    if (document.get('image_width'), document.get('image_height')) != (shape[1], shape[0]):
        raise ValueError('ROI_DIMENSIONS_MISMATCH')
    if any(document.get(k) != v for k, v in dict(origin='top_left', units='pixels', x_axis='right', y_axis='down').items()):
        raise ValueError('ROI_COORDINATE_CONVENTION_INVALID')
    by_id = {}
    for raw in document.get('rois', []):
        if any(type(raw.get(k)) is not int for k in ('id', 'x', 'y', 'width', 'height')):
            raise ValueError('ROI geometry must contain integers.')
        i, x, y, w, h = (raw[k] for k in ('id', 'x', 'y', 'width', 'height'))
        if i not in required_ids or i in by_id or min(x, y) < 0 or min(w, h) <= 0 or x+w > shape[1] or y+h > shape[0]:
            raise ValueError('ROI_INVALID_OR_EXCLUDED: duplicate, out of bounds or outside retained IDs.')
        by_id[i] = {k: raw[k] for k in ('id', 'x', 'y', 'width', 'height')}
    missing = sorted(set(required_ids)-set(by_id))
    if missing:
        raise ValueError('SOLDER_ROIS_MISSING: '+', '.join(map(str, missing)))
    return [by_id[i] for i in sorted(by_id)]


def _select_crop_rois_opencv(board, crop_path, required_ids):
    """Standalone OpenCV annotation; the PyQt application is unchanged."""
    factor = min(1., 1200/board.shape[1], 850/board.shape[0])
    size = (max(1, round(board.shape[1]*factor)), max(1, round(board.shape[0]*factor)))
    display = cv2.resize(board, size, interpolation=cv2.INTER_AREA)
    sx, sy = board.shape[1]/size[0], board.shape[0]/size[1]
    boxes = []
    window = 'Experimental solder ROIs - drag; Enter accept; Esc cancel'
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        for i in required_ids:
            progress(f'OpenCV: waiting for ROI #{i} ({len(boxes)+1}/{len(required_ids)}); Enter accepts, Esc cancels.')
            view = display.copy()
            for box in boxes:
                cv2.rectangle(view, (round(box['x']/sx), round(box['y']/sy)),
                              (round((box['x']+box['width'])/sx), round((box['y']+box['height'])/sy)), (0, 255, 0), 1)
                cv2.putText(view, str(box['id']), (round(box['x']/sx), max(15, round(box['y']/sy))),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
            cv2.putText(view, f'Mark solder ROI #{i}'+(' (context only)' if i in (33, 34) else ''),
                        (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 200, 255), 2)
            x, y, w, h = cv2.selectROI(window, view, showCrosshair=True, fromCenter=False)
            if w <= 0 or h <= 0:
                break
            x1, y1 = round(x*sx), round(y*sy)
            x2, y2 = min(board.shape[1], round((x+w)*sx)), min(board.shape[0], round((y+h)*sy))
            boxes.append(dict(id=i, x=x1, y=y1, width=x2-x1, height=y2-y1))
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error as exc:
            progress('OpenCV window cleanup failed: '+str(exc))
    return dict(schema_version=1, operation=ROI_OPERATION, coordinate_space='experimental_pcb_crop_pixels',
                source_image=str(Path(crop_path).resolve()), image_width=board.shape[1], image_height=board.shape[0],
                origin='top_left', units='pixels', x_axis='right', y_axis='down', rois=boxes,
                selection_method='manual_on_current_crop', context_only_roi_ids=[33, 34])


def _select_crop_rois_tk(board, crop_path, required_ids):
    import tkinter as tk
    root = tk.Tk()
    boxes = []
    try:
        root.title('PCB experiment - independent solder ROI editor')
        factor = min(1., min(1200, root.winfo_screenwidth()-80)/board.shape[1],
                     min(850, root.winfo_screenheight()-180)/board.shape[0])
        width, height = max(1, round(board.shape[1]*factor)), max(1, round(board.shape[0]*factor))
        preview = cv2.resize(board, (width, height), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode('.png', preview)
        if not ok:
            raise RuntimeError('Cannot encode the ROI editor preview.')
        photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode('ascii'), master=root)
        label = tk.Label(root, anchor='w')
        label.pack(fill='x')
        canvas = tk.Canvas(root, width=width, height=height, highlightthickness=0)
        canvas.pack()
        canvas.create_image(0, 0, anchor='nw', image=photo)
        state = dict(start=None, pending=None, item=None, cancelled=False)

        def prompt():
            i = required_ids[len(boxes)]
            message = f'ROI #{i} ({len(boxes)+1}/{len(required_ids)})'+(' - context only' if i in (33, 34) else '')
            label.config(text=message+' | Drag around solder, Enter/Accept saves; Esc cancels.')
            progress('Tk: '+message)

        def start(event):
            if state['item'] is not None:
                canvas.delete(state['item'])
            state['start'] = (max(0, min(width, event.x)), max(0, min(height, event.y)))
            state['pending'] = None

        def drag(event):
            if state['start'] is None:
                return
            x, y = max(0, min(width, event.x)), max(0, min(height, event.y))
            x0, y0 = state['start']
            state['pending'] = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
            if state['item'] is None:
                state['item'] = canvas.create_rectangle(*state['pending'], outline='red', width=2)
            else:
                canvas.coords(state['item'], *state['pending'])

        def accept(event=None):
            pending = state['pending']
            if pending is None or pending[2]-pending[0] < 1 or pending[3]-pending[1] < 1:
                label.config(text='Draw a non-empty rectangle before accepting.')
                return
            x1, y1, x2, y2 = pending
            sx, sy = board.shape[1]/width, board.shape[0]/height
            boxes.append(dict(id=required_ids[len(boxes)], x=round(x1*sx), y=round(y1*sy),
                              width=round(x2*sx)-round(x1*sx), height=round(y2*sy)-round(y1*sy)))
            canvas.itemconfig(state['item'], outline='lime')
            canvas.create_text(x1, max(8, y1), text=str(boxes[-1]['id']), fill='lime', anchor='sw')
            state.update(start=None, pending=None, item=None)
            if len(boxes) == len(required_ids):
                root.destroy()
            else:
                prompt()

        def cancel(event=None):
            state['cancelled'] = True
            progress(f'ROI selection cancelled; preserved {len(boxes)}/{len(required_ids)} boxes.')
            root.destroy()

        canvas.bind('<ButtonPress-1>', start)
        canvas.bind('<B1-Motion>', drag)
        canvas.bind('<ButtonRelease-1>', drag)
        root.bind('<Return>', accept)
        root.bind('<Escape>', cancel)
        root.protocol('WM_DELETE_WINDOW', cancel)
        buttons = tk.Frame(root)
        buttons.pack(fill='x')
        tk.Button(buttons, text='Accept rectangle (Enter)', command=accept).pack(side='left')
        tk.Button(buttons, text='Cancel remaining (Esc)', command=cancel).pack(side='right')
        prompt()
        root.update_idletasks()
        root.lift()
        root.focus_force()
        progress(f'Tk editor opened: {width} x {height}; waiting for solder rectangles.')
        root.mainloop()
    except BaseException:
        try:
            root.destroy()
        except tk.TclError:
            pass  # Window already destroyed; preserve the original exception.
        raise
    return dict(schema_version=1, operation=ROI_OPERATION, coordinate_space='experimental_pcb_crop_pixels',
                source_image=str(Path(crop_path).resolve()), image_width=board.shape[1], image_height=board.shape[0],
                origin='top_left', units='pixels', x_axis='right', y_axis='down', rois=boxes,
                selection_method='manual_on_current_crop', gui_backend='tk', context_only_roi_ids=[33, 34])


def select_crop_rois(board, crop_path, required_ids, backend='auto'):
    failures = []
    choices = ('tk', 'opencv') if backend == 'auto' else (backend,)
    for choice in choices:
        progress('Opening standalone ROI editor: '+choice)
        try:
            document = (_select_crop_rois_tk if choice == 'tk' else _select_crop_rois_opencv)(board, crop_path, required_ids)
            document['gui_backend'] = choice
            document['gui_fallback_errors'] = failures
            return document
        except (ImportError, RuntimeError, cv2.error) as exc:
            failures.append(f'{choice}: {exc}')
            progress('GUI initialization/selection failed: '+failures[-1])
        except Exception as exc:
            # TclError is intentionally handled here without requiring Tk to import.
            failures.append(f'{choice}: {type(exc).__name__}: {exc}')
            progress('GUI initialization/selection failed: '+failures[-1])
    raise RuntimeError('ROI_GUI_UNAVAILABLE: '+' | '.join(failures))


def run(image_path, output_root=OUTPUT_ROOT, input_mode='camera', rois_path=None, select_rois=False,
        roi_backend='auto', progress_callback=None, roi_provider=None, raw_preview_callback=None):
    # Callbacks let the PyQt adapter reuse this exact pipeline in its worker;
    # no Tk/OpenCV editor is opened by that adapter.
    emit = progress_callback or progress
    if input_mode not in ('camera', 'cropped') or (rois_path and select_rois):
        raise ValueError('Choose camera/cropped mode and at most one ROI input method.')
    image_path = Path(image_path).resolve()
    emit('Input: '+str(image_path))
    if not image_path.is_file():
        raise FileNotFoundError('Input image does not exist: '+str(image_path))
    stamp = datetime.now().astimezone()
    output = Path(output_root).resolve()/(stamp.strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    emit('Results: '+str(output))
    original = output/('input'+image_path.suffix.lower())
    shutil.copyfile(image_path, original)
    image = read_image(original)
    emit(f'Decoded image: {image.shape[1]} x {image.shape[0]}.')
    if raw_preview_callback:
        raw_preview_callback(image)
    scope = pair_scope()
    protocol = dict(optical_config=copy.deepcopy(detector.optical.CONFIG),
                    minimum_spanning_gap_projection_fraction=.90)
    if protocol['optical_config']['opening_iterations'] != 0:
        raise ValueError('Frozen morphology configuration changed.')
    diagnostics, board = {}, None
    if input_mode == 'cropped':
        board = image.copy()
        roi_source = image_path
        geometry = dict(success=None, attempted=False, reason='Caller supplied a PCB crop; no reference, resize or warp.')
    else:
        emit('Detecting PCB outline before ROI selection...')
        cv2.setRNGSeed(0)
        diagnostics, geometry = detect_outline(image, output_size=None)
        emit('Initial outline: '+geometry['reason'])
        if not geometry['success']:
            emit('Trying experimental outer-edge proposals with unchanged validation limits...')
            extra_diagnostics, fallback = outer_outline_fallback(image)
            diagnostics.update(extra_diagnostics)
            if fallback['success']:
                fallback['initial_outline_diagnostics'] = geometry
                geometry = fallback
            else:
                geometry['experimental_outer_fallback'] = fallback
            emit('Experimental outline: '+fallback['reason'])
        if geometry['success']:
            box = geometry['crop_bbox_original']
            x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
            board = image[y:y+h, x:x+w].copy()
            polygon = np.rint(np.asarray(geometry['corners_original'])-[x, y]).astype(np.int32)
            mask = np.zeros(board.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, polygon, 255)
            board = cv2.bitwise_and(board, board, mask=mask)
            diagnostics['06_crop_polygon_mask'] = mask
        roi_source = output/'pcb_crop.png'
    # The helper's perspective candidate is not used by the detector. Crop pixels
    # keep their original scale; only pixels outside the detected polygon are zero.
    diagnostics = {k: v for k, v in diagnostics.items() if k != '07_board_aligned'}
    adir = output/'outline'
    adir.mkdir()
    artifacts = {}
    for name, pixels in diagnostics.items():
        write_image(adir/(name+'.png'), pixels)
        artifacts[name] = f'outline/{name}.png'
    crop_path = output/'pcb_crop.png'
    reason, roi_document, rois = None, None, []
    if board is None:
        reason = 'PCB_OUTLINE_NOT_FOUND: '+geometry['reason']
        emit(reason+'; ROI editor cannot open on an unidentified PCB.')
    else:
        write_image(crop_path, board)
        emit(f'PCB crop saved: {crop_path} ({board.shape[1]} x {board.shape[0]}).')
        if select_rois:
            roi_source = crop_path
            try:
                roi_document = select_crop_rois(board, roi_source, scope['required_roi_ids'], roi_backend)
            except Exception as exc:
                reason = 'ROI_GUI_ERROR: '+str(exc)
                emit(reason)
                (output/'gui_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        elif rois_path:
            try:
                roi_document = json.loads(Path(rois_path).read_text(encoding='utf-8-sig'))
            except (OSError, ValueError) as exc:
                reason = 'EXPERIMENT_ROI_READ_ERROR: '+str(exc)
        elif roi_provider:
            try:
                roi_document = roi_provider(board, roi_source, scope['required_roi_ids'])
                if roi_document is None:
                    reason = 'SOLDER_ROIS_NOT_DEFINED: select independent solder ROIs on this crop.'
            except (OSError, ValueError, TypeError, KeyError) as exc:
                reason = 'EXPERIMENT_ROI_ERROR: '+str(exc)
        else:
            reason = 'SOLDER_ROIS_NOT_DEFINED: draw independent solder ROIs with --select-rois on this PCB crop.'
        if roi_document is not None:
            try:
                rois = validate_crop_rois(roi_document, roi_source, board.shape, scope['required_roi_ids'])
            except (ValueError, TypeError, KeyError) as exc:
                reason = 'EXPERIMENT_ROI_ERROR: '+str(exc)
            saved_document = copy.deepcopy(roi_document)
            if rois:
                # The output crop is an exact lossless copy of the validated ROI
                # image, so save a self-contained crop/ROI pair for easy replay.
                saved_document['copied_from_roi_source_image'] = saved_document['source_image']
                saved_document['source_image'] = str(crop_path.resolve())
            detector.json_write(output/'experiment_rois.json', saved_document)
    results = []
    if board is not None:
        scope.update(width=board.shape[1], height=board.shape[0], rois=rois)
    if reason is None:
        emit('Analyzing the unchanged 29 retained pairs using experimental crop ROIs...')
        by_id = {r['id']: r for r in rois}
        try:
            for pair in scope['pairs']:
                detector.geometry_tools.geometry(pair, by_id, board.shape)
        except ValueError as exc:
            reason = 'ROI_PAIR_GEOMETRY_INVALID: '+str(exc)
    if reason is None:
        cv2.setRNGSeed(0)
        results = [detector.analyze_aligned_pair(board, pair, by_id, protocol) for pair in scope['pairs']]
        records = [row for _, row in results]
        capture.validate_records(records, scope, True)  # Aggregate/box checks, not ORB.
        write_image(output/'roi_overlay.png', capture.roi_overlay(board, scope))
    else:
        records = [dict(pair_id=p['pair_id'], roi_ids=p['roi_ids'], status='insufficient_data',
                        methods=[], reasons=[reason]) for p in scope['pairs']]
        capture.validate_records(records, scope, False)
    for images, row in results:
        folder = output/'pairs'/row['pair_id']
        folder.mkdir(parents=True)
        for name, pixels in images.items():
            write_image(folder/(name+'.png'), pixels)
        row['artifact_directory'] = folder.relative_to(output).as_posix()
    marked = capture.annotate_pairs(board, records) if results else (board if board is not None else image).copy()
    cv2.rectangle(marked, (0, 0), (marked.shape[1]-1, 45), (20, 20, 20), -1)
    cv2.putText(marked, 'EXPERIMENT - CROP ROIs - NO ORB - NOT VALIDATED', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, min(.8, marked.shape[1]/1000), (0, 200, 255), 2)
    write_image(output/'annotated.png', marked)
    counts = Counter(r['status'] for r in records)
    report = dict(schema_version=2, operation='independent_bridge_experiment_on_native_pcb_crop',
                  created_at=stamp.isoformat(), experimental=True, warning=WARNING,
                  inspection_status='experimental_analysis_completed' if results else 'insufficient_data',
                  reason=reason, orb_registration=dict(performed=False, passed=None, status='not_used'),
                  reference_image_used=False, old_roi_coordinates_used=False,
                  input_path=str(image_path), input_mode=input_mode, outline_detection=geometry,
                  detector_input_transform=dict(perspective_warp_used=False, resized=False,
                      type='polygon_masked_native_bbox_crop' if input_mode == 'camera' else 'caller_supplied_crop'),
                  roi_source=str(roi_source), roi_coordinate_space='experimental_pcb_crop_pixels',
                  experimental_roi_count=len(rois), context_only_roi_ids=[33, 34],
                  algorithm_id=detector.ALGORITHM_ID, protocol=protocol,
                  source_sha256={name: detector.digest(capture.ROOT/'src'/name) for name in detector.DEPENDENCIES},
                  script_sha256=detector.digest(__file__),
                  expected_pair_count=29, executed_pair_count=len(results), reported_pair_count=len(records),
                  covered_roi_ids=scope['covered_roi_ids'], excluded_roi_ids=[30, 31, 32],
                  pair_counts={s: counts[s] for s in detector.STATES}, pairs=records,
                  labels_read=False, automatic_quality_verdict=None,
                  outputs=dict(input_image=str(original), pcb_crop=str(crop_path) if board is not None else None,
                      annotated_image=str(output/'annotated.png'), diagnostics=artifacts),
                  limitations=['No automatic solder localization: manual crop ROIs are required.',
                               'ROI IDs must identify the same physical pins as the retained pair list.',
                               'Native camera pixel scale differs from the old canonical scale; thresholds are unchanged.',
                               'bridge_candidate is optical evidence, not a confirmed physical bridge.',
                               'no_connection_observed and insufficient_data never imply PCB OK.'])
    detector.csv_write(output/'pair_results.csv', [dict(pair_id=r['pair_id'], roi_ids=r['roi_ids'],
        status=r['status'], reasons=r['reasons'], experimental_without_orb=True) for r in records])
    detector.csv_write(output/'method_metrics.csv', [dict(pair_id=r['pair_id'], **m) for r in records for m in r['methods']]
                       or [dict(status='unavailable', reason=reason)])
    detector.json_write(output/'report.json', report)
    lines = ['# PCB crop bridge experiment - no reference registration', '', WARNING, '',
             f'- Executed pairs: {len(results)}/29. Excluded: ROI 30, 31, 32.',
             f'- Experimental solder ROI boxes: {len(rois)}; IDs 33 and 34 are context only.',
             f'- Counts: {dict(counts)}.', f'- Stop reason: {reason or "none"}.', '',
             'No ORB, reference comparison, old ROI coordinates, canonical resize or hash confirmation.',
             'The detector uses pcb_crop.png at native pixel scale, with newly marked crop-relative boxes.', '',
             '## Workflow', '',
             '1. Run camera mode to find the PCB and save pcb_crop.png.',
             '2. Run --image PATH_TO_SAVED_CROP --input-mode cropped --select-rois to mark each solder by its physical ROI ID.',
             '3. Rerun that SAME saved crop using --rois PATH_TO_EXPERIMENT_ROIS_JSON.',
             'A different capture/crop needs new ROI marking, even if dimensions match.',
             'Enter accepts a rectangle; Esc/cancel leaves missing ROIs and stops analysis.', '',
             '## Artifacts', '',
             'input.*, pcb_crop.png, outline/, experiment_rois.json, roi_overlay.png, annotated.png,',
             'pairs/, pair_results.csv, method_metrics.csv, report.json and report.md (where available).', '',
             '| Pair | ROI IDs | Status | Reasons |', '|---|---|---|---|']
    lines += [f"| {r['pair_id']} | {r['roi_ids']} | {r['status']} | {'; '.join(r['reasons'])} |" for r in records]
    lines += ['', *report['limitations']]
    with (output/'report.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines)+'\n')
    emit(f'Finished: {len(results)}/29 pairs analyzed. '+(reason or str(report['pair_counts'])))
    emit('Report: '+str(output/'report.md'))
    return output, report


def main():
    progress('Starting standalone PCB crop experiment (no ORB, no camera/Qt imports).')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--input-mode', choices=('camera', 'cropped'), default='camera')
    roi_args = parser.add_mutually_exclusive_group()
    roi_args.add_argument('--select-rois', action='store_true', help='Draw fresh solder ROIs in a standalone OpenCV window')
    roi_args.add_argument('--rois', type=Path, help='Independent ROI JSON for the SAME saved crop')
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--roi-backend', choices=('auto', 'tk', 'opencv'), default='auto',
                        help='auto: try standalone Tk first, then OpenCV; never changes PyQt')
    args = parser.parse_args()
    try:
        output, report = run(args.image, args.output_root, args.input_mode, args.rois, args.select_rois, args.roi_backend)
    except KeyboardInterrupt:
        progress('Interrupted by user; existing result directories are preserved.')
        return 130
    except Exception as exc:
        print('EXPERIMENT ERROR: '+str(exc), file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1
    print(WARNING)
    print('Output: '+str(output))
    print(json.dumps(dict(executed_pair_count=report['executed_pair_count'], pair_counts=report['pair_counts'],
                          reason=report['reason']), ensure_ascii=True))
    return 0 if report['executed_pair_count'] == 29 else 2


if __name__ == '__main__':
    raise SystemExit(main())
