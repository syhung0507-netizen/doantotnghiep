"""Create reviewable, unlabeled pair crops from the explicitly approved v2 PCB.

No old reference/ROI data, camera, classifier or GUI imports are used.
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'datasets/pcb_pairs_v2/reference/prepared_20261030_104952_217001_c45af7c8/pcb_standard_square.png'
# Centers reviewed on this source only, in full-resolution square-image pixels.
UPPER = [(789.5, 773.5), (934, 769), (1072.5, 769.5), (1218.5, 764.5),
         (1356.5, 764.5), (1501.5, 760.5), (1643.5, 758.5)]
LOWER = [(717.5, 1048.5), (860.5, 1048.5), (1004.5, 1044.5), (1144.5, 1043.5),
         (1288.5, 1040.5), (1431.5, 1039.5), (1575.5, 1037.5), (1714.5, 1035.5)]


def main():
    original_bytes = SOURCE.read_bytes()
    source_hash = hashlib.sha256(original_bytes).hexdigest()
    image = cv2.imdecode(np.frombuffer(original_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (2467, 2467):
        raise ValueError('Unexpected approved reference dimensions.')
    run = f'pairs_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    annotations = ROOT / 'datasets/pcb_pairs_v2/annotations' / run
    crops = ROOT / 'datasets/pcb_pairs_v2/crops/unlabeled' / run
    annotations.mkdir(parents=True, exist_ok=False)
    crops.mkdir(parents=True, exist_ok=False)
    pads = [dict(id=f'U{i+1:02}', row='upper', center_xy=list(p), radius_px=50)
            for i, p in enumerate(UPPER)]
    pads += [dict(id=f'L{i+1:02}', row='lower', center_xy=list(p), radius_px=50)
             for i, p in enumerate(LOWER)]
    centers = {pad['id']:np.array(pad['center_xy'], np.float64) for pad in pads}
    groups = [
        ('upper_horizontal', [(f'U{i+1:02}', f'U{i+2:02}') for i in range(6)]),
        ('staggered_between_rows', [(f'U{i+1:02}', f'L{j+1:02}')
                                   for i in range(7) for j in (i, i+1)]),
        ('lower_horizontal', [(f'L{i+1:02}', f'L{i+2:02}') for i in range(7)])]
    full = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    group_overlays = []
    records, tiles = [], []

    def save(path, array):
        ok, encoded = cv2.imencode('.png', array)
        if not ok:
            raise RuntimeError('PNG encoding failed')
        with path.open('xb') as stream:
            stream.write(encoded.tobytes())

    colors = [(0, 210, 255), (255, 160, 0), (70, 230, 70)]
    for row, (group_name, pairs) in enumerate(groups, 1):
        pairs.sort(key=lambda pair: float((centers[pair[0]][0]+centers[pair[1]][0])/2))
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for column, (a_id, b_id) in enumerate(pairs, 1):
            number = len(records)+1
            roi_id = f'ROI_{number:03}'
            a, b = centers[a_id], centers[b_id]
            direction = b-a
            length = np.linalg.norm(direction)
            unit = direction/length
            normal = np.array([-unit[1], unit[0]])
            midpoint = (a+b)/2
            # Rotate the pair into a horizontal strip, retaining both whole pads.
            # 50 px reviewed pad envelope + 10 px surrounding context each side.
            half_height = 60
            out_width, out_height = int(np.ceil(length+120))+1, 121
            center_out = np.array([(out_width-1)/2, (out_height-1)/2])
            rotation = np.vstack([unit, normal])
            matrix = np.column_stack([rotation, center_out-rotation@midpoint])
            inverse = cv2.invertAffineTransform(matrix)
            dest_box = np.float64([[0,0], [out_width-1,0],
                                  [out_width-1,out_height-1], [0,out_height-1]])
            polygon = dest_box@inverse[:,:2].T+inverse[:,2]
            if (polygon.min() < 0 or polygon.max() >= image.shape[0]):
                raise ValueError('ROI leaves source image.')
            # Check no excluded/third IC pad envelope intersects the crop strip.
            for other_id, other in centers.items():
                if other_id in (a_id, b_id):
                    continue
                q = rotation@(other-midpoint)
                dx = max(abs(q[0])-(out_width-1)/2, 0)
                dy = max(abs(q[1])-half_height, 0)
                if np.hypot(dx,dy) <= 50:
                    raise ValueError(f'{roi_id} includes a third pad: {other_id}')
            crop = cv2.warpAffine(image, matrix, (out_width,out_height),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=255)
            path = crops/f'{roi_id}.png'
            save(path,crop)
            bbox_min = np.floor(polygon.min(axis=0)).astype(int)
            bbox_max = np.ceil(polygon.max(axis=0)).astype(int)+1
            records.append(dict(id=roi_id, number=number, row=row, column=column,
                group=group_name, pad_ids=[a_id,b_id],
                pad_centers_xy=[a.tolist(),b.tolist()], center_xy=midpoint.tolist(),
                polygon_xy=polygon.tolist(),
                bbox_xywh=[int(bbox_min[0]),int(bbox_min[1]),
                           int(bbox_max[0]-bbox_min[0]),int(bbox_max[1]-bbox_min[1])],
                crop_size=dict(width=out_width,height=out_height),
                source_to_crop_affine=matrix.tolist(),crop_to_source_affine=inverse.tolist(),
                context_margin_px=10, pad_envelope_radius_px=50,
                crop_path=str(path.relative_to(ROOT)),label=None,
                review_status='pending_user_review'))
            points = np.rint(polygon).astype(np.int32)
            # Labels are staggered on diagonal pairs to remain legible.
            label = (int(midpoint[0]-20),int(polygon[:,1].min()-12))
            if row == 2:
                label = (int(midpoint[0]-20),int(midpoint[1]+(-28 if column%2 else 38)))
            for canvas in (full,overlay):
                cv2.polylines(canvas,[points],True,colors[row-1],3,cv2.LINE_AA)
                cv2.putText(canvas,str(number),label,cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),6,cv2.LINE_AA)
                cv2.putText(canvas,str(number),label,cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2,cv2.LINE_AA)
            tile = np.full((180,420,3),235,np.uint8)
            # Contact sheet previews only: originals remain at native pair scale.
            small = cv2.resize(crop,(min(400,out_width),round(out_height*min(400,out_width)/out_width)))
            h,w=small.shape
            tile[45:45+h,(420-w)//2:(420-w)//2+w]=cv2.cvtColor(small,cv2.COLOR_GRAY2BGR)
            cv2.putText(tile,f'{roi_id}: {a_id} - {b_id}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),2)
            tiles.append(tile)
        save(annotations/f'roi_row_{row}.png',overlay)
        group_overlays.append(overlay)

    save(annotations/'roi_overlay.png',full)
    # Tight overview of only the inspected IC rows; no PCB pixels are modified.
    save(annotations/'roi_overlay_detail.png',full[650:1170,610:1825])
    while len(tiles)%4:
        tiles.append(np.full((180,420,3),235,np.uint8))
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    save(annotations/'roi_contact_sheet.png',sheet)
    assert len(records)==27 and len(list(crops.glob('*.png')))==27
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    report=dict(schema_version=1, source_image=str(SOURCE.relative_to(ROOT)),
        source_sha256=source_hash, source_size=dict(width=2467,height=2467),
        coordinate_system='source square image pixels; origin top-left; x right, y down',
        scope='15 IC L298N solder pads only; external connector pads excluded',
        exclusions=['four mounting holes','OUT1-OUT4 pads','power connector pads',
                    'lower control connector row','other component pads and vias'],
        pairing_policy='6 upper consecutive + 14 nearest staggered diagonals + 7 lower consecutive',
        numbering='left to right within 3 pair-center rows, then top to bottom',
        crop_policy='oriented rectangle along pad-center segment; both full pad envelopes + gap + 10px context; affine rotation only, no scale',
        bbox_note='axis-aligned bbox is informational; use polygon/affine for the actual crop, especially diagonal pairs',
        review_status='pending_user_review_of_scope_and_pair_selection',
        class_labels_assigned=False,roi_count=len(records),pads=pads,rois=records,
        checks=dict(source_unchanged=True,all_crop_polygons_inside_source=True,
                    no_third_IC_pad_envelope_in_crop=True,all_crops_saved=True),
        outputs=dict(annotations=str(annotations.relative_to(ROOT)),crops=str(crops.relative_to(ROOT))))
    with (annotations/'pair_rois.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(dict(roi_count=len(records),annotations=str(annotations),crops=str(crops)),indent=2))


if __name__=='__main__':
    main()
