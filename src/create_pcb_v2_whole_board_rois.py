"""Unlabeled bridge-pair candidates across the newly approved PCB image only."""

import hashlib
import json
from datetime import datetime
from uuid import uuid4

import cv2
import numpy as np

from create_pcb_v2_pair_rois import ROOT, SOURCE, UPPER, LOWER


def main():
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    image = cv2.imdecode(np.frombuffer(SOURCE.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    pads = []

    def add(name, center, radius, group):
        pads.append(dict(id=name, center_xy=list(center), radius_px=radius, group=group))

    for prefix, points in [('U', UPPER), ('L', LOWER)]:
        for index, point in enumerate(points, 1):
            add(f'{prefix}{index:02}', point, 50, 'IC_L298N')
    for name, point in [('OUT_L1', (242.5,1490.5)), ('OUT_L2',(247.5,1774.5)),
                        ('OUT_R1',(2201.5,1459.5)), ('OUT_R2',(2208.5,1745.5))]:
        add(name,point,80,'output_connector')
    for index, point in enumerate([(408,2304),(555.5,2299.5),(698,2299),
                                   (843.5,2296.5),(987,2294),(1129.5,2291.5)],1):
        add(f'CTRL{index}',point,50,'control_header')
    add('CTRL_AUX1',(407,2164),50,'control_header')
    add('CTRL_AUX2',(1122.5,2142.5),50,'control_header')
    add('A1',(1732.5,1824.5),50,'two_pad_cluster_A_identity_unconfirmed')
    add('A2',(1875.5,1823.5),50,'two_pad_cluster_A_identity_unconfirmed')
    for index, point in enumerate([(1380.5,2204.5),(1666.5,2197.5),(1953.5,2192.5)],1):
        add(f'PWR{index}',point,75,'power_connector')

    # Two isolated top features have no eligible neighbor, regardless of identity.
    isolated = [dict(center_xy=[700,389],reason='no nearby solder-pair candidate'),
                dict(center_xy=[1720,375],reason='no nearby solder-pair candidate')]
    candidates, rejected = [], []
    for index,a in enumerate(pads):
        for b in pads[index+1:]:
            pa,pb=np.array(a['center_xy']),np.array(b['center_xy'])
            length=float(np.linalg.norm(pb-pa))
            gap=length-a['radius_px']-b['radius_px']
            if length>330 or gap>190:
                continue
            # Orient from left to right, or top to bottom for near-vertical pairs.
            if (abs(pa[0]-pb[0])<20 and pa[1]>pb[1]) or (abs(pa[0]-pb[0])>=20 and pa[0]>pb[0]):
                a2,b2=b,a
                pa,pb=pb,pa
            else:
                a2,b2=a,b
            midpoint=(pa+pb)/2
            unit=(pb-pa)/length
            rotation=np.vstack([unit,[-unit[1],unit[0]]])
            radius=max(a['radius_px'],b['radius_px'])
            for margin in (10,8,5,2,1):
                half_height=radius+margin
                width=int(np.ceil(length+2*half_height))+1
                height=2*half_height+1
                center_out=np.array([(width-1)/2,(height-1)/2])
                matrix=np.column_stack([rotation,center_out-rotation@midpoint])
                blockers=[]
                for other in pads:
                    if other['id'] in (a['id'],b['id']):
                        continue
                    q=rotation@(np.array(other['center_xy'])-midpoint)
                    dx=max(abs(q[0])-(width-1)/2,0)
                    dy=max(abs(q[1])-half_height,0)
                    if np.hypot(dx,dy)<=other['radius_px']:
                        blockers.append(other['id'])
                if not blockers:
                    break
            if blockers:
                rejected.append(dict(pad_ids=[a['id'],b['id']],reason='third_pad_intersects_pair_crop',blockers=blockers))
                continue
            candidates.append(dict(a=a2,b=b2,midpoint=midpoint,rotation=rotation,
                                   matrix=matrix,width=width,height=height,
                                   distance=length,gap=gap,radius=radius,margin=margin))

    # Cluster pair midpoints into visual rows, then number left to right.
    rows=[]
    for candidate in sorted(candidates,key=lambda c:(c['midpoint'][1],c['midpoint'][0])):
        if not rows or candidate['midpoint'][1]-np.mean([c['midpoint'][1] for c in rows[-1]])>60:
            rows.append([])
        rows[-1].append(candidate)
    run=f'whole_board_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    ann=ROOT/'datasets/pcb_pairs_v2/annotations'/run
    crops=ROOT/'datasets/pcb_pairs_v2/crops/unlabeled'/run
    ann.mkdir(parents=True,exist_ok=False)
    crops.mkdir(parents=True,exist_ok=False)

    def save(path,array):
        ok,data=cv2.imencode('.png',array)
        if not ok:
            raise RuntimeError('PNG encoding failed')
        with path.open('xb') as stream:
            stream.write(data.tobytes())

    full=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    records,tiles=[],[]
    for row_index,row in enumerate(rows,1):
        row.sort(key=lambda c:c['midpoint'][0])
        overlay=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        color=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(row_index*31)%180,220,255]]]),cv2.COLOR_HSV2BGR)[0,0])
        for column,c in enumerate(row,1):
            number=len(records)+1
            roi_id=f'ROI_{number:03}'
            a,b=c['a'],c['b']
            matrix=c['matrix']
            inv=cv2.invertAffineTransform(matrix)
            w,h=c['width'],c['height']
            polygon=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])@inv[:,:2].T+inv[:,2]
            assert polygon.min()>=0 and polygon.max()<2467
            crop=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,borderValue=255)
            path=crops/f'{roi_id}.png'
            save(path,crop)
            points=np.rint(polygon).astype(np.int32)
            mx,my=c['midpoint']
            pos=(int(mx-15),int(my+(-25 if column%2 else 35)))
            for canvas in (overlay,full):
                cv2.polylines(canvas,[points],True,color,3,cv2.LINE_AA)
                cv2.putText(canvas,str(number),pos,cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),6,cv2.LINE_AA)
                cv2.putText(canvas,str(number),pos,cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
            minimum=np.floor(polygon.min(axis=0)).astype(int)
            maximum=np.ceil(polygon.max(axis=0)).astype(int)+1
            records.append(dict(id=roi_id,number=number,row=row_index,column=column,
                pad_ids=[a['id'],b['id']],pad_groups=[a['group'],b['group']],
                center_xy=c['midpoint'].tolist(),pad_centers_xy=[a['center_xy'],b['center_xy']],
                polygon_xy=polygon.tolist(),bbox_xywh=[*minimum.tolist(),*(maximum-minimum).tolist()],
                center_distance_px=c['distance'],estimated_pad_gap_px=c['gap'],
                crop_size=dict(width=w,height=h),source_to_crop_affine=matrix.tolist(),
                crop_to_source_affine=inv.tolist(),context_margin_px=c['margin'],
                pad_envelope_radii_px=[a['radius_px'],b['radius_px']],
                crop_path=str(path.relative_to(ROOT)),label=None,
                review_status='pending_user_review',electrical_net_relationship='unverified'))
            tile=np.full((230,440,3),235,np.uint8)
            scale=min(420/w,170/h,1)
            preview=cv2.resize(crop,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            th,tw=preview.shape
            tile[48:48+th,(440-tw)//2:(440-tw)//2+tw]=cv2.cvtColor(preview,cv2.COLOR_GRAY2BGR)
            cv2.putText(tile,f'{roi_id}: {a["id"]} - {b["id"]}',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),2)
            tiles.append(tile)
        save(ann/f'roi_row_{row_index:02}.png',overlay)
    save(ann/'roi_overlay.png',full)
    save(ann/'roi_overlay_preview.png',cv2.resize(full,(1600,1600),interpolation=cv2.INTER_AREA))
    while len(tiles)%4:
        tiles.append(np.full((230,440,3),235,np.uint8))
    sheet=np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    save(ann/'roi_contact_sheet.png',sheet)
    # Split sheets keep individual samples readable without a tall-image downscale.
    for page,start in enumerate(range(0,len(tiles),16),1):
        page_tiles=tiles[start:start+16]
        save(ann/f'roi_contact_sheet_{page:02}.png',np.vstack([
            np.hstack(page_tiles[i:i+4]) for i in range(0,len(page_tiles),4)]))
    used={p for record in records for p in record['pad_ids']}
    assert used=={p['id'] for p in pads}
    assert len(list(crops.glob('*.png')))==len(records)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    report=dict(schema_version=2,source_image=str(SOURCE.relative_to(ROOT)),source_sha256=source_hash,
        source_size=dict(width=2467,height=2467),scope='bridge pair candidates across whole PCB, including external connector solder pads',
        coordinate_system='source square pixels; top-left origin; x right, y down',
        candidate_policy=dict(max_center_distance_px=330,max_estimated_pad_edge_gap_px=190,
                              third_pad_intersection='reject',context_margin_policy='prefer 10px; reduce to 8,5,2,1px in tight clusters without cutting pad envelopes',
                              note='Geometric candidates at this image scale, not electrically verified bridge verdicts.'),
        exclusions=['mounting holes','vias','non-solder regions','distant pairs','pairs crossing a third pad'],
        isolated_features_without_pair=isolated,review_status='pending_user_review',
        label_policy='unlabeled; no OK/BRIDGE class assigned',
        crop_policy='oriented rectangle; rotation only, no scaling; bbox is informational, use polygon/affine',
        numbering='pair-center visual rows (60px grouping); left to right, top to bottom',
        roi_count=len(records),covered_pad_count=len(pads),pads=pads,rois=records,
        rejected_nearby_pairs=rejected,
        checks=dict(source_unchanged=True,all_listed_pads_have_pair=True,
                    all_polygons_inside_source=True,no_third_listed_pad_in_crop=True),
        outputs=dict(annotations=str(ann.relative_to(ROOT)),crops=str(crops.relative_to(ROOT))))
    with (ann/'pair_rois.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(dict(roi_count=len(records),covered_pad_count=len(pads),
                         annotations=str(ann),crops=str(crops)),indent=2))


if __name__=='__main__':
    main()
