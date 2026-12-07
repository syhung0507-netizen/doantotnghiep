"""Inventory camera originals and recover the frozen 34-pin / 25-pair mapping."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BRANCH = ROOT/'datasets/pcb_yolo_detection_experiment'
sys.path.insert(0, str(ROOT/'src'))
from pcb_mobilenet_inspection import ROI_FILE, SAME_ROW_ROI_IDS, SAME_COLUMN_ROI_IDS
from pcb_insufficient_solder_camera_inspection import PAD_TO_JOINT

LEGACY = ROOT/'results/individual_solder_rois/PCB_20261024_103452_281760/20261027_100914_705301/individual_rois.json'
EVIDENCE = ROOT/'datasets/pcb_insufficient_solder_v1/batch_20261116_171232_404709_85a50b8f/preparation_report.json'
CAPTURE_ROOTS = tuple(ROOT/'results'/d for d in (
    'mobilenet_camera_inspection','sift_new_reference_gui_experiment','auto_rotation_gui_experiment',
    'four_hole_gui_experiment'))


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def output(path, value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)


def table(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_bmp(path):
    raw=path.read_bytes()
    if path.suffix.lower()!='.bmp' or raw[:2]!=b'BM':
        raise ValueError('Tệp không phải BMP camera.')
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
    if im is None or im.dtype!=np.uint8 or im.ndim!=2:
        raise ValueError('Tệp không giải mã được dưới dạng Mono8.')
    return raw,im


def inventory():
    sources,excluded,seen=[],[],{}
    for path in sorted((p for root in CAPTURE_ROOTS for p in root.glob('*/PCB_*.bmp')),
                       key=lambda p:(p.name,str(p)),reverse=True):
        try:
            record_path=path.parent/'report.json'
            if not record_path.is_file():
                record_path=path.parent/'experiment_report.json'
            record=load(record_path)
            record=record.get('alignment',record)
            snapshot=record['snapshot']
            raw,im=read_bmp(path)
            file_sha,pixel_sha=sha(raw),sha(im.tobytes())
            if (Path(record['source_path']).resolve()!=path.resolve()
                    or im.shape!=(snapshot['height'],snapshot['width'])
                    or snapshot['pixel_bytes_sha256']!=pixel_sha):
                raise ValueError('BMP khác source_path, kích thước hoặc checksum pixel trong metadata.')
            if pixel_sha in seen:
                raise ValueError(f'Trùng pixel với {seen[pixel_sha]}.')
            seen[pixel_sha]=path
            sources.append(dict(image_id=f'{path.stem}__{pixel_sha[:12]}',path=str(path),width=im.shape[1],
                                height=im.shape[0],file_sha256=file_sha,pixel_sha256=pixel_sha,
                                captured_at=snapshot.get('snapshot_at'),metadata=str(record_path),
                                physical_pcb_id=None))
        except (OSError,ValueError,KeyError,TypeError,cv2.error) as exc:
            excluded.append(dict(path=str(path),reason=str(exc)))
    return sources,excluded


def mapping():
    bridge,legacy,prep=load(ROI_FILE),load(LEGACY),load(EVIDENCE)
    protected=prep['protected_sha256']
    for path in (LEGACY,ROI_FILE,Path(legacy['source_image']),ROOT/bridge['source_image']):
        if sha(path.read_bytes())!=protected[str(path)]:
            raise ValueError(f'Checksum nguồn ánh xạ thay đổi: {path}')
    landmarks={p['id']:p for p in bridge['pads']}
    landmarks.update({f'ISOLATED_{i}':p for i,p in enumerate(bridge['isolated_features_without_pair'],1)})
    numbered={f'ROI_{r["id"]:02}':r for r in legacy['rois']}
    pins=[]
    H=np.array(prep['alignment']['camera_to_legacy_homography'])
    for row in prep['alignment']['physical_landmark_matches']:
        pid,old=row['landmark_id'],row['roi_id']
        box=numbered[old]
        center=landmarks[pid]['center_xy']
        x,y=cv2.perspectiveTransform(np.float64([[center]]),H)[0,0]
        if not (box['x']<=x<box['x']+box['width'] and box['y']<=y<box['y']+box['height']):
            raise ValueError(f'{pid}: tâm không nằm trong {old}.')
        idx=PAD_TO_JOINT.get(pid,{'ISOLATED_1':1,'ISOLATED_2':2}.get(pid))
        pins.append(dict(pin_id=pid,legacy_roi=old,active_solder_roi=f'ROI_{idx:03}' if idx else None,
                         canonical_center_xy=center,legacy_center_xy=[float(x),float(y)],
                         pairs=[]))
    if len(pins)!=34 or len({p['pin_id'] for p in pins})!=34 or {p['legacy_roi'] for p in pins}!=set(numbered):
        raise ValueError('Ánh xạ 34 chân không phải song ánh.')
    by_id={p['pin_id']:p for p in pins}
    pairs=[]
    for r in bridge['rois']:
        rid=r['id']
        if rid not in SAME_ROW_ROI_IDS|SAME_COLUMN_ROI_IDS:continue
        for pid in r['pad_ids']:
            by_id[pid]['pairs'].append(rid)
        pairs.append(dict(roi_id=rid,direction='vertical' if rid in SAME_COLUMN_ROI_IDS else 'horizontal',
                          pins=r['pad_ids'],legacy_rois=[by_id[k]['legacy_roi'] for k in r['pad_ids']],
                          crop_size=r['crop_size']))
    assert len(pairs)==25 and sum(bool(p['pairs']) for p in pins)==32
    return dict(pins=pins,pairs=pairs,canonical_reference=str(ROOT/bridge['source_image']),
                legacy_roi_file=str(LEGACY),bridge_roi_file=str(ROI_FILE),mapping_evidence=str(EVIDENCE))


def diagram(info,path):
    image=cv2.imdecode(np.fromfile(info['canonical_reference'],np.uint8),cv2.IMREAD_COLOR)
    canvas=cv2.copyMakeBorder(image,0,0,0,550,cv2.BORDER_CONSTANT,value=(27,27,27))
    centers={p['pin_id']:tuple(np.round(p['canonical_center_xy']).astype(int)) for p in info['pins']}
    for i,pair in enumerate(info['pairs']):
        a,b=[centers[p] for p in pair['pins']]
        color=(40,190,255) if pair['direction']=='vertical' else (125,230,35)
        cv2.line(canvas,a,b,color,5,cv2.LINE_AA)
        text=f'{pair["roi_id"]}   {pair["pins"][0]} - {pair["pins"][1]}'
        cv2.putText(canvas,text,(image.shape[1]+16,65+i*57),0,.85,color,2,cv2.LINE_AA)
    for p in info['pins']:
        x,y=centers[p['pin_id']]
        label=p['legacy_roi'][-2:]+' '+p['pin_id']
        color=(245,245,245) if p['pairs'] else (250,100,240)
        cv2.circle(canvas,(x,y),9,color,-1)
        y_offset=-28 if int(p['legacy_roi'][-2:])%2 else 36
        cv2.putText(canvas,label,(max(5,x-36),y+y_offset),0,.6,(12,12,12),5,cv2.LINE_AA)
        cv2.putText(canvas,label,(max(5,x-36),y+y_offset),0,.6,color,2,cv2.LINE_AA)
    with path.open('xb') as stream:
        stream.write(cv2.imencode('.jpg',canvas)[1].tobytes())


def main():
    BRANCH.mkdir(exist_ok=False)
    info=mapping()
    output(BRANCH/'pin_mapping.json',info)
    table(BRANCH/'pins.csv',[dict(p,pairs='|'.join(p['pairs'])) for p in info['pins']])
    table(BRANCH/'bridge_pairs.csv',info['pairs'])
    diagram(info,BRANCH/'pin_pair_diagram.jpg')
    sources,excluded=inventory()
    output(BRANCH/'camera_inventory.json',dict(images=sources,excluded=excluded))
    if sources:
        table(BRANCH/'camera_inventory.csv',sources)
        table(BRANCH/'split_plan_blank.csv',[dict(image_id=r['image_id'],physical_pcb_id='',split='') for r in sources])
    for split in ('train','val','test'):
        for kind in ('images','labels'):
            (BRANCH/'dataset_example'/kind/split).mkdir(parents=True)
    (BRANCH/'dataset_example/data.yaml').write_text(
        'train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solder_pin\n',encoding='utf-8')
    print(len(sources),len(excluded),Counter((r['width'],r['height']) for r in sources))


if __name__=='__main__':
    main()
