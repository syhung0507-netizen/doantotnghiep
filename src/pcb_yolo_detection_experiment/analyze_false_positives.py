"""Confidence and NMS sweep for an existing YOLO checkpoint, with no training."""
import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path

import cv2
import numpy as np

from prepare import BRANCH, load, output, sha, table
from train_random_trial import iou_matrix


LEVELS=(.25,.4,.5,.6,.7)


def evaluate(result, sample):
    boxes=result.boxes.xyxy.cpu().numpy()
    scores=result.boxes.conf.cpu().numpy()
    truth=np.array([[x,y,x+w,y+h] for x,y,w,h in sample['boxes'].values()],float)
    overlaps=iou_matrix(boxes,truth) if len(boxes) else np.empty((0,34))
    used=set()
    tp=[]
    for i in np.argsort(-scores,kind='stable'):
        order=np.argsort(-overlaps[i])
        match=next((int(j) for j in order if j not in used and overlaps[i,j]>=.5),None)
        tp.append((int(i),match))
        if match is not None:used.add(match)
    accepted={i:j for i,j in tp if j is not None}
    ids=list(sample['boxes'])
    gt_sizes=truth[:,2:]-truth[:,:2]
    typical=np.median(gt_sizes,axis=0)
    detections=[]
    for i,box in enumerate(boxes):
        size=box[2:]-box[:2]
        max_iou=float(overlaps[i].max())
        best=int(overlaps[i].argmax())
        duplicate=(i not in accepted and max_iou>=.5)
        ratio=size/typical
        aspect=float(max(size)/max(1,min(size)))
        detections.append(dict(index=i,x1=float(box[0]),y1=float(box[1]),x2=float(box[2]),y2=float(box[3]),
            width=float(size[0]),height=float(size[1]),confidence=float(scores[i]),TP=i in accepted,
            matched_id=ids[accepted[i]] if i in accepted else '',nearest_id=ids[best],max_gt_iou=max_iou,
            duplicate_gt=duplicate,abnormal_size=bool((ratio<.3).any() or (ratio>3.).any()),
            aspect_ratio=aspect,abnormal_aspect=aspect>4,
            fp_category='DUPLICATE_SOLDER' if duplicate else 'UNREVIEWED' if i not in accepted else 'TP'))
    count=len(accepted)
    own=iou_matrix(boxes,boxes) if len(boxes) else np.empty((0,0))
    summary=dict(detections=len(boxes),TP=count,FP=len(boxes)-count,FN=34-count,
        precision=count/len(boxes) if len(boxes) else 0.,recall=count/34,
        duplicate_gt=sum(r['duplicate_gt'] for r in detections),
        pairs_iou_gt07=int(np.sum(np.triu(own>.70001,1))),
        pairs_iou_gt05=int(np.sum(np.triu(own>.5,1))),
        abnormal_size=sum(r['abnormal_size'] for r in detections),
        abnormal_aspect=sum(r['abnormal_aspect'] for r in detections),
        high_confidence_fp=sum(not r['TP'] and r['confidence']>=.9 for r in detections))
    return summary,detections,truth,used


def visualize(image, detections, truth, used, title):
    canvas=image.copy()
    for j,box in enumerate(truth):
        x,y,xx,yy=np.round(box).astype(int)
        color=(30,225,50) if j in used else (255,130,0)
        cv2.rectangle(canvas,(x,y),(xx,yy),color,4,cv2.LINE_AA)
    for row in detections:
        if row['TP']:continue
        x,y,xx,yy=[round(row[k]) for k in ('x1','y1','x2','y2')]
        cv2.rectangle(canvas,(x,y),(xx,yy),(30,30,235),2,cv2.LINE_AA)
        cv2.putText(canvas,str(row['index']),(x,max(15,y)),0,.5,(30,30,235),1,cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(image.shape[1]-1,80),(20,20,20),-1)
    cv2.putText(canvas,title,(20,55),0,1.1,(240,240,240),2,cv2.LINE_AA)
    return canvas


def save_image(path,image):
    with path.open('xb') as f:f.write(cv2.imencode(path.suffix,image)[1].tobytes())


def fp_contact(image, rows, path):
    selected=sorted([r for r in rows if not r['TP']],key=lambda r:-r['confidence'])[:36]
    canvas=np.full((6*177,6*215,3),235,np.uint8)
    for n,r in enumerate(selected):
        x,y,xx,yy=[round(r[k]) for k in ('x1','y1','x2','y2')]
        x,y=max(0,x-45),max(0,y-45)
        xx,yy=min(image.shape[1],xx+45),min(image.shape[0],yy+45)
        patch=image[y:yy,x:xx]
        factor=min(202/patch.shape[1],131/patch.shape[0])
        view=cv2.resize(patch,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        bx,by=(n%6)*215,(n//6)*177
        canvas[by+41:by+41+view.shape[0],bx+5:bx+5+view.shape[1]]=view
        cv2.putText(canvas,f'FP {r["index"]} p={r["confidence"]:.4f}',(bx+5,by+17),0,.45,(20,20,20),1)
        cv2.putText(canvas,f'({round(r["x1"])},{round(r["y1"])})',(bx+5,by+34),0,.4,(20,20,20),1)
    save_image(path,canvas)
    return [r['index'] for r in selected]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    run=args.run.resolve(strict=True)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(BRANCH/'ultralytics_settings'))
    from ultralytics import YOLO

    checkpoint=run/'train/weights/best.pt'
    before=sha(checkpoint.read_bytes())
    model=YOLO(str(checkpoint))
    out=BRANCH/'false_positive_analysis'/f'analysis_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    print(out,flush=True)
    samples=[r for r in load(run/'samples.json') if r['split'] in ('val','test')]
    rows=[];box_rows=[];ablations=[];categories=[]
    for sample in samples:
        image=cv2.imread(sample['image'])
        folder=out/sample['image_id']
        folder.mkdir()
        for confidence in LEVELS:
            result=model.predict(sample['image'],imgsz=960,device='cpu',conf=confidence,iou=.7,
                                 max_det=1000,agnostic_nms=False,augment=False,verbose=False)[0]
            stats,boxes,gt,used=evaluate(result,sample)
            rows.append(dict(image_id=sample['image_id'],split=sample['split'],confidence=confidence,
                             nms_iou=.7,max_det=1000,**stats))
            box_rows.extend(dict(image_id=sample['image_id'],split=sample['split'],threshold=confidence,**r) for r in boxes)
            title=f'conf {confidence} | det {stats["detections"]} TP {stats["TP"]} FP {stats["FP"]} FN {stats["FN"]}'
            save_image(folder/f'conf_{confidence:.2f}.jpg',visualize(image,boxes,gt,used,title))
            if confidence==.7:
                idx=fp_contact(image,boxes,folder/'high_confidence_fp_contact.jpg')
                categories.extend(dict(image_id=sample['image_id'],detection_index=i,category='UNREVIEWED',
                                       evidence='') for i in idx)
        for nms_iou,max_det in ((.3,1000),(.5,1000),(.7,300)):
            result=model.predict(sample['image'],imgsz=960,device='cpu',conf=.25,iou=nms_iou,max_det=max_det,
                                 agnostic_nms=False,augment=False,verbose=False)[0]
            stats,_,_,_=evaluate(result,sample)
            ablations.append(dict(image_id=sample['image_id'],split=sample['split'],confidence=.25,
                                  nms_iou=nms_iou,max_det=max_det,**stats))
        print(sample['image_id'],[(r['confidence'],r['detections'],r['TP'],r['FP']) for r in rows[-5:]],flush=True)
    aggregates=[]
    for split in ('val','test','all'):
        for confidence in LEVELS:
            group=[r for r in rows if r['confidence']==confidence and (split=='all' or r['split']==split)]
            counts={k:sum(r[k] for r in group) for k in ('detections','TP','FP','FN')}
            aggregates.append(dict(split=split,confidence=confidence,**counts,
                precision=counts['TP']/counts['detections'] if counts['detections'] else 0,
                recall=counts['TP']/(counts['TP']+counts['FN'])))
    table(out/'per_image.csv',rows)
    table(out/'aggregate_metrics.csv',aggregates)
    table(out/'detections.csv',box_rows)
    table(out/'nms_ablation.csv',ablations)
    table(out/'fp_visual_review.csv',categories)
    output(out/'config.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=before,confidences=LEVELS,
        nms_iou=.7,max_det=1000,match_gt_iou=.5,matching='confidence descending, unique GT per TP',
        head_end2end=model.model.model[-1].end2end,
        actual_predictor_args={k:getattr(model.predictor.args,k,None) for k in
                               ('conf','iou','max_det','nms','agnostic_nms','imgsz')},
        note='Actual predictor args reflect the final ablation; primary sweep fixes max_det=1000 and NMS IoU=.7.'))
    assert sha(checkpoint.read_bytes())==before
    for s in samples:
        assert sha(Path(s['original']).read_bytes())==s['original_sha256']
        assert sha(Path(s['annotation']).read_bytes())==s['annotation_sha256']


if __name__=='__main__':
    main()
