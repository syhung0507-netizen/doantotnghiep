"""Evaluate a train-only geometric ID mapper without detection-order IDs."""
import csv
from pathlib import Path
import argparse

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from prepare import BRANCH, load, output, table
from train_random_trial import iou_matrix


def centers(boxes):
    a=np.asarray(boxes,float)
    return (a[:,:2]+a[:,2:])/2


def normalize(xy):
    return (xy-np.median(xy,axis=0))/max(np.ptp(xy,axis=0))


def infer_ids(prototype, detections):
    if len(detections)<20:
        return {},dict(status='INSUFFICIENT',reason='Ít hơn 20 detection',candidates=[])
    query=normalize(centers(detections))
    ref=normalize(prototype)
    trials=[]
    for degrees in (0,90,180,270):
        a=np.deg2rad(degrees)
        rotation=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        warped=ref@rotation.T
        M=np.column_stack((rotation,[0.,0.]))
        for _ in range(6):
            distance=np.linalg.norm(warped[:,None]-query[None,:],axis=2)
            pi,di=linear_sum_assignment(distance)
            M,_=cv2.estimateAffinePartial2D(ref[pi].astype(np.float32),query[di].astype(np.float32),
                 method=cv2.RANSAC,ransacReprojThreshold=.06,maxIters=3000,confidence=.999)
            if M is None:break
            warped=ref@M[:,:2].T+M[:,2]
        if M is None:continue
        distance=np.linalg.norm(warped[:,None]-query[None,:],axis=2)
        pi,di=linear_sum_assignment(distance)
        errors=distance[pi,di]
        trials.append(dict(degrees=degrees,score=float(np.mean(errors)),pairs=list(zip(pi.tolist(),di.tolist())),
                           errors=errors.tolist()))
    trials.sort(key=lambda r:r['score'])
    if not trials:
        return {},dict(status='FAIL',candidates=[])
    best=trials[0]
    different=[r for r in trials[1:] if r['pairs']!=best['pairs']]
    gap=different[0]['score']-best['score'] if different else 1.
    if best['score']>.08 or gap<.01:
        return {},dict(status='UNCERTAIN',best_score=best['score'],gap=gap,candidates=trials)
    assignment={di:pi for (pi,di),error in zip(best['pairs'],best['errors']) if error<=.08}
    return assignment,dict(status='PASS',best_score=best['score'],gap=gap,candidates=trials)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    run=args.run.resolve(strict=True)
    samples=load(run/'samples.json')
    template=next(r for r in samples if r['split']=='train')
    ids=load(run/'label_row_order.json')['pin_ids']
    boxes=template['boxes']
    proto=np.array([[x+w/2,y+h/2] for x,y,w,h in (boxes[k] for k in ids)])
    with (run/'detections.csv').open(encoding='utf-8-sig',newline='') as f:
        detections=list(csv.DictReader(f))
    pairs=load(BRANCH/'pin_mapping.json')['pairs']
    report=[];evidence=[]
    for sample in samples:
        if sample['split']=='train':continue
        found=[r for r in detections if r['image_id']==sample['image_id']]
        a=np.array([[float(r[k]) for k in ('x1','y1','x2','y2')] for r in found]).reshape(-1,4)
        mapping,diag=infer_ids(proto,a)
        gt=np.array([[x,y,x+w,y+h] for x,y,w,h in (sample['boxes'][k] for k in ids)])
        oracle={}
        if len(a):
            mat=iou_matrix(a,gt)
            di,gi=linear_sum_assignment(1-mat)
            oracle={int(d):int(g) for d,g in zip(di,gi) if mat[d,g]>=.5}
        correct={ids[g] for d,g in mapping.items() if oracle.get(d)==g}
        pair_count=sum(all(k in correct for k in p['pins']) for p in pairs)
        report.append(dict(image_id=sample['image_id'],split=sample['split'],status=diag['status'],
            detections=len(a),assigned_ids=len(mapping),correct_ids_iou50=len(correct),
            all_34_ids_correct=len(correct)==34,correct_bridge_pairs=pair_count,all_25_pairs_correct=pair_count==25))
        evidence.append(dict(image_id=sample['image_id'],mapping_detection_to_id={str(d):ids[g] for d,g in mapping.items()},
                             diagnostics=diag))
    table(run/'id_mapping_metrics.csv',report)
    output(run/'id_mapping_evidence.json',dict(prototype_train_only=template['image_id'],
        thresholds=dict(min_detections=20,max_normalized_error=.08,min_score_gap=.01),
        note='Prototype từ Train. GT Validation/Test chỉ dùng tính điểm. ID được đánh giá theo nhãn đã lưu.',
        results=evidence))
    with (run/'BAO_CAO_HUAN_LUYEN.md').open('a',encoding='utf-8') as f:
        f.write('\n## Mapper hình học thử nghiệm\n\n'
            'Bổ sung mapper dùng một mẫu Train đã gán 34 ID, xét bốn hướng, tối ưu gán một-một '
            'và similarity transform RANSAC. Detection index chỉ dùng khóa truy vết. '
            'Mapper giữ UNCERTAIN khi hai nghiệm gần tương đương. Ground truth Val/Test chỉ dùng chấm điểm.\n\n'
            '| Ảnh | Tập | Trạng thái | ID đúng / 34 | Cặp đúng / 25 |\n|---|---|---|---:|---:|\n')
        for r in report:
            f.write(f'| {r["image_id"]} | {r["split"]} | {r["status"]} | '
                    f'{r["correct_ids_iou50"]}/34 | {r["correct_bridge_pairs"]}/25 |\n')
        f.write('\nMapper này cần kiểm chứng thêm quy ước ID của box. Sai thứ tự nhãn trong một ảnh '
                'ảnh hưởng điểm gán ID. [CSV mapper](id_mapping_metrics.csv) · [Bằng chứng](id_mapping_evidence.json)\n')
    print(report)


if __name__=='__main__':
    main()
