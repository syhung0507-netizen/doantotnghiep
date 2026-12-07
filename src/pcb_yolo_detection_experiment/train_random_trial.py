"""Seeded 7/2/1 image split and initial single-class YOLO experiment."""
import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import random
from shutil import copyfile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from prepare import BRANCH, ROOT, load, output, read_bmp, sha, table
from label_boxes import check_image, draft_path, label_text, read_draft

SEED=42
NOTICE=('Chia ngẫu nhiên theo ảnh, cùng PCB có thể nằm ở nhiều tập. Kết quả chỉ kiểm tra quy trình, '
        'chưa chứng minh tổng quát hóa trên PCB mới hoặc thay thế SIFT.')


def prepare_trial():
    pins=load(BRANCH/'pin_mapping.json')['pins']
    ids=[p['pin_id'] for p in pins]
    samples=[]
    for r in sorted(load(BRANCH/'camera_inventory.json')['images'],key=lambda x:x['image_id']):
        boxes,confirmed=read_draft(draft_path(BRANCH,r),r,ids)
        if confirmed:
            check_image(r)
            samples.append((r,boxes,sha(draft_path(BRANCH,r).read_bytes())))
    if len(samples)!=10 or len({r['pixel_sha256'] for r,_,_ in samples})!=10:
        raise ValueError('Cần đúng 10 ảnh đã duyệt khác pixel.')
    random.Random(SEED).shuffle(samples)
    out=BRANCH/'training_trials'/f'random42_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True)
    rows=[]
    for split,start,end in [('train',0,7),('val',7,9),('test',9,10)]:
        for folder in ('images','labels'):(out/'dataset'/folder/split).mkdir(parents=True)
        for r,boxes,digest in samples[start:end]:
            stem=r['image_id']
            dest=out/'dataset/images'/split/f'{stem}.bmp'
            copyfile(r['path'],dest)
            if sha(dest.read_bytes())!=r['file_sha256']:
                raise ValueError('Checksum sao chép không khớp.')
            label=out/'dataset/labels'/split/f'{stem}.txt'
            label.write_text(label_text([boxes[k] for k in ids],(r['width'],r['height'])),encoding='ascii')
            rows.append(dict(image_id=stem,split=split,original=r['path'],image=str(dest),
                original_sha256=r['file_sha256'],annotation=str(draft_path(BRANCH,r)),
                annotation_sha256=digest,label=str(label),label_sha256=sha(label.read_bytes()),boxes=boxes))
    yaml=out/'dataset/data.yaml'
    yaml.write_text(f'path: {json.dumps((out/"dataset").as_posix())}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solder_pin\n',
                    encoding='utf-8')
    output(out/'samples.json',rows)
    table(out/'samples.csv',[{k:v for k,v in r.items() if k!='boxes'} for r in rows])
    output(out/'label_row_order.json',dict(pin_ids=ids))
    output(out/'run_config.json',dict(seed=SEED,split=dict(train=7,val=2,test=1),notice=NOTICE))
    print(out,flush=True)
    return out


def iou_matrix(a,b):
    lo=np.maximum(a[:,None,:2],b[None,:,:2])
    hi=np.minimum(a[:,None,2:],b[None,:,2:])
    intersection=np.prod(np.clip(hi-lo,0,None),axis=2)
    area_a=np.prod(a[:,2:]-a[:,:2],axis=1)
    area_b=np.prod(b[:,2:]-b[:,:2],axis=1)
    return intersection/np.maximum(area_a[:,None]+area_b[None,:]-intersection,1e-9)


def train(out,weights,epochs):
    os.environ.setdefault('YOLO_CONFIG_DIR',str(BRANCH/'ultralytics_settings'))
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(4)
    config=load(out/'run_config.json')
    config.update(model='yolov8n',pretrained=str(weights),pretrained_sha256=sha(weights.read_bytes()),
        epochs=epochs,imgsz=960,batch=2,device='cpu',workers=0,optimizer='AdamW',lr0=.001,
        patience=15,confidence_for_count=.25,nms_iou=.7,
        versions={n:importlib.metadata.version(n) for n in ('ultralytics','torch','torchvision','numpy')})
    output(out/'training_config.json',config)
    model=YOLO(str(weights))
    model.train(data=str(out/'dataset/data.yaml'),project=str(out),name='train',exist_ok=False,
        epochs=epochs,imgsz=960,batch=2,device='cpu',workers=0,seed=SEED,deterministic=True,
        optimizer='AdamW',lr0=.001,patience=15,amp=False,plots=True,cache=False,
        mosaic=.5,close_mosaic=10,fliplr=.5,flipud=.5,degrees=180,translate=.1,scale=.3,
        mixup=0,cutmix=0,save=True)
    checkpoint=out/'train/weights/best.pt'
    best=YOLO(str(checkpoint))
    metrics={}
    for split in ('val','test'):
        val=best.val(data=str(out/'dataset/data.yaml'),split=split,imgsz=960,batch=1,device='cpu',
                     workers=0,conf=.001,iou=.7,project=str(out),name=f'evaluation_{split}',
                     plots=True,verbose=False)
        metrics[split]={k:float(v) for k,v in val.results_dict.items()}
    output(out/'metrics.json',metrics)
    summaries=[]; detections=[]
    pairs=load(BRANCH/'pin_mapping.json')['pairs']
    for sample in load(out/'samples.json'):
        if sample['split']=='train':continue
        result=best.predict(sample['image'],imgsz=960,conf=.25,iou=.7,device='cpu',verbose=False)[0]
        a=result.boxes.xyxy.cpu().numpy()
        scores=result.boxes.conf.cpu().numpy()
        ids=list(sample['boxes'])
        gt=np.array([[x,y,x+w,y+h] for x,y,w,h in sample['boxes'].values()],float)
        known={}
        if len(a):
            costs=iou_matrix(a,gt)
            pi,ti=linear_sum_assignment(1-costs)
            known={ids[j]:int(i) for i,j in zip(pi,ti) if costs[i,j]>=.5}
        covered=sum(all(k in known for k in p['pins']) for p in pairs)
        summaries.append(dict(image_id=sample['image_id'],split=sample['split'],detections=len(a),
            exactly_34=len(a)==34,matched_gt_iou50=len(known),all_34_localized=len(known)==34,
            oracle_pair_coverage=covered,actual_id_accuracy=None,actual_pair_mapping_accuracy=None))
        for i,(box,confidence) in enumerate(zip(a,scores,strict=True)):
            detections.append(dict(image_id=sample['image_id'],detection_index=i,
                x1=float(box[0]),y1=float(box[1]),x2=float(box[2]),y2=float(box[3]),confidence=float(confidence)))
        target=out/'predictions'
        target.mkdir(exist_ok=True)
        result.save(filename=str(target/f'{sample["image_id"]}.jpg'))
    table(out/'per_image_detection.csv',summaries)
    if detections:table(out/'detections.csv',detections)
    checkpoint_hash=sha(checkpoint.read_bytes())
    for r in load(out/'samples.json'):
        assert sha(Path(r['original']).read_bytes())==r['original_sha256']
        assert sha(Path(r['annotation']).read_bytes())==r['annotation_sha256']
    text=['# Huấn luyện thử YOLO solder_pin','',NOTICE,'',
          'YOLOv8n pretrained, seed 42, ảnh 960, batch 2, CPU, AdamW, tối đa '
          f'{epochs} epoch, patience 15. Chọn best.pt theo Validation. Test chỉ đánh giá sau huấn luyện.',
          '', '| Tập | Ảnh | Box |','|---|---:|---:|','| Train | 7 | 238 |','| Validation | 2 | 68 |','| Test | 1 | 34 |',
          '', '| Tập | Precision | Recall | mAP50 | mAP50–95 |','|---|---:|---:|---:|---:|']
    for split,m in metrics.items():
        text.append(f'| {split} | {m["metrics/precision(B)"]:.4f} | {m["metrics/recall(B)"]:.4f} | '
                    f'{m["metrics/mAP50(B)"]:.4f} | {m["metrics/mAP50-95(B)"]:.4f} |')
    for split in ('val','test'):
        rows=[r for r in summaries if r['split']==split]
        text+=['',f'{split}: tại confidence 0,25, {sum(r["exactly_34"] for r in rows)}/{len(rows)} ảnh có đúng '
               f'34 detection. {sum(r["all_34_localized"] for r in rows)}/{len(rows)} ảnh ghép đủ 34 box thật tại IoU ≥0,5.']
    text+=['','Cột oracle_pair_coverage chỉ đo đủ hai box thật của cặp bằng phép ghép với ground truth. '
           'Phép ghép này dùng nhãn Test và không phải thuật toán gán ID chạy thực tế. Chưa có mapper độc lập '
           'được xác minh nên actual_id_accuracy và actual_pair_mapping_accuracy để trống. '
           'Chưa kết luận crop detector tương thích MobileNet từ việc đạt chỉ số YOLO.',
           '',f'Checkpoint [best.pt](train/weights/best.pt), SHA-256 {checkpoint_hash}.',
           '', '[Kết quả theo ảnh](per_image_detection.csv) · [Metrics](metrics.json) · [Cấu hình](training_config.json)']
    text+=['', 'Precision/Recall tổng hợp ở trên lấy từ Ultralytics với confidence đầu vào 0,001, '
           'điểm P/R được báo tại vị trí F1 tốt nhất trên đường cong. Phần đếm box theo ảnh dùng '
           'confidence cố định 0,25 và IoU NMS 0,7. Phép ghép box thật dùng IoU ≥0,5. '
           'Các cách tổng hợp có thể cho Recall khác nhau.']
    (out/'BAO_CAO_HUAN_LUYEN.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(metrics,summaries,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--run',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args()
    out=args.run.resolve(strict=True) if args.run else prepare_trial()
    if not args.prepare_only:
        if not args.weights:parser.error('Cần --weights với pretrained đã tải.')
        train(out,args.weights.resolve(strict=True),args.epochs)


if __name__=='__main__':
    main()
