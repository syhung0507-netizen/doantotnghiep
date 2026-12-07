"""Offline 32-ROI insufficient-solder predictions, independent of camera/bridge."""
import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from prepare_dataset import ROOT,CLASSES,save_json,stamp
from train import Crops
sys.path.insert(0,str(ROOT/'src'))
from pcb_bridge_hole_alignment import mounting_holes
from insufficient_solder_new_data import load,sha,projected_rois
from prepare_insufficient_solder_additional import features

CHECKPOINT=ROOT/'results/pcb_insufficient_solder_new_board_v1/mobilenet_v3_small_20261122_134120_120686_208908fb/best_model.pt'
CONFIG=ROOT/'datasets/pcb_insufficient_solder_new_board_v1/roi_configs/roi_config_20261118_012022_813415_79e7c931/rois.json'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('names',nargs='+');args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(4)
    checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    if checkpoint['class_to_idx']!=CLASSES:raise ValueError('Wrong class mapping.')
    model=mobilenet_v3_small(weights=None);model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    config=load(CONFIG);reference=cv2.imread(config['reference_path'],0)
    if sha(config['reference_path'])!=config['reference_sha256']:raise ValueError('Reference checksum mismatch.')
    ref_holes,_=mounting_holes(reference)
    out=ROOT/'results/pcb_insufficient_solder_new_board_v1'/('offline_'+stamp());out.mkdir(parents=True,exist_ok=False)
    reports=[]
    for name in args.names:
        found=list((ROOT/'results/mobilenet_camera_inspection').rglob(name))
        if len(found)!=1:raise ValueError(f'Expected one exact camera original {name}, found {len(found)}.')
        source=found[0].resolve();before=sha(source);folder=out/source.stem;folder.mkdir()
        report=dict(source_path=str(source),source_sha256=before,success=False,
            ground_truth_available=False,roi_positions_operator_confirmed=False)
        reports.append(report)
        try:
            original=cv2.imread(str(source),cv2.IMREAD_UNCHANGED)
            if original is None:raise ValueError('Unreadable original.')
            gray=original if original.ndim==2 else cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
            holes,evidence=mounting_holes(gray)
            H=cv2.getPerspectiveTransform(np.float32(ref_holes),np.float32(holes))
            projected=projected_rois(config,H,original.shape[1::-1])
            feature_check=features(reference,gray,config,H)
            (folder/'crops').mkdir();records=[]
            for r in config['rois']:
                x,y,w,h=[r[k] for k in ('x','y','width','height')]
                T=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])@np.linalg.inv(H)
                valid=cv2.warpPerspective(np.full(gray.shape,255,np.uint8),T,(w,h),flags=cv2.INTER_NEAREST)
                if not np.all(valid==255):raise ValueError('Missing source pixels in '+r['id'])
                crop=cv2.warpPerspective(original,T,(w,h),flags=cv2.INTER_LINEAR)
                if not cv2.imwrite(str(folder/'crops'/(r['id']+'.png')),crop):raise IOError('Crop save failed.')
                # class_index is an unused Dataset placeholder; no ground truth is inferred or saved.
                records.append(dict(relative_crop_path='crops/'+r['id']+'.png',class_index=0))
            dataset=Crops(folder,records,False)
            with torch.inference_mode():
                probs=torch.cat([model(torch.stack([dataset[j][0] for j in range(i,min(i+16,len(dataset)))])).softmax(1)
                                 for i in range(0,len(dataset),16)]).numpy()
            predictions=[];overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR);tiles=[]
            for i,(r,q,prob) in enumerate(zip(config['rois'],projected,probs)):
                idx=int(np.argmax(prob));label=list(CLASSES)[idx];color=(0,180,0) if idx==0 else (0,0,255)
                poly=np.rint(q['polygon_xy']).astype(np.int32)
                cv2.polylines(overlay,[poly],True,color,4)
                cv2.putText(overlay,str(i+1),tuple(poly[0]-[0,5]),0,1.,color,3,cv2.LINE_AA)
                predictions.append(dict(roi_id=r['id'],predicted_label=label,probability_ok=float(prob[0]),
                    probability_insufficient_solder=float(prob[1]),source_polygon_xy=q['polygon_xy']))
                tile=np.full((210,240,3),25,np.uint8);crop=cv2.imread(str(folder/records[i]['relative_crop_path']))
                scale=min(210/crop.shape[1],140/crop.shape[0]);small=cv2.resize(crop,None,fx=scale,fy=scale)
                tile[48:48+small.shape[0],10:10+small.shape[1]]=small
                cv2.putText(tile,r['id']+' '+('OK' if idx==0 else 'INSUFFICIENT'),(8,19),0,.48,color,1)
                cv2.putText(tile,f'P(INSUFF)={prob[1]:.3f}',(8,39),0,.5,(245,245,245),1);tiles.append(tile)
            counts=dict(Counter(r['predicted_label'] for r in predictions))
            cv2.imwrite(str(folder/'overlay_full.jpg'),overlay)
            poly=np.concatenate([np.array(q['polygon_xy']) for q in projected]);a=np.maximum(0,np.floor(poly.min(axis=0)).astype(int)-220)
            b=np.minimum(np.array(gray.shape[::-1]),np.ceil(poly.max(axis=0)).astype(int)+220)
            board=overlay[a[1]:b[1],a[0]:b[0]];board=cv2.resize(board,(800,round(board.shape[0]*800/board.shape[1])))
            header=np.full((94,800,3),245,np.uint8)
            for text,y in [(source.name,25),(f'OK: {counts.get("OK",0)} | INSUFFICIENT: {counts.get("INSUFFICIENT_SOLDER",0)} | 32 ROI',52),('MODEL PREDICTIONS ONLY - ROI POSITIONS NEED VISUAL REVIEW',80)]:
                cv2.putText(header,text,(12,y),0,.53,(20,20,20),1,cv2.LINE_AA)
            cv2.imwrite(str(folder/'preview.png'),np.vstack([header,board]))
            cv2.imwrite(str(folder/'contact_sheet.jpg'),cv2.vconcat([cv2.hconcat(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
            with (folder/'predictions.csv').open('x',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
            report.update(success=True,executed_roi_count=32,counts={k:counts.get(k,0) for k in CLASSES},
                feature_diagnostics=feature_check,source_holes_xy=holes.tolist(),hole_evidence=evidence,
                H_reference_to_source=H.tolist(),predictions=predictions,output_folder=str(folder.resolve()),
                warning='Model Test recall was 31.25%; predictions are not confirmed physical solder labels. No classification accuracy can be computed without manual labels.')
        except (ValueError,OSError,cv2.error) as e:report['error']=str(e)
        assert sha(source)==before
        save_json(folder/'report.json',report)
        print(source.name,report.get('counts'),report.get('error',''),flush=True)
    save_json(out/'summary.json',dict(checkpoint=str(CHECKPOINT),checkpoint_sha256=sha(CHECKPOINT),
        roi_config=str(CONFIG),roi_config_sha256=sha(CONFIG),class_to_idx=CLASSES,
        preprocessing=checkpoint['run_config']['preprocessing'],decision='argmax softmax, no threshold changes',
        reports=reports,training_executed=False,original_files_modified=False))
    print('OUTPUT',out.resolve(),flush=True)


if __name__=='__main__':main()
