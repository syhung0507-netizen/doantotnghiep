"""Render saved out-of-fold predictions on exact camera originals; no inference."""
import argparse
import json
import shutil
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import ROOT,DATA,read_csv,save_json,write_csv,stamp
from render_validation import header
from train_group_kfold import sha

DEFAULT_RUN=ROOT/'results/pcb_insufficient_solder_new_board_v1/group_kfold_3pcb_20261124_164226_706063_2cf29e52'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=DEFAULT_RUN);args=p.parse_args()
    run=args.run.resolve();config=json.loads((run/'run_config.json').read_text(encoding='utf-8'));data=Path(config['data'])
    records={r['sample_id']:r for r in read_csv(data/'samples.csv')};preds=read_csv(run/'out_of_fold_predictions.csv')
    if len(preds)!=224 or len({r['sample_id'] for r in preds})!=224 or set(records)!={r['sample_id'] for r in preds}:raise ValueError('OOF coverage mismatch.')
    grouped=defaultdict(list);manifests={}
    for pred in preds:
        row=records[pred['sample_id']]
        if row['label']!=pred['true_label'] or row['physical_group_alias']!=pred['test_pcb']:raise ValueError('Wrong prediction label/PCB mapping.')
        grouped[pred['source_path']].append((row,pred))
    out=run/('visualizations_'+stamp());out.mkdir(exist_ok=False);summaries=[]
    for source,items in sorted(grouped.items()):
        alias=items[0][1]['test_pcb'];batch=items[0][0]['origin_batch']
        if batch not in manifests:manifests[batch]=json.loads((DATA/'additional_candidates'/batch/'manifest.json').read_text(encoding='utf-8'))
        report=next(r for r in manifests[batch]['source_reports'] if r['source_path']==source)
        if sha(source)!=report['source_sha256']:raise ValueError('Original source checksum mismatch.')
        polygons={r['id']:np.asarray(r['polygon_xy']) for r in report['projected_rois']}
        folder=out/('PCB_'+alias)/Path(source).stem;folder.mkdir(parents=True)
        image=cv2.imread(source,cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Cannot read original source.')
        overlay=image.copy();wrong=[];tiles=[];fn=fp=0
        for row,pred in sorted(items,key=lambda pair:pair[0]['roi_id']):
            roi=row['roi_id'];poly=np.rint(polygons[roi]).astype(np.int32)
            color=(0,180,0) if pred['predicted_label']=='OK' else (0,0,240)
            cv2.polylines(overlay,[poly],True,color,4)
            cv2.putText(overlay,roi[-3:],tuple(poly[0]-[0,5]),0,.85,color,2,cv2.LINE_AA)
            mismatch=pred['predicted_label']!=pred['true_label']
            if mismatch:
                center=np.rint(poly.mean(axis=0)).astype(int);radius=round(np.linalg.norm(poly.max(axis=0)-poly.min(axis=0))*.62)
                cv2.circle(overlay,tuple(center),radius,(0,220,255),5)
                wrong.append(pred);fn+=pred['true_label']=='INSUFFICIENT_SOLDER';fp+=pred['true_label']=='OK'
            crop=cv2.imread(row['crop_path']);scale=min(230/crop.shape[1],145/crop.shape[0]);small=cv2.resize(crop,None,fx=scale,fy=scale)
            tile=np.full((242,260,3),25,np.uint8);tile[88:88+small.shape[0],10:10+small.shape[1]]=small
            true='OK' if pred['true_label']=='OK' else 'INSUFFICIENT';prediction='OK' if pred['predicted_label']=='OK' else 'INSUFFICIENT'
            texts=[roi+(' MISMATCH' if mismatch else ''),'True: '+true,'Pred: '+prediction+f' P(IS)={float(pred["probability_insufficient_solder"]):.3f}']
            for i,text in enumerate(texts):cv2.putText(tile,text,(6,20+i*24),0,.47,(0,220,255) if mismatch else color,1,cv2.LINE_AA)
            if mismatch:cv2.rectangle(tile,(1,1),(258,240),(0,220,255),3)
            tiles.append(tile)
        if len(items)!=32:raise ValueError('Each source must have 32 ROI.')
        counts=Counter(p['predicted_label'] for _,p in items)
        cv2.imwrite(str(folder/'overlay_full_resolution.jpg'),overlay)
        coords=np.concatenate([polygons[r['roi_id']] for r,_ in items]);a=np.maximum(0,coords.min(axis=0).astype(int)-230)
        b=np.minimum(np.array(image.shape[1::-1]),np.ceil(coords.max(axis=0)).astype(int)+230)
        board=overlay[a[1]:b[1],a[0]:b[0]];board=cv2.resize(board,(900,round(board.shape[0]*900/board.shape[1])))
        preview=header(board,[f'PCB {alias} - '+Path(source).name,'GROUPKFOLD HELD-OUT PCB - NOT AN EXTERNAL TEST DATASET',
            f'Predicted OK: {counts["OK"]} | INSUFFICIENT: {counts["INSUFFICIENT_SOLDER"]} | Correct: {32-len(wrong)}/32',
            f'Missed insufficient: {fn} | False alarm on OK: {fp}',
            'Green=predicted OK | Red=predicted INSUFFICIENT | Yellow ring=mismatch'])
        preview_path=folder/'overlay_preview.jpg';cv2.imwrite(str(preview_path),preview)
        sheet=cv2.vconcat([cv2.hconcat(tiles[i:i+4]) for i in range(0,len(tiles),4)])
        cv2.imwrite(str(folder/'contact_sheet.jpg'),header(sheet,[f'PCB {alias}: saved out-of-fold predictions','True=manual label | Pred=model prediction | Yellow=mismatch']))
        summaries.append(dict(pcb=alias,source_path=source,correct=32-len(wrong),total=32,
            predicted_ok=counts['OK'],predicted_insufficient=counts['INSUFFICIENT_SOLDER'],missed_insufficient=fn,false_alarm_on_ok=fp,
            overlay_preview=str(preview_path.resolve()),contact_sheet=str((folder/'contact_sheet.jpg').resolve())))
    representatives=[]
    for alias in 'ABC':
        # Earliest chronological filename per PCB, never selected by prediction quality.
        representative=min((s for s in summaries if s['pcb']==alias),key=lambda r:Path(r['source_path']).name)
        target=out/f'PCB_{alias}.jpg';shutil.copyfile(representative['overlay_preview'],target)
        representatives.append(dict(representative,representative_image=str(target.resolve())))
    write_csv(out/'per_image_summary.csv',summaries)
    save_json(out/'visualization_report.json',dict(run=str(run),source_images=7,crops=224,inference_repeated=False,
        representative_rule='Earliest camera image per PCB, not best/worst prediction.',representatives=representatives,
        images=summaries,evaluation_notice='GroupKFold on the three existing physical PCB; not external independent testing.'))
    print('OUTPUT',out.resolve());print('REPRESENTATIVES',json.dumps(representatives))


if __name__=='__main__':main()
