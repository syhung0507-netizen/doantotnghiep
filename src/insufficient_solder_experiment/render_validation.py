"""Visualize stored Validation predictions only; no inference or training."""
import argparse
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import ROOT,read_csv,save_json,stamp

DEFAULT_RUN=ROOT/'results/pcb_insufficient_solder_new_board_v1/mobilenet_v3_small_only96_20261123_154408_579780_0d30e435'


def header(image,lines):
    width=image.shape[1];banner=np.full((len(lines)*29+15,width,3),245,np.uint8)
    for i,text in enumerate(lines):cv2.putText(banner,text,(12,27+i*29),0,.57,(20,20,20),1,cv2.LINE_AA)
    return np.vstack([banner,image])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,default=DEFAULT_RUN);args=parser.parse_args()
    run=args.run.resolve();config=json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    data=Path(config['dataset']);manifest=json.loads((Path(config['dataset_config']['source_batch'])/'manifest.json').read_text(encoding='utf-8'))
    records={r['sample_id']:r for r in read_csv(data/'validation.csv')}
    predictions=read_csv(run/'validation_predictions.csv')
    if {r['sample_id'] for r in predictions}!=set(records) or len(predictions)!=len(records):raise ValueError('Prediction/Validation IDs mismatch.')
    groups=defaultdict(list)
    for p in predictions:
        record=records[p['sample_id']]
        if record['label']!=p['true_label']:raise ValueError('Saved prediction truth does not match Validation snapshot.')
        groups[record['source_path']].append((record,p))
    out=run/('visualizations_'+stamp());out.mkdir(exist_ok=False)
    summaries=[]
    for source,items in groups.items():
        original=cv2.imread(source,cv2.IMREAD_COLOR)
        if original is None:raise ValueError('Cannot read exact original source.')
        report=next(r for r in manifest['source_reports'] if r['source_path']==source)
        if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=report['source_sha256']:raise ValueError('Source checksum mismatch.')
        polygons={r['id']:np.array(r['polygon_xy']) for r in report['projected_rois']}
        folder=out/Path(source).stem;folder.mkdir();overlay=original.copy();tiles=[];wrong=[]
        for record,pred in sorted(items,key=lambda pair:pair[0]['roi_id']):
            roi=record['roi_id'];predicted=pred['predicted_label'];truth=pred['true_label'];prob=float(pred['probability_insufficient_solder'])
            color=(0,180,0) if predicted=='OK' else (0,0,240)
            poly=np.rint(polygons[roi]).astype(np.int32);cv2.polylines(overlay,[poly],True,color,4)
            cv2.putText(overlay,roi[-3:],tuple(poly[0]-[0,6]),0,.85,color,2,cv2.LINE_AA)
            mismatch=predicted!=truth
            if mismatch:
                center=np.rint(poly.mean(axis=0)).astype(int);radius=round(np.linalg.norm(poly.max(axis=0)-poly.min(axis=0))*.62)
                cv2.circle(overlay,tuple(center),radius,(0,220,255),5)
                wrong.append(dict(roi_id=roi,true_label=truth,predicted_label=predicted,probability_insufficient_solder=prob))
            crop=cv2.imread(record['crop_path']);scale=min(230/crop.shape[1],150/crop.shape[0]);small=cv2.resize(crop,None,fx=scale,fy=scale)
            tile=np.full((242,260,3),25,np.uint8);tile[85:85+small.shape[0],10:10+small.shape[1]]=small
            lines=[roi+('  MISMATCH' if mismatch else ''),'True: '+('OK' if truth=='OK' else 'INSUFFICIENT'),
                   'Pred: '+('OK' if predicted=='OK' else 'INSUFFICIENT')+f'  P(IS)={prob:.3f}']
            for i,text in enumerate(lines):cv2.putText(tile,text,(8,20+24*i),0,.48,(0,220,255) if mismatch else color,1,cv2.LINE_AA)
            if mismatch:
                cv2.rectangle(tile,(1,1),(258,240),(0,220,255),3)
                cv2.imwrite(str(folder/(roi+'_missed_crop.jpg')),header(cv2.resize(crop,(600,round(crop.shape[0]*600/crop.shape[1]))),
                    [roi+' - MISSED INSUFFICIENT SOLDER','True: INSUFFICIENT_SOLDER | Predicted: OK',f'P(INSUFFICIENT_SOLDER) = {prob:.4f}']))
            tiles.append(tile)
        counts=Counter(p['predicted_label'] for _,p in items)
        cv2.imwrite(str(folder/'overlay_full_resolution.jpg'),overlay)
        coords=np.concatenate([polygons[r['roi_id']] for r,_ in items]);a=np.maximum(0,np.floor(coords.min(axis=0)).astype(int)-230)
        b=np.minimum(np.array(original.shape[1::-1]),np.ceil(coords.max(axis=0)).astype(int)+230)
        board=overlay[a[1]:b[1],a[0]:b[0]];board=cv2.resize(board,(1000,round(board.shape[0]*1000/board.shape[1])))
        preview=header(board,[Path(source).name,'VALIDATION ONLY - used for checkpoint selection; no independent Test',
            f'Predicted OK: {counts["OK"]} | Predicted INSUFFICIENT: {counts["INSUFFICIENT_SOLDER"]} | Correct: {len(items)-len(wrong)}/{len(items)}',
            'Green=predicted OK | Red=predicted INSUFFICIENT | Yellow ring=mismatch'])
        cv2.imwrite(str(folder/'validation_overlay_preview.jpg'),preview)
        sheet=cv2.vconcat([cv2.hconcat(tiles[i:i+4]) for i in range(0,len(tiles),4)])
        cv2.imwrite(str(folder/'validation_contact_sheet.jpg'),header(sheet,['Validation crops: true label vs stored model prediction','P(IS) = probability of INSUFFICIENT_SOLDER; yellow = mismatch']))
        summaries.append(dict(source_path=source,roi_count=len(items),predicted_counts=dict(counts),misclassified=wrong,output_folder=str(folder)))
    save_json(out/'visualization_report.json',dict(run=str(run),checkpoint=str(run/'best_model.pt'),
        predictions_source=str(run/'validation_predictions.csv'),inference_repeated=False,training_executed=False,
        evaluation_split='Validation, not independent Test',reports=summaries))
    print('OUTPUT',out);print(json.dumps(summaries))


if __name__=='__main__':main()
