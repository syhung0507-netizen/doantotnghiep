"""Offline comparison: verified holes + all-43 geometry versus saved production.

python src/evaluate_bridge_roi_geometry_experiment.py --output <new-results-folder>
"""
import argparse,csv,hashlib,json
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from pcb_bridge_roi_geometry_experiment import ROIGeometryExperiment
from mobilenet_bridge_inference import MobileNetBridgePredictor

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CASES=ROOT/'results/bridge_hole_fix_20261117_164951_912765_43350b11/cases.json'


def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def write_csv(path,rows):
    if rows:
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cases',type=Path,default=DEFAULT_CASES)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(4);experiment=ROIGeometryExperiment()
    dump(out/'configuration.json',dict(config=asdict(experiment.config),roi_file=str(experiment.base.roi_file),
        reference=str(experiment.base.reference_path),reference_sha256=hashlib.sha256(experiment.base.reference_path.read_bytes()).hexdigest(),
        roi_sha256=experiment.base.roi_sha,source_sha256=hashlib.sha256((ROOT/'src/pcb_bridge_roi_geometry_experiment.py').read_bytes()).hexdigest(),
        use_sift_as_gate=False,warp_policy='one global H from four verified anchors; no local ROI shifts applied'))
    predictor=None;results=[];roi_rows=[]
    for case in json.loads(args.cases.read_text(encoding='utf-8')):
        source=Path(case['source']);folder=out/source.stem;folder.mkdir()
        image=cv2.imread(str(source),0)
        old_report=Path(case['report'])
        if not old_report.is_absolute():old_report=ROOT/old_report
        old=json.loads(old_report.read_text(encoding='utf-8'))
        report,aligned=experiment.inspect_geometry(image)
        report.update(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      production_success=old['success'],production_sift=old.get('alignment_verification'),
                      production_executed_rois=old.get('executed_roi_count'),predictions=[],model_executed=False)
        if aligned is not None:
            cv2.imwrite(str(folder/'pcb_aligned.png'),aligned)
            cv2.imwrite(str(folder/'overlay_43_roi.jpg'),cv2.resize(experiment.overlay(aligned,report),(1200,1200)))
            reference=cv2.cvtColor(experiment.reference,cv2.COLOR_GRAY2BGR)
            for roi in experiment.rois:
                cv2.polylines(reference,[np.rint(roi['polygon_xy']).astype(np.int32)],True,(255,200,0),2)
            cv2.putText(reference,'REFERENCE: 43 fixed polygons (cyan)',(20,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,200,0),2)
            cv2.imwrite(str(folder/'reference_roi_comparison.jpg'),cv2.hconcat([
                cv2.resize(reference,(900,900)),cv2.resize(experiment.overlay(aligned,report),(900,900))]))
        if report['mobilenet_allowed']:
            # Lazy real checkpoint; no model execution before the all-43 gate.
            if predictor is None:predictor=MobileNetBridgePredictor()
            predictions=experiment.predict_if_verified(report,aligned,predictor)
            if len(predictions)!=43:raise ValueError('Expected 43 model outputs')
            report.update(model_executed=True,model=predictor.metadata,
                          predictions=[dict(p,roi_id=r['id']) for p,r in zip(predictions,experiment.rois)],
                          counts={label:sum(p['label']==label for p in predictions) for label in ('OK','BRIDGE')})
        dump(folder/'report.json',report)
        flat=[]
        for row in report['roi_results']:
            anchor=row['anchors'];entry=dict(roi_id=row['roi_id'],passed=row['passed'],reasons=';'.join(row['reasons']),
                max_shift_px=row['max_shift_px'],endpoint_disagreement_px=row['endpoint_disagreement_px'],
                min_clearance_px=row['minimum_pad_clearance_px'],coverage=row['valid_fraction'],
                endpoint1_correlation=anchor[0].get('correlation'),endpoint2_correlation=anchor[1].get('correlation'),
                endpoint1_cycle=anchor[0].get('cycle_error_px'),endpoint2_cycle=anchor[1].get('cycle_error_px'))
            flat.append(entry);roi_rows.append(dict(source=source.name,**entry))
        write_csv(folder/'roi_geometry.csv',flat)
        results.append(dict(source=source.name,production_allowed=old['success'],
                            same_holes_sift_allowed=bool(report.get('diagnostic_sift',{}).get('passed')),
                            verified_holes=bool(report.get('registration',{}).get('all_four_centers_verified')),
                            verified_rois=report['verified_roi_count'],new_allowed=report['mobilenet_allowed'],
                            model_executed=report['model_executed'],stage=report['stage']))
        print(source.name,'old',old['success'],'geometry',report['verified_roi_count'],'/43','allow',report['mobilenet_allowed'],flush=True)
    # Positive/negative localizer controls are NOT camera cases or dataset samples.
    controls={}
    for label,image in [('identity_reference',experiment.reference),
                        ('shifted_reference_40px',cv2.warpAffine(experiment.reference,np.float32([[1,0,40],[0,1,0]]),experiment.reference.shape[::-1],borderValue=255))]:
        valid=np.full(image.shape,255,np.uint8)
        from build_ok_v2_aligned_crops import gradient
        g=gradient(image);checks=[experiment.check_roi(image,valid,g,r) for r in experiment.rois]
        controls[label]=dict(verified=sum(r['passed'] for r in checks),checks=checks,
                             localizer_only=True,not_a_four_hole_validation_or_camera_case=True)
    dump(out/'localizer_controls.json',controls)
    assert controls['identity_reference']['verified']==43
    assert controls['shifted_reference_40px']['verified']<43
    dump(out/'summary.json',dict(cases=results,total=len(results),
         production_success=sum(r['production_allowed'] for r in results),
         same_verified_holes_sift_success=sum(r['same_holes_sift_allowed'] for r in results),
         new_geometry_success=sum(r['new_allowed'] for r in results),
         actual_mobilenet_executions=sum(r['model_executed'] for r in results)))
    write_csv(out/'comparison.csv',results);write_csv(out/'all_roi_geometry.csv',roi_rows)
    print('OUTPUT',out)


if __name__=='__main__':main()
