"""Saved-frame adapter for the unchanged local UNKNOWN/deformation experiment.

No SDK/Qt imports. Fresh existing SIFT registration for every source, using
the frozen reference banks and gates; never a filename-to-cached-H lookup.
"""
import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pcb_scratch_local_unknown_deformation import ContinuityConfig,build_local_reference,detect_trace_interruptions
from pcb_scratch_opencv import ScratchDetector,ScratchConfig
from inspect_scratch_local_unknown_deformation import project_pads,describe_candidates
from evaluate_pcb_scratch_trace_continuity_unknown import BASE
from evaluate_pcb_scratch_opencv import ROOT,DATASET,read_csv,sha,save_json,save_image
from build_bridge_v2_candidates import mounting_holes


def render_scratch_overlay(aligned,design,detections):
    marked=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
    track=(design['material']>0)&(~design['unknown'])
    marked[track]=(marked[track]*.85+np.array([0,150,0])*.15).astype(np.uint8)
    unknown=design['unknown']
    marked[unknown]=(marked[unknown]*.65+np.array([0,140,255])*.35).astype(np.uint8)
    for i,item in enumerate(detections,1):
        xy=np.rint(item['polyline_canonical']).astype(np.int32)
        cv2.polylines(marked,[xy],False,(255,0,255),3,cv2.LINE_AA)
        pos=tuple(xy[len(xy)//2])
        cv2.putText(marked,f'S{i}',pos,cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(marked,f'S{i}',pos,cv2.FONT_HERSHEY_SIMPLEX,.55,(255,0,255),1,cv2.LINE_AA)
    return marked


class ScratchCameraInspector:
    def __init__(self):
        cv2.setNumThreads(4)
        self.config=ContinuityConfig()
        self.pads,self.pad_metadata=project_pads()
        byid={r['image_id']:r for r in read_csv(DATASET/'labels.csv')}
        config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
        self.banks=[]
        for bank in config['reference_banks']:
            if not bank['accepted']:continue
            ident=bank['reference_id'];row=byid[ident];path=Path(row['source_path'])
            if sha(path)!=row['source_sha256']:raise ValueError('Scratch reference camera image changed: '+ident)
            reference=cv2.imread(str(path),0)
            if reference is None:raise ValueError('Cannot read scratch reference '+str(path))
            holes,_=mounting_holes(reference)
            aligner=ScratchDetector(reference,holes)
            template_path=BASE/f'clean_median_template_{ident}.png'
            template=cv2.imread(str(template_path),0)
            if template is None or template.shape!=(1536,1536):raise ValueError('Invalid scratch clean template')
            self.banks.append((ident,aligner,template,str(template_path),sha(template_path)))
        if not self.banks:raise ValueError('No approved scratch reference bank')

    def inspect(self,source_path,output_dir,progress=lambda message:None):
        source=Path(source_path).resolve(strict=True);folder=Path(output_dir)
        folder.mkdir(parents=True,exist_ok=False)
        source_sha=sha(source)
        report=dict(success=False,source_path=str(source),source_sha256=source_sha,
            algorithm='scratch_local_unknown_deformation',parameters=asdict(self.config),
            alignment_parameters=ScratchConfig().dictionary(),candidate_count=None,candidates=[],
            scratch_verdict=None,unknown_verdict=None)
        stage='source'
        try:
            image=cv2.imread(str(source),0)
            if image is None:raise ValueError('Cannot read the saved click-time frame')
            report.update(width=int(image.shape[1]),height=int(image.shape[0]))
            stage='alignment';options=[];failures=[]
            progress('Xước: căn chỉnh ảnh đã lưu bằng SIFT…')
            for ident,aligner,template,path,digest in self.banks:
                try:
                    alignment=aligner.align(image);quality=alignment[2]
                    options.append((quality['inliers'],quality['inlier_fraction'],ident,template,path,digest,alignment))
                except ValueError as exc:failures.append(dict(reference_id=ident,error=str(exc)))
            report['alignment_failures']=failures
            if not options:raise ValueError('Không căn chỉnh được nhánh xước; không có kết luận về xước.')
            _,_,ident,template,path,digest,alignment=max(options,key=lambda item:(item[0],item[1]))
            aligned,H,registration=alignment
            report.update(reference_id=ident,reference_template=path,reference_sha256=digest,
                homography=H.tolist(),registration=registration,
                reference_selection='highest validated inlier count then fraction; unchanged existing policy')
            stage='scratch'
            progress('Xước: dựng đường mạch, UNKNOWN và tìm ứng viên chưa xác nhận…')
            design=build_local_reference(template,aligned,self.pads,self.config)
            result=detect_trace_interruptions(aligned,H,design,self.config)
            if result['accepted_mask'][design['unknown']].any():raise ValueError('Scratch candidate entered UNKNOWN')
            rows=describe_candidates(result,design)
            for row in rows:
                points=np.asarray(row['polyline_original'])
                if (not np.isfinite(points).all() or np.any(points<0) or
                    np.any(points[:,0]>=image.shape[1]) or np.any(points[:,1]>=image.shape[0])):
                    raise ValueError('Scratch candidate outside original camera coordinates')
            stage='output';marked=render_scratch_overlay(aligned,design,result['detections'])
            save_image(folder/'overlay.png',marked)
            save_image(folder/'pcb_aligned.png',aligned)
            save_image(folder/'unknown_mask.png',design['unknown'].astype(np.uint8)*255)
            save_image(folder/'track_mask.png',design['material']*255)
            save_image(folder/'candidate_mask.png',result['accepted_mask']*255)
            inverse=np.linalg.inv(H)
            original_unknown=cv2.warpPerspective(design['unknown'].astype(np.uint8),inverse,image.shape[::-1],flags=cv2.INTER_NEAREST)>0
            original_marked=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
            original_marked[original_unknown]=(original_marked[original_unknown]*.65+np.array([0,140,255])*.35).astype(np.uint8)
            for i,item in enumerate(result['detections'],1):
                xy=np.rint(item['polyline_original']).astype(np.int32)
                cv2.polylines(original_marked,[xy],False,(255,0,255),7,cv2.LINE_AA)
                cv2.putText(original_marked,f'S{i}',tuple(xy[len(xy)//2]),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,255),2)
            save_image(folder/'overlay_original.png',original_marked)
            fields=['id','parent_id','length_pcb_px','width_pcb_px','length_width_ratio','median_crossing_angle_deg',
                'median_ridge_contrast','two_sided_ridge_fraction','median_two_sided_contrast','bbox_original_xyxy','polyline_original']
            with (folder/'candidates.csv').open('x',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            save_json(folder/'decisions.json',result['decisions'])
            save_json(folder/'unknown_metadata.json',dict(**design['metadata'],projection=self.pad_metadata))
            if sha(source)!=source_sha:raise ValueError('Saved source changed during inspection')
            report.update(success=True,candidate_count=len(rows),candidates=rows,
                coordinate_system='original camera pixels; bbox [x0,y0,x1,y1]',unknown_prediction_pixels=0,
                source_unchanged=True,source_original_kept_at=str(source),stage='complete')
            save_json(folder/'report.json',report)
            return dict(report=report,preview_image=marked,output_dir=str(folder))
        except Exception as exc:
            report.update(success=False,candidate_count=None,candidates=[],error=str(exc),stage=stage)
            if not (folder/'report.json').exists():save_json(folder/'report.json',report)
            raise


def inspect_scratch_safely(inspector,source,folder,progress=lambda message:None,initialization_error=None):
    """Keep all scratch errors out of the bridge worker's failure path."""
    try:
        if inspector is None:raise RuntimeError(initialization_error or 'Nhánh xước chưa sẵn sàng.')
        return inspector.inspect(source,folder,progress)
    except Exception as exc:
        report=dict(success=False,source_path=str(source),candidate_count=None,candidates=[],
            error=str(exc),scratch_verdict=None,unknown_verdict=None)
        try:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'report.json').exists():report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
            else:save_json(folder/'report.json',report)
        except Exception:pass
        return dict(report=report,preview_image=None,output_dir=str(folder))
