"""Saved-frame V2 adapter, bound to the archived 7-magenta-candidate run.

Calls the original generator, clean-profile verifier and V2 object filter.
No UNKNOWN, local deformation, Qt, camera or learned scratch detector imports.
"""
import copy
import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig
from pcb_scratch_no_structure_experiment import NoStructureMaskDetector
from pcb_scratch_clean_profile_experiment import ProfileConfig,compare_clean_profile
from pcb_scratch_candidate_filter_v2 import CandidateFilterConfig,filter_candidate
from evaluate_pcb_scratch_clean_profile import result_mask
from evaluate_pcb_scratch_opencv import ROOT,DATASET,read_csv,sha,save_json,save_image
from build_bridge_v2_candidates import mounting_holes

BASE=ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
GENERATOR_RUN=ROOT/'results/scratch_no_structure_20261110_224210_640032_79101ebd'
REFERENCE_RUN=ROOT/'results/offline_full_inspection_20261111_064226_724744_bd2e9ffe'
REFERENCE_CASE=REFERENCE_RUN/'PCB_20261110_175229_453858/scratch_v2'
ALGORITHM_FILES=('pcb_scratch_opencv.py','pcb_scratch_no_structure_experiment.py',
    'pcb_scratch_clean_profile_experiment.py','pcb_scratch_candidate_filter_experiment.py',
    'pcb_scratch_candidate_filter_v2.py')


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def banner(image,title,details):
    # Same banner renderer as test_offline_full_inspection.py, not detection code.
    out=cv2.copyMakeBorder(image,170,0,0,0,cv2.BORDER_CONSTANT,value=(245,245,245))
    cv2.putText(out,title,(25,60),cv2.FONT_HERSHEY_SIMPLEX,1.35,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(out,details,(25,120),cv2.FONT_HERSHEY_SIMPLEX,1.05,(0,0,0),2,cv2.LINE_AA)
    return out


def render(image,detections,original=False):
    view=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    key='polyline_original' if original else 'polyline_canonical'
    for i,item in enumerate(detections,1):
        xy=np.rint(item[key]).astype(np.int32)
        cv2.polylines(view,[xy],False,(255,0,255),8 if original else 3,cv2.LINE_AA)
        pos=tuple(xy[len(xy)//2]);scale=.9 if original else .55
        cv2.putText(view,f'S{i}',pos,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),5 if original else 4,cv2.LINE_AA)
        cv2.putText(view,f'S{i}',pos,cv2.FONT_HERSHEY_SIMPLEX,scale,(255,0,255),2 if original else 1,cv2.LINE_AA)
    return view


class ScratchV2CameraInspector:
    def __init__(self):
        cv2.setNumThreads(4);cv2.setRNGSeed(42)
        self.config=ScratchConfig();self.profile_config=ProfileConfig();self.filter_config=CandidateFilterConfig()
        archived=load(REFERENCE_RUN/'configuration.json');generator=load(GENERATOR_RUN/'config.json')
        if self.config.dictionary()!=archived['scratch_config'] or asdict(self.filter_config)!=archived['candidate_filter']:
            raise ValueError('V2 defaults differ from the archived 7-candidate run; parameters were not changed')
        if json.loads(json.dumps(asdict(self.profile_config)))!=generator['profile_post_filter']:
            raise ValueError('V2 clean-profile configuration differs from the archived run')
        self.source_hashes={}
        for name in ALGORITHM_FILES:
            path=ROOT/'src'/name;digest=sha(path)
            if digest!=sha(REFERENCE_RUN/'code_snapshot'/name):raise ValueError('Archived V2 source differs: '+name)
            self.source_hashes[name]=digest
        byid={r['image_id']:r for r in read_csv(DATASET/'labels.csv')}
        base=load(BASE/'config.json');self.banks=[];self.calibration=[]
        for bank in base['reference_banks']:
            if not bank['accepted']:continue
            ident=bank['reference_id'];row=byid[ident];reference_path=Path(row['source_path'])
            if sha(reference_path)!=row['source_sha256']:raise ValueError('Reference original changed: '+ident)
            reference=cv2.imread(str(reference_path),0);holes,_=mounting_holes(reference)
            detector=NoStructureMaskDetector(reference,holes)
            clean_images=[];sources=[]
            for clean_id in bank['clean_images_used']:
                clean=byid[clean_id];path=Path(clean['source_path'])
                if sha(path)!=clean['source_sha256']:raise ValueError('Clean calibration image changed: '+clean_id)
                aligned,_,_=detector.align(cv2.imread(str(path),0));clean_images.append(aligned)
                sources.append(dict(image_id=clean_id,source_path=str(path),sha256=clean['source_sha256']))
            detector.calibrate(clean_images)
            template_path=BASE/f'clean_median_template_{ident}.png'
            if not np.array_equal(detector.normal_template,cv2.imread(str(template_path),0)):
                raise ValueError('Reconstructed V2 clean template differs; no fallback or threshold relaxation')
            self.banks.append((ident,detector))
            self.calibration.append(dict(reference_id=ident,clean_sources=sources,
                median_template=str(template_path),sha256=sha(template_path),template_pixel_match=True))
        if not self.banks:raise ValueError('No approved V2 reference banks')

    def inspect(self,source_path,output_dir,progress=lambda message:None):
        cv2.setRNGSeed(42)
        source=Path(source_path).resolve(strict=True);folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=False)
        digest=sha(source)
        report=dict(success=False,algorithm='scratch_V2',status='UNCONFIRMED',source_path=str(source),source_sha256=digest,
            reference_run=str(REFERENCE_RUN),algorithm_source_sha256=self.source_hashes,
            parameters=dict(detector=self.config.dictionary(),profile=asdict(self.profile_config),object_filter=asdict(self.filter_config)),
            calibration=self.calibration,candidate_count=None,candidates=[],scratch_verdict=None)
        stage='source'
        try:
            image=cv2.imread(str(source),0)
            if image is None:raise ValueError('Cannot read the saved click-time image')
            report.update(width=int(image.shape[1]),height=int(image.shape[0]))
            stage='alignment';options=[];errors=[]
            progress('V2: căn chỉnh ảnh đã lưu, giữ nguyên ngưỡng SIFT…')
            for ident,detector in self.banks:
                try:
                    alignment=detector.align(image);quality=alignment[2]
                    options.append((quality['inliers'],quality['inlier_fraction'],ident,detector,alignment))
                except ValueError as exc:errors.append(dict(reference_id=ident,error=str(exc)))
            report['alignment_failures']=errors
            if not options:raise ValueError('V2 không căn chỉnh được PCB; không có kết luận về xước.')
            _,_,ident,detector,alignment=max(options,key=lambda row:(row[0],row[1]))
            aligned,H,registration=alignment
            report.update(reference_id=ident,homography=H.tolist(),registration=registration,
                alignment_policy='highest validated inlier count then fraction; original reference-bank policy')
            stage='V2';progress('V2: sinh ứng viên → profile PCB sạch → bộ lọc đối tượng V2…')
            raw=detector.detect(image,alignment=alignment);kept=[];decisions=[]
            try:
                holes,_=mounting_holes(image);holes=cv2.perspectiveTransform(holes[None],H)[0]
            except ValueError as exc:
                holes=np.float32([[1e6,1e6]]);report['hole_filter_error']=str(exc)
            # This is the same orchestration/order as the archived offline V2:
            # original implementations perform all numerical detection/filtering.
            for item in raw['detections']:
                profile=compare_clean_profile(raw['aligned'],detector.normal_template,item,
                    raw['noise_sigma_original'],detector.template_noise)
                record=dict(candidate_id=item['candidate_id'],profile=profile)
                if not profile['remove_as_clean_structure']:
                    decision=filter_candidate(raw['aligned'],detector.normal_template,holes,item,
                        raw['noise_sigma_original'],detector.template_noise)
                    record['object_filter_v2']=decision
                    if not decision['remove']:kept.append(copy.deepcopy(item))
                decisions.append(record)
            rows=[]
            for i,item in enumerate(kept,1):
                points=np.asarray(item['polyline_original'])
                if not np.isfinite(points).all():raise ValueError('Nonfinite V2 camera coordinates')
                rows.append(dict(id=f'S{i}',candidate_id=item['candidate_id'],status='UNCONFIRMED',
                    bbox_original_xyxy=np.r_[points.min(axis=0),points.max(axis=0)].tolist(),
                    polyline_original=item['polyline_original'],width_pcb_px=float(item['width_px'])))
            stage='output';title=f'V2: {len(kept)} SCRATCH CANDIDATES - UNCONFIRMED'
            marked=banner(render(aligned,kept),title,source.name)
            original=banner(render(image,kept,original=True),title,source.name)
            save_image(folder/'overlay.png',marked)
            save_image(folder/'scratch_only_original.png',original)
            save_image(folder/'pcb_aligned.png',aligned)
            save_image(folder/'candidate_mask.png',result_mask(kept)*255)
            save_json(folder/'decisions.json',decisions)
            save_json(folder/'raw_candidates.json',raw['candidates'])
            fields=['id','candidate_id','status','bbox_original_xyxy','polyline_original','width_pcb_px']
            with (folder/'candidates.csv').open('x',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            if sha(source)!=digest:raise ValueError('Saved source image changed during V2 processing')
            report.update(success=True,status='UNCONFIRMED',candidate_count=len(rows),candidates=rows,detections=kept,
                raw_generator_count=len(raw['detections']),noise_sigma_original=raw['noise_sigma_original'],
                clean_template_noise_sigma=detector.template_noise,source_unchanged=True,stage='complete')
            save_json(folder/'report.json',report)
            return dict(report=report,preview_image=marked,output_dir=str(folder))
        except Exception as exc:
            report.update(success=False,status='NO_VERDICT',candidate_count=None,candidates=[],error=str(exc),stage=stage)
            if not (folder/'report.json').exists():save_json(folder/'report.json',report)
            raise


def inspect_scratch_safely(inspector,source,folder,progress=lambda message:None,initialization_error=None):
    try:
        if inspector is None:raise RuntimeError(initialization_error or 'V2 chưa sẵn sàng.')
        return inspector.inspect(source,folder,progress)
    except Exception as exc:
        report=dict(success=False,algorithm='scratch_V2',status='NO_VERDICT',source_path=str(source),
            candidate_count=None,candidates=[],error=str(exc),scratch_verdict=None)
        try:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'report.json').exists():report=load(folder/'report.json')
            else:save_json(folder/'report.json',report)
        except Exception:pass
        return dict(report=report,preview_image=None,output_dir=str(folder))
