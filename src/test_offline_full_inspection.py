"""Offline orchestration only: round-3 bridge inference and existing scratch branches.

No camera, Qt, training, threshold changes or writes to existing artifacts.
"""
import argparse
import copy
import hashlib
import json
import shutil
import sys
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pcb_mobilenet_inspection import PcbMobileNetInspector, InspectionError
from mobilenet_bridge_inference import MobileNetBridgePredictor, CHECKPOINT
from pcb_scratch_no_structure_experiment import NoStructureMaskDetector
from pcb_scratch_clean_profile_experiment import compare_clean_profile
from pcb_scratch_candidate_filter_v2 import filter_candidate, CandidateFilterConfig
from pcb_scratch_trace_reference_multitone import (
    TraceReferenceConfig, analyze_trace_reference, detect_trace_anomaly_lines)
from build_bridge_v2_candidates import mounting_holes
from evaluate_pcb_scratch_clean_profile import result_mask
from evaluate_pcb_scratch_opencv import (
    ROOT, DATASET, read_csv, sha, save_json, save_image, evaluate_localization)


NAMES=('PCB_20261110_112520_309150.bmp','PCB_20261110_175229_453858.bmp')
BASE=ROOT/'results/scratch_opencv_20261110_190947_230142_cf731f00'
MASTER=ROOT/'results/scratch_opencv_experiment_20261110_183003_096446_daf95ca1/protected_inputs.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def banner(image,title,details):
    out=cv2.copyMakeBorder(image,170,0,0,0,cv2.BORDER_CONSTANT,value=(245,245,245))
    cv2.putText(out,title,(25,60),cv2.FONT_HERSHEY_SIMPLEX,1.35,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(out,details,(25,120),cv2.FONT_HERSHEY_SIMPLEX,1.05,(0,0,0),2,cv2.LINE_AA)
    return out


def bridge_overlay(original,inspector,bridge):
    view=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR)
    if not bridge['success']:return view
    inverse=np.linalg.inv(np.asarray(bridge['registration']['source_to_reference_homography']))
    labels={r['roi_id']:r['label'] for r in bridge['predictions']}
    for roi in inspector.rois:
        xy=cv2.perspectiveTransform(np.float32(roi['polygon_xy'])[None],inverse)[0]
        label=labels[roi['id']];color=(0,210,0) if label=='OK' else (0,0,255)
        cv2.polylines(view,[np.rint(xy).astype(np.int32)],True,color,7,cv2.LINE_AA)
        point=np.mean(xy,axis=0).astype(int);position=(max(0,int(point[0])-55),int(point[1])+(-35 if roi['number']%2 else 50))
        text=f'{roi["number"]}:{label}'
        cv2.putText(view,text,position,cv2.FONT_HERSHEY_SIMPLEX,.9,(0,0,0),6,cv2.LINE_AA)
        cv2.putText(view,text,position,cv2.FONT_HERSHEY_SIMPLEX,.9,color,2,cv2.LINE_AA)
    return view


def scratch_overlay(view,detections):
    view=view.copy()
    for index,item in enumerate(detections,1):
        xy=np.rint(item['polyline_original']).astype(np.int32)
        cv2.polylines(view,[xy],False,(255,0,255),8,cv2.LINE_AA)
        pos=tuple(xy[len(xy)//2])
        cv2.putText(view,f'S{index}',pos,cv2.FONT_HERSHEY_SIMPLEX,.9,(0,0,0),5,cv2.LINE_AA)
        cv2.putText(view,f'S{index}',pos,cv2.FONT_HERSHEY_SIMPLEX,.9,(255,0,255),2,cv2.LINE_AA)
    return view


def main():
    # Existing inspection callbacks contain Vietnamese; Windows redirected
    # streams may default to a legacy code page. Logging must not abort inference.
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    args=parser.parse_args();cv2.setNumThreads(4);cv2.setRNGSeed(42)
    manifest=read_csv(DATASET/'labels.csv');byid={r['image_id']:r for r in manifest}
    selected=[]
    for name in NAMES:
        matches=list((ROOT/'results/mobilenet_camera_inspection').rglob(name))
        if len(matches)!=1:raise ValueError(f'Expected one exact original BMP: {name}; found {matches}')
        source=matches[0].resolve(strict=True)
        entries=[r for r in manifest if Path(r['source_path']).resolve()==source]
        if len(entries)!=1:raise ValueError('Camera source not uniquely verified by dataset manifest')
        row=entries[0];original=cv2.imread(str(source),0)
        if source.suffix.lower()!='.bmp' or original is None or original.shape!=(3648,5472):
            raise ValueError('Not an original 5472x3648 BMP')
        pixel=hashlib.sha256(original.tobytes()).hexdigest()
        if sha(source)!=row['source_sha256'] or pixel!=row['decoded_pixel_sha256']:
            raise ValueError('Input bytes/pixels differ from verified camera original')
        selected.append((row,source,original))
    master=load(MASTER)
    changed=[p for p,v in master.items() if not Path(p).is_file() or sha(Path(p))!=v]
    if changed:raise ValueError(f'Protected artifacts differ before execution: {changed}')
    protected={Path(p):v for p,v in master.items()}
    # Preserve all current source modules too, including this orchestration.
    protected.update({p:sha(p) for p in (ROOT/'src').glob('*.py')})
    protected[args.checkpoint.resolve()]=sha(args.checkpoint.resolve())
    out=ROOT/'results'/f'offline_full_inspection_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(exist_ok=False);(out/'code_snapshot').mkdir()
    for p in (ROOT/'src').glob('*.py'):shutil.copy2(p,out/'code_snapshot'/p.name)
    print('OUTPUT',out,flush=True)
    predictor=MobileNetBridgePredictor(args.checkpoint)
    inspector=PcbMobileNetInspector(predictor=predictor)
    config=load(BASE/'config.json');base_rows={r['image_id']:r for r in read_csv(BASE/'per_image.csv')}
    trace_config=TraceReferenceConfig()
    save_json(out/'configuration.json',dict(checkpoint=predictor.metadata,roi_file=str(inspector.roi_file),
        roi_sha256=inspector.roi_sha,scratch_v2='no structure generator + clean profile + object filter V2',
        trace_branch='pcb_scratch_trace_reference_multitone',trace_config=asdict(trace_config),
        scratch_config=config['detector'],candidate_filter=asdict(CandidateFilterConfig()),
        alignment_policy='fresh existing SIFT alignment shared by scratch V2 and trace; bridge uses original four-hole+SIFT verification',
        no_camera=True,no_gui=True,no_training=True,all_algorithms_unchanged=True,
        scratch_decision='CANDIDATES_ONLY_NO_AUTOMATIC_DEFECT_VERDICT'))
    annotations={e['image_id']:e for e in load(DATASET/'annotations/annotations.json')['images']}
    banks={};results=[]
    for row,source,original in selected:
        ident=row['image_id'];folder=out/source.stem;folder.mkdir()
        print('INPUT',source,flush=True)
        bridge_dir=folder/'bridge_round3';bridge_dir.mkdir()
        try:
            inspector.inspect(source,bridge_dir,progress=lambda msg:print('BRIDGE',ident,msg,flush=True))
        except InspectionError:
            print('BRIDGE FAILED: see report.json',flush=True)
        bridge=load(bridge_dir/'report.json')
        base_view=bridge_overlay(original,inspector,bridge)
        bridge_text=(f'ROI {bridge["executed_roi_count"]}/43 OK={bridge["counts"]["OK"]} BRIDGE={bridge["counts"]["BRIDGE"]}'
                     if bridge['success'] else 'BRIDGE INSPECTION FAILED - NO VERDICT')
        save_image(folder/'bridge_original_overlay.png',banner(base_view,source.name,bridge_text))
        summary=dict(filename=source.name,source_path=str(source),image_id=ident,width=5472,height=3648,
            input_sha256=sha(source),decoded_pixel_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
            bridge=dict(success=bridge['success'],executed_roi_count=bridge['executed_roi_count'],counts=bridge['counts'],
                        predicted_bridge_roi_ids=[p['roi_id'] for p in bridge['predictions'] if p['label']=='BRIDGE'],
                        error=bridge.get('error')),scratch={},scratch_defect_verdict=None)
        panels=[banner(base_view,source.name,bridge_text)]
        try:
            refid=base_rows[ident]['reference_id']
            if refid not in banks:
                reference=cv2.imread(byid[refid]['source_path'],0);holes,_=mounting_holes(reference)
                detector=NoStructureMaskDetector(reference,holes)
                bank=next(b for b in config['reference_banks'] if b['reference_id']==refid)
                clean_images=[]
                for clean_id in bank['clean_images_used']:
                    print('CALIBRATION',clean_id,flush=True)
                    clean_images.append(detector.align(cv2.imread(byid[clean_id]['source_path'],0))[0])
                detector.calibrate(clean_images)
                saved=cv2.imread(str(BASE/f'clean_median_template_{refid}.png'),0)
                if not np.array_equal(detector.normal_template,saved):
                    raise ValueError('Recomputed clean template differs; stop rather than change calibration')
                banks[refid]=detector
            detector=banks[refid];alignment=detector.align(original)
            aligned,H,registration=alignment
            save_json(folder/'scratch_registration.json',dict(reference_id=refid,homography=H.tolist(),
                registration=registration,method='existing fresh SIFT; unchanged gates'))
        except Exception as exc:
            save_json(folder/'scratch_alignment_error.json',dict(error=str(exc),traceback=traceback.format_exc(),no_verdict=True))
            for name in ['V2','TRACE_REFERENCE']:
                summary['scratch'][name]=dict(status='UNPROCESSABLE_ALIGNMENT',error=str(exc),candidates=None,verdict=None)
                panels.append(banner(base_view,name+' ALIGNMENT FAILED','NO SCRATCH VERDICT'))
            alignment=None
        if alignment is not None:
            for name in ['V2','TRACE_REFERENCE']:
                branch=folder/('scratch_v2' if name=='V2' else 'scratch_trace_reference');branch.mkdir()
                try:
                    if name=='V2':
                        raw=detector.detect(original,alignment=alignment)
                        kept=[];decisions=[]
                        try:holes,_=mounting_holes(original);holes=cv2.perspectiveTransform(holes[None],H)[0]
                        except ValueError:holes=np.float32([[1e6,1e6]])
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
                        result=dict(homography=H,accepted_mask=result_mask(kept),detections=kept)
                        save_json(branch/'decisions.json',decisions)
                        save_json(branch/'raw_candidates.json',raw['candidates'])
                        save_image(branch/'candidate_mask.png',result['accepted_mask']*255)
                        branch_image=raw['aligned']
                    else:
                        htrace=np.diag([trace_config.analysis_scale,trace_config.analysis_scale,1.])@H
                        size=round(1536*trace_config.analysis_scale)
                        branch_image=cv2.warpPerspective(original,htrace,(size,size),borderValue=255)
                        model=analyze_trace_reference(branch_image,trace_config)
                        roi=np.zeros(branch_image.shape,bool);border=round(60*trace_config.analysis_scale);roi[border:-border,border:-border]=True
                        result=detect_trace_anomaly_lines(model['score'],model['noise'],htrace,roi,trace_config)
                        save_json(branch/'raw_candidates.json',result['candidates'])
                        save_image(branch/'candidate_mask.png',result['accepted_mask']*255)
                        save_image(branch/'trace_hypotheses.png',model['trace_surfaces'].astype(np.uint8)*255)
                        save_image(branch/'reliable_reference_context.png',model['context'].astype(np.uint8)*255)
                        save_image(branch/'anomaly_score.png',np.clip(model['score'],0,255).astype(np.uint8))
                        save_json(branch/'model.json',dict(reference_context_fraction=model['reference_context_fraction'],
                            noise=model['noise'],threshold=result['threshold'],no_clean_photo_subtraction=True))
                    evaluation=evaluate_localization(result,annotations[ident],original.shape,12.)
                    report=dict(status='CANDIDATES_ONLY',candidate_count=len(result['detections']),
                        detections=result['detections'],homography=result['homography'].tolist(),
                        source_path=str(source),annotation_evaluation=evaluation,scratch_defect_verdict=None)
                    save_json(branch/'report.json',report)
                    save_image(branch/'aligned.png',branch_image)
                    marked=scratch_overlay(base_view,result['detections'])
                    title=f'{name}: {len(result["detections"])} SCRATCH CANDIDATES - UNCONFIRMED'
                    image=banner(marked,title,bridge_text+' | bridge: green/red; scratch candidates: magenta')
                    save_image(folder/f'combined_{name.lower()}_original.png',image)
                    save_image(branch/'scratch_only_original.png',banner(scratch_overlay(cv2.cvtColor(original,cv2.COLOR_GRAY2BGR),result['detections']),title,source.name))
                    panels.append(image)
                    summary['scratch'][name]=dict(status='CANDIDATES_ONLY',candidates=len(result['detections']),
                        gt_polylines=evaluation['gt_polylines'],gt_lines_covered=evaluation['detected_gt_polylines'],
                        gt_line_coverages=evaluation['gt_line_coverages'],verdict=None)
                    print(name,ident,'CANDIDATES',len(result['detections']),flush=True)
                except Exception as exc:
                    save_json(branch/'error.json',dict(error=str(exc),traceback=traceback.format_exc(),no_verdict=True))
                    summary['scratch'][name]=dict(status='UNPROCESSABLE',error=str(exc),candidates=None,verdict=None)
                    panels.append(banner(base_view,name+' FAILED','NO SCRATCH VERDICT'))
        save_image(folder/'overview.png',np.hstack([cv2.resize(p,(1200,round(p.shape[0]*1200/p.shape[1]))) for p in panels]))
        save_json(folder/'summary.json',summary);results.append(summary)
    changed=[str(p) for p,v in protected.items() if not p.is_file() or sha(p)!=v]
    save_json(out/'integrity_check.json',dict(files_checked=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected artifact changed')
    save_json(out/'summary.json',dict(images=results,checkpoint=predictor.metadata,
        no_camera=True,no_gui=True,protected_files_checked=len(protected),changed=[]))
    rows=[]
    for r in results:
        b=r['bridge'];v=r['scratch']['V2'];t=r['scratch']['TRACE_REFERENCE']
        rows.append(f'| {r["filename"]} | {b["executed_roi_count"]}/43 | {b["counts"]} | {v["candidates"]} ({v["status"]}) | {t["candidates"]} ({t["status"]}) |')
    text='# Kiểm tra offline cầu hàn và xước trên đúng hai BMP\n\n'
    text+=f'Checkpoint: `{predictor.checkpoint_path}`. SHA-256: `{predictor.metadata["sha256"]}`. Nạp một lần, preprocessing và argmax của predictor đang dùng được giữ nguyên.\n\n'
    text+='| Ảnh | ROI đã kiểm tra | MobileNet dự đoán | Ứng viên xước V2 | Ứng viên tham chiếu đường mạch |\n|---|---:|---|---|---|\n'+'\n'.join(rows)+'\n\n'
    for r in results:
        text+=f'## {r["filename"]}\n\nNguồn: `{r["source_path"]}`. BMP gốc {r["width"]}×{r["height"]}; byte và checksum pixel khớp manifest camera.\n\n'
        text+=f'ROI mô hình dự đoán BRIDGE: {", ".join(r["bridge"]["predicted_bridge_roi_ids"]) or "không có"}. Đây là dự đoán mô hình, không phải nhãn vật lý được xác nhận.\n\n'
        for name in ['V2','TRACE_REFERENCE']:
            s=r['scratch'][name]
            if 'gt_polylines' in s:
                text+=f'- {name}: {s["candidates"]} ứng viên; {s["gt_lines_covered"]}/{s["gt_polylines"]} polyline annotation được phủ ≥50% trong dung sai12 pixel camera gốc.\n'
        stem=Path(r['filename']).stem
        text+=f'\nẢnh tổng hợp: `{stem}/overview.png`; ảnh gốc phủ kết quả riêng: `{stem}/combined_v2_original.png`, `{stem}/combined_trace_reference_original.png`; CSV xác suất 43 ROI trong `{stem}/bridge_round3/predictions.csv`.\n\n'
    text+='## Phạm vi và bảo toàn\n\nV2 được chạy lại đầy đủ: bộ sinh không structure mask → profile nền sạch → bộ lọc đối tượng V2. Hiệu chuẩn lại đúng ngân hàng ảnh sạch cũ, kiểm tra template pixel khớp; không thay ngưỡng. Nhánh tham chiếu đường mạch hiện tại là multitone, dùng chính ảnh kiểm tra, không trừ ảnh PCB sạch. Hai nhánh dùng chung SIFT chạy mới, giữ các điều kiện xác nhận. MobileNet dùng cơ chế bốn lỗ và xác nhận SIFT riêng của chương trình hiện tại. Không lấy dự đoán cũ làm kết quả lần chạy này.\n\n'
    text+=f'Kiểm tra SHA-256 sau chạy: {len(protected)} file bảo vệ không thay đổi. Không mở GUI, không kết nối camera, không sửa dữ liệu/checkpoint/thuật toán. Chỉ tạo script điều phối và thư mục kết quả mới. Các đoạn màu tím là ứng viên nghi ngờ xước; không tự kết luận SCRATCH hoặc NO_SCRATCH.\n\n'
    text+='Chạy lại từ thư mục project: `python src/test_offline_full_inspection.py` (tạo thư mục kết quả mới).\n'
    with (out/'BAO_CAO_KIEM_TRA_OFFLINE.md').open('x',encoding='utf-8') as f:f.write(text)
    print(json.dumps(dict(output=str(out),results=results),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
