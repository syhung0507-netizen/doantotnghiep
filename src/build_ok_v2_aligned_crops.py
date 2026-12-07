"""Offline alignment and quality screening; never assigns OK/BRIDGE labels."""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROI_FILE = ROOT/'datasets/pcb_pairs_v2/annotations/whole_board_20261030_111020_471332_0c4af20a/pair_rois.json'
NAMES = ['PCB_20261030_112412_269545.bmp', 'PCB_20261030_112457_750205.bmp',
         'PCB_20261030_112831_202181.bmp', 'PCB_20261030_112929_596871.bmp']
THRESHOLDS = dict(local_shift_px=12, local_gradient_correlation=.35,
    min_projected_pad_envelope_clearance_px=0,
    normalized_focus_ratio=.50, focus_reliability_min_ref_variance=30,
    dark_median_ratio=.60, dark_p90=100,
    clipped_fraction=.025, clipped_fraction_increase=.015,
    bright_fraction=.12, bright_fraction_increase=.07,
    coverage=.999)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image


def save(path, image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    with path.open('xb') as stream:
        stream.write(data.tobytes())


def json_write(path, report):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


def gradient(image):
    image = cv2.GaussianBlur(image, (5,5), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(image,cv2.CV_32F,1,0),
                         cv2.Sobel(image,cv2.CV_32F,0,1))


def features(image, target_width):
    scale = target_width/image.shape[1]
    small = cv2.resize(image, (target_width,round(image.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    small = cv2.createCLAHE(2,(8,8)).apply(small)
    keypoints, desc = cv2.SIFT_create(nfeatures=7000).detectAndCompute(small,None)
    return keypoints, desc, scale


def align(image, reference, ref_features):
    kr, dr, sr = ref_features
    ks, ds, ss = features(image,1800)
    if ds is None or dr is None:
        raise ValueError('No image features')
    pairs = cv2.BFMatcher().knnMatch(ds,dr,k=2)
    good = [m for m,n in pairs if m.distance < .72*n.distance]
    unique={}
    for match in sorted(good,key=lambda m:m.distance):
        unique.setdefault(match.trainIdx,match)
    matches=list(unique.values())
    if len(matches)<40:
        raise ValueError('Too few distinct feature matches')
    source=np.float32([ks[m.queryIdx].pt for m in matches])/ss
    destination=np.float32([kr[m.trainIdx].pt for m in matches])/sr
    cv2.setRNGSeed(42)
    homography,mask=cv2.findHomography(source,destination,cv2.RANSAC,5,maxIters=10000,confidence=.999)
    if homography is None:
        raise ValueError('Homography failed')
    selected=mask.ravel().astype(bool)
    error=np.linalg.norm(cv2.perspectiveTransform(source[None],homography)[0]-destination,axis=1)
    hull_area=cv2.contourArea(cv2.convexHull(destination[selected]))
    coverage=float(hull_area/(reference.shape[0]*reference.shape[1]))
    # A board region covering one quarter of the image provides a global
    # estimate; the 32 independent local pad checks decide crop usability.
    if selected.sum()<60 or selected.mean()<.25 or coverage<.25:
        raise ValueError(f'Insufficient support: {selected.sum()} inliers, ratio {selected.mean():.3f}, coverage {coverage:.3f}')
    h,w=reference.shape
    warped=cv2.warpPerspective(image,homography,(w,h),flags=cv2.INTER_LINEAR,borderValue=255)
    valid=cv2.warpPerspective(np.full(image.shape,255,np.uint8),homography,(w,h),
                              flags=cv2.INTER_NEAREST,borderValue=0)
    return warped,valid,dict(method='SIFT + unique Lowe-ratio matches + RANSAC homography',
        source_to_reference_homography=homography.tolist(),matches=len(matches),
        inliers=int(selected.sum()),inlier_ratio=float(selected.mean()),
        feature_hull_coverage=coverage,median_inlier_error_px=float(np.median(error[selected])),
        p95_inlier_error_px=float(np.percentile(error[selected],95))),source[selected],destination[selected]


def pad_alignment(reference, aligned, pads):
    ref_grad, aligned_grad=gradient(reference),gradient(aligned)
    records={}
    for pad in pads:
        x,y=np.rint(pad['center_xy']).astype(int)
        radius=pad['radius_px']+8
        search=20
        template=ref_grad[y-radius:y+radius+1,x-radius:x+radius+1]
        area=aligned_grad[y-radius-search:y+radius+search+1,x-radius-search:x+radius+search+1]
        scores=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,location=cv2.minMaxLoc(scores)
        dx,dy=location[0]-search,location[1]-search
        records[pad['id']]=dict(dx_px=dx,dy_px=dy,shift_px=float(np.hypot(dx,dy)),
                                gradient_correlation=float(score))
    return records


def refine_registration(image, reference, aligned, valid, registration, pads):
    """Refine one global homography using PCB texture, excluding solder domes."""
    factor=.5
    size=(round(reference.shape[1]*factor),round(reference.shape[0]*factor))
    def preprocess(array):
        small=cv2.resize(array,size,interpolation=cv2.INTER_AREA)
        small=cv2.createCLAHE(2,(8,8)).apply(small)
        return cv2.GaussianBlur(small,(5,5),0).astype(np.float32)/255
    mask=np.full(reference.shape,255,np.uint8)
    mask[:80]=mask[-80:]=0
    mask[:,:80]=mask[:,-80:]=0
    for pad in pads:
        x,y=np.rint(pad['center_xy']).astype(int)
        cv2.circle(mask,(int(x),int(y)),pad['radius_px']+35,0,-1)
    try:
        score,warp=cv2.findTransformECC(preprocess(reference),preprocess(aligned),
            np.eye(3,dtype=np.float32),cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-5),
            cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST),5)
        scale=np.diag([size[0]/reference.shape[1],size[1]/reference.shape[0],1.])
        correction=np.linalg.inv(scale)@np.linalg.inv(warp)@scale
        homography=correction@np.array(registration['source_to_reference_homography'])
        h,w=reference.shape
        candidate=cv2.warpPerspective(image,homography,(w,h),flags=cv2.INTER_LINEAR,borderValue=255)
        before=pad_alignment(reference,aligned,pads)
        after=pad_alignment(reference,candidate,pads)
        before_median=float(np.median([p['shift_px'] for p in before.values()]))
        after_median=float(np.median([p['shift_px'] for p in after.values()]))
        accepted=after_median<before_median and max(p['shift_px'] for p in after.values())<=max(p['shift_px'] for p in before.values())+4
        registration['ecc_refinement']=dict(accepted=accepted,correlation=float(score),
            median_pad_shift_before_px=before_median,median_pad_shift_after_px=after_median,
            excluded_solder_domes=True)
        if accepted:
            registration['initial_homography']=registration['source_to_reference_homography']
            registration['source_to_reference_homography']=homography.tolist()
            valid=cv2.warpPerspective(np.full(image.shape,255,np.uint8),homography,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
            aligned=candidate
    except cv2.error as exc:
        registration['ecc_refinement']=dict(accepted=False,error=str(exc))
    return aligned,valid,registration


def metrics(crop):
    normalized=(crop.astype(np.float32)-float(crop.mean()))/max(float(crop.std()),10)*40
    return dict(median=float(np.median(crop)),p90=float(np.percentile(crop,90)),
        p95=float(np.percentile(crop,95)),clipped_fraction=float(np.mean(crop>=245)),
        bright_fraction=float(np.mean(crop>=225)),
        normalized_laplacian_variance=float(cv2.Laplacian(normalized,cv2.CV_32F).var()))


def crop_with_roi(image,roi,nearest=False):
    size=roi['crop_size']
    return cv2.warpAffine(image,np.array(roi['source_to_crop_affine']),
        (size['width'],size['height']), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def evaluate(current,baseline,alignment,valid_fraction,roi):
    flags=[]
    shift=max(p['shift_px'] for p in alignment)
    correlation=min(p['gradient_correlation'] for p in alignment)
    # Judge the actual saved crop, not a universal displacement tolerance:
    # narrow 2px-context ROIs must fail earlier than roomy connector ROIs.
    affine=np.asarray(roi['source_to_crop_affine'])
    clearances=[]
    for center,radius,check in zip(roi['pad_centers_xy'],roi['pad_envelope_radii_px'],alignment):
        predicted=np.array(center)+[check['dx_px'],check['dy_px']]
        x,y=affine@np.r_[predicted,1]
        size=roi['crop_size']
        clearances.append(float(min(x,y,size['width']-1-x,size['height']-1-y)-radius))
    clearance=min(clearances)
    if (shift>THRESHOLDS['local_shift_px'] or correlation<THRESHOLDS['local_gradient_correlation'] or
        clearance<THRESHOLDS['min_projected_pad_envelope_clearance_px']):
        flags.append('misalignment')
    if valid_fraction<THRESHOLDS['coverage']:
        flags.append('incomplete_coverage')
    focus_ratio=current['normalized_laplacian_variance']/max(baseline['normalized_laplacian_variance'],1e-6)
    if baseline['normalized_laplacian_variance']>=THRESHOLDS['focus_reliability_min_ref_variance'] and focus_ratio<THRESHOLDS['normalized_focus_ratio']:
        flags.append('blur')
    if current['median']<baseline['median']*THRESHOLDS['dark_median_ratio'] and current['p90']<THRESHOLDS['dark_p90']:
        flags.append('underexposure')
    if ((current['clipped_fraction']>THRESHOLDS['clipped_fraction'] and
         current['clipped_fraction']-baseline['clipped_fraction']>THRESHOLDS['clipped_fraction_increase']) or
        (current['bright_fraction']>THRESHOLDS['bright_fraction'] and
         current['bright_fraction']-baseline['bright_fraction']>THRESHOLDS['bright_fraction_increase'])):
        flags.append('strong_reflection')
    return flags,dict(max_pad_shift_px=shift,min_pad_gradient_correlation=correlation,
                      min_projected_pad_envelope_clearance_px=clearance,
                      normalized_focus_ratio=focus_ratio,valid_pixel_fraction=valid_fraction)


def contact_sheets(folder, entries):
    tiles=[]
    for entry,crop in entries:
        flagged=bool(entry['flags'])
        color=(0,100,230) if flagged else (50,150,50)
        tile=np.full((235,440,3),240,np.uint8)
        cv2.rectangle(tile,(1,1),(438,233),color,3)
        cv2.putText(tile,entry['id'],(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        status=', '.join(entry['flags']) if flagged else 'PASS SCREEN / unlabeled'
        # Long flag combinations get two short lines.
        for line,text in enumerate([status[i:i+48] for i in range(0,len(status),48)][:2]):
            cv2.putText(tile,text,(10,46+line*17),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1)
        scale=min(420/crop.shape[1],155/crop.shape[0],1)
        small=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)),interpolation=cv2.INTER_AREA)
        h,w=small.shape
        tile[75:75+h,(440-w)//2:(440-w)//2+w]=cv2.cvtColor(small,cv2.COLOR_GRAY2BGR)
        tiles.append(tile)
    while len(tiles)%4:
        tiles.append(np.full((235,440,3),240,np.uint8))
    save(folder/'contact_sheet.png',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    for page,start in enumerate(range(0,len(tiles),16),1):
        page_tiles=tiles[start:start+16]
        save(folder/f'contact_sheet_{page:02}.png',np.vstack([
            np.hstack(page_tiles[i:i+4]) for i in range(0,len(page_tiles),4)]))


def main():
    roi_hash=sha(ROI_FILE)
    document=json.loads(ROI_FILE.read_text(encoding='utf-8'))
    rois=document['rois']
    assert len(rois)==43
    reference_path=ROOT/document['source_image']
    reference_hash=sha(reference_path)
    assert reference_hash==document['source_sha256']
    reference=read(reference_path)
    ref_features=features(reference,1400)
    baselines={r['id']:metrics(crop_with_roi(reference,r)) for r in rois}
    run=f'ok_alignment_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    ann_root=ROOT/'datasets/pcb_pairs_v2/annotations'/run
    crop_root=ROOT/'datasets/pcb_pairs_v2/crops/unlabeled'/run
    ann_root.mkdir(parents=True,exist_ok=False)
    crop_root.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for name in NAMES:
        matches=list((ROOT/'datasets/pcb_pairs_v2/reference').rglob(name))
        if len(matches)!=1:
            raise ValueError(f'Expected exactly one source image: {name}')
        source=matches[0]
        source_hash=sha(source)
        folder=ann_root/source.stem
        crops=crop_root/source.stem
        folder.mkdir(exist_ok=False)
        crops.mkdir(exist_ok=False)
        try:
            original=read(source)
            aligned,valid,registration,src_points,dst_points=align(original,reference,ref_features)
            aligned,valid,registration=refine_registration(original,reference,aligned,valid,registration,document['pads'])
        except (ValueError,cv2.error) as exc:
            summary=dict(source=str(source.relative_to(ROOT)),alignment_success=False,error=str(exc),
                         pass_screen_count=0,review_count=43,crop_count=0)
            summaries.append(summary)
            json_write(folder/'quality_report.json',summary)
            print(json.dumps(summary),flush=True)
            continue
        save(folder/'pcb_aligned.png',aligned)
        save(folder/'alignment_valid_mask.png',valid)
        pad_checks=pad_alignment(reference,aligned,document['pads'])
        overlay=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
        entries=[]
        for roi in rois:
            crop=crop_with_roi(aligned,roi)
            crop_path=crops/f'{roi["id"]}.png'
            save(crop_path,crop)
            current=metrics(crop)
            validity=crop_with_roi(valid,roi,True)
            flags,quality=evaluate(current,baselines[roi['id']],
                [pad_checks[p] for p in roi['pad_ids']],float(np.mean(validity==255)),roi)
            entry=dict(id=roi['id'],pad_ids=roi['pad_ids'],crop_path=str(crop_path.relative_to(ROOT)),
                flags=flags,quality_status='needs_review' if flags else 'pass_automatic_screen',
                human_review_status='pending',label=None,metrics=current,
                reference_metrics=baselines[roi['id']],comparison=quality)
            entries.append((entry,crop))
            polygon=np.rint(roi['polygon_xy']).astype(np.int32)
            color=(0,90,255) if flags else (40,210,40)
            cv2.polylines(overlay,[polygon],True,color,2,cv2.LINE_AA)
            center=np.rint(roi['center_xy']).astype(int)
            cv2.putText(overlay,str(roi['number']),tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
        contact_sheets(folder,entries)
        save(folder/'roi_quality_overlay.png',overlay)
        # Registration visual check independent of the ROI contact sheets.
        edge_view=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
        edge_view[cv2.Canny(reference,40,100)>0]=(0,255,0)
        save(folder/'reference_edges_on_aligned.png',cv2.resize(edge_view,(1234,1234),interpolation=cv2.INTER_AREA))
        records=[entry for entry,_ in entries]
        counts={flag:sum(flag in r['flags'] for r in records) for flag in
                ['misalignment','incomplete_coverage','blur','underexposure','strong_reflection']}
        review=sum(bool(r['flags']) for r in records)
        summary=dict(source=str(source.relative_to(ROOT)),source_sha256=source_hash,
            alignment_success=True,crop_count=43,pass_screen_count=43-review,review_count=review,
            reason_counts=counts,contact_sheet=str((folder/'contact_sheet.png').relative_to(ROOT)),
            quality_report=str((folder/'quality_report.json').relative_to(ROOT)))
        report=dict(**summary,roi_file=str(ROI_FILE.relative_to(ROOT)),roi_file_sha256=roi_hash,
            reference_image=str(reference_path.relative_to(ROOT)),reference_sha256=reference_hash,
            registration=registration,pad_alignment=pad_checks,thresholds=THRESHOLDS,
            status_note='Heuristic quality screening only. All crops pending human review, class label null. Multiple flags may overlap.',
            crop_method='source -> reference homography; then unchanged ROI source_to_crop_affine',
            crops=records)
        json_write(folder/'quality_report.json',report)
        with (folder/'crop_quality.csv').open('x',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['id','quality_status','flags','pad_shift_px','gradient_correlation',
                             'focus_ratio','median','clipped_fraction','bright_fraction','label','crop_path'])
            for r in records:
                q=r['comparison'];m=r['metrics']
                writer.writerow([r['id'],r['quality_status'],';'.join(r['flags']),q['max_pad_shift_px'],
                    q['min_pad_gradient_correlation'],q['normalized_focus_ratio'],m['median'],
                    m['clipped_fraction'],m['bright_fraction'],'',r['crop_path']])
        assert sha(source)==source_hash
        summaries.append(summary)
        print(json.dumps(summary),flush=True)
    assert sha(reference_path)==reference_hash and sha(ROI_FILE)==roi_hash
    json_write(ann_root/'summary.json',dict(run=run,images=summaries,thresholds=THRESHOLDS,
        note='Pass means automatic screen passed, not approved OK class. Originals/reference/ROI JSON unchanged.',
        total_pass_screen=sum(x['pass_screen_count'] for x in summaries),
        total_review=sum(x['review_count'] for x in summaries),all_class_labels_null=True))
    print('OUTPUT:',ann_root,flush=True)


if __name__=='__main__':
    main()
