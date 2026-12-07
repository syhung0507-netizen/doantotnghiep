"""Align a selected batch of BRIDGE-board photos and export 43 fixed ROIs unlabeled."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from build_ok_v2_aligned_crops import (
    ROOT, ROI_FILE, crop_with_roi, json_write, read, save, sha,
)


def _pcb_corner_candidates(small, circles):
    """Only circles inside a PCB-shaped foreground may become mounting anchors.

    Jig fasteners can form an equally convincing square outside the PCB. Locate
    the board independently of the circles, then select one hole in each corner
    region in board-relative coordinates. Never fall back to global extremes.
    """
    _, foreground = cv2.threshold(cv2.GaussianBlur(small, (5, 5), 0), 0, 255,
                                 cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        rectangle = cv2.minAreaRect(contour)
        width, height = rectangle[1]
        # Search-region geometry only; independent SIFT acceptance is unchanged.
        if (min(width, height) < small.shape[1] * .25 or
                max(width, height) / max(1., min(width, height)) > 1.35 or
                area < small.size * .08 or area / max(1., width * height) < .70):
            continue
        regions.append((area, contour, cv2.boxPoints(rectangle)))
    if len(regions) != 1:
        raise ValueError(f'Cannot identify one unambiguous PCB search region (found {len(regions)}); no jig-hole fallback')
    _, contour, box = regions[0]
    order = [np.argmin(box.sum(axis=1)), np.argmax(box[:, 0]-box[:, 1]),
             np.argmax(box.sum(axis=1)), np.argmin(box[:, 0]-box[:, 1])]
    if len(set(order)) != 4:
        raise ValueError('Ambiguous PCB search-region orientation')
    box = box[order].astype(np.float32)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    to_unit = cv2.getPerspectiveTransform(box, unit)
    normalized = cv2.perspectiveTransform(circles[None, :, :2].astype(np.float32), to_unit)[0]
    # Bright hole interiors may connect to the white background in the binary
    # contour. Use its board bounding polygon so valid white holes are retained.
    inside = [i for i, (x, y, _) in enumerate(circles)
              if cv2.pointPolygonTest(box, (float(x), float(y)), False) >= 0]
    chosen = []
    for corner in unit:
        candidates = [i for i in inside if np.all(np.abs(normalized[i]-corner) <= .30)]
        if not candidates:
            raise ValueError('Four PCB corner holes not found inside PCB search region')
        chosen.append(min(candidates, key=lambda i: float(np.linalg.norm(normalized[i]-corner))))
    if len(set(chosen)) != 4:
        raise ValueError('PCB corner-hole selection is ambiguous')
    return chosen, box


def mounting_holes(image):
    """Locate four corner holes, then refine centers on full-resolution rings."""
    scale=1400/image.shape[1]
    small=cv2.resize(image,(1400,round(image.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    full=image.shape[1]>3000
    circles=cv2.HoughCircles(cv2.GaussianBlur(small,(7,7),1.5),cv2.HOUGH_GRADIENT,
        dp=1,minDist=160,param1=75,param2=30,minRadius=24 if full else 45,maxRadius=65 if full else 95)
    if circles is None or len(circles[0])<4:
        raise ValueError('Four mounting holes not detected')
    circles=circles[0].astype(np.float64)
    chosen, search_box = _pcb_corner_candidates(small, circles)
    circles /= scale
    centers=[]
    details=[]
    for index in chosen:
        x,y,r=circles[index]
        radius=int(np.ceil(r*1.9))
        x0,y0=max(0,int(x)-radius),max(0,int(y)-radius)
        patch=image[y0:min(image.shape[0],int(y)+radius+1),x0:min(image.shape[1],int(x)+radius+1)]
        edges=cv2.Canny(cv2.GaussianBlur(patch,(5,5),1),25,75)
        contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        fitted=[]
        for contour in contours:
            if len(contour)<100:
                continue
            (cx,cy),(major,minor),_=cv2.fitEllipse(contour)
            point=np.array([cx+x0,cy+y0])
            axes=np.array([major,minor])/2
            if (np.linalg.norm(point-[x,y])<25 and axes.min()>50 and axes.max()<190
                    and axes.min()/axes.max()>.75 and cv2.arcLength(contour,False)>3*axes.mean()):
                fitted.append(point)
        center=np.median(fitted,axis=0) if fitted else np.array([x,y])
        centers.append(center)
        details.append(dict(hough_center_xy=[x,y],refined_center_xy=center.tolist(),
                            fitted_ring_contours=len(fitted),
                            pcb_search_polygon_xy=(search_box/scale).tolist()))
    centers=np.array(centers,np.float32)
    lengths=np.linalg.norm(np.roll(centers,-1,axis=0)-centers,axis=1)
    if not cv2.isContourConvex(centers) or lengths.min()<image.shape[1]*.25 or lengths.max()/lengths.min()>1.3:
        raise ValueError('Corner holes do not form the expected PCB geometry')
    return centers,details


def align_by_mounting_holes(image,reference,reference_holes):
    source_holes,details=mounting_holes(image)
    homography=cv2.getPerspectiveTransform(source_holes,reference_holes)
    h,w=reference.shape
    aligned=cv2.warpPerspective(image,homography,(w,h),flags=cv2.INTER_LINEAR,borderValue=255)
    valid=cv2.warpPerspective(np.full(image.shape,255,np.uint8),homography,(w,h),
                              flags=cv2.INTER_NEAREST,borderValue=0)
    mapped=cv2.perspectiveTransform(source_holes[None],homography)[0]
    registration=dict(method='four corner mounting holes; Hough circles + full-resolution ellipse ring centers; global homography',
        source_to_reference_homography=homography.tolist(),
        source_hole_centers_xy=source_holes.tolist(),reference_hole_centers_xy=reference_holes.tolist(),
        corner_order=['top_left','top_right','bottom_right','bottom_left'],hole_detection=details,
        hole_selection='PCB foreground region and four board-relative corner regions; jig/background circles excluded',
        pcb_search_polygon_xy=details[0]['pcb_search_polygon_xy'],
        max_anchor_mapping_error_px=float(np.linalg.norm(mapped-reference_holes,axis=1).max()),
        anchor_error_note='Fit residual only, not an independent registration accuracy measurement.',
        visual_review_status='pending',solder_geometry_used_for_fit=False)
    return aligned,valid,registration


def contact_sheets(folder, records_and_crops):
    tiles=[]
    for record,crop in records_and_crops:
        canvas=np.full((225,450,3),240,np.uint8)
        color=(0,100,230) if record['valid_pixel_fraction']<.999 else (180,100,25)
        cv2.rectangle(canvas,(1,1),(448,223),color,2)
        cv2.putText(canvas,record['roi_id']+' | UNLABELED',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        subtitle='Source coverage review' if record['valid_pixel_fraction']<.999 else 'Candidate / manual review pending'
        cv2.putText(canvas,subtitle,(10,48),cv2.FONT_HERSHEY_SIMPLEX,.46,color,1)
        scale=min(430/crop.shape[1],155/crop.shape[0],1)
        small=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)),interpolation=cv2.INTER_AREA)
        h,w=small.shape
        canvas[65:65+h,(450-w)//2:(450-w)//2+w]=cv2.cvtColor(small,cv2.COLOR_GRAY2BGR)
        tiles.append(canvas)
    while len(tiles)%4:
        tiles.append(np.full((225,450,3),240,np.uint8))
    save(folder/'contact_sheet.png',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    for page,start in enumerate(range(0,len(tiles),16),1):
        subset=tiles[start:start+16]
        save(folder/f'contact_sheet_{page:02}.png',np.vstack([np.hstack(subset[i:i+4]) for i in range(0,len(subset),4)]))


def select_sources(directory,latest=None):
    sources=list(Path(directory).rglob('*.bmp'))
    if latest is not None:
        if latest<1 or latest>len(sources):
            raise ValueError(f'--latest must be between 1 and {len(sources)}')
        sources=sorted(sources,key=lambda p:(p.stat().st_mtime_ns,p.name),reverse=True)[:latest]
    elif len(sources)!=3:
        raise ValueError(f'Found {len(sources)} photos. Use --latest N to select the new batch explicitly.')
    sources=sorted(sources,key=lambda p:p.name)
    if len({sha(p) for p in sources})!=len(sources):
        raise ValueError('Selected batch contains identical source images.')
    return sources


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latest',type=int,help='Select N most recently modified original BMP captures; do not reprocess older photos.')
    args=parser.parse_args()
    dataset=ROOT/'datasets/pcb_pairs_v2'
    sources=select_sources(dataset/'sources/BRIDGE',args.latest)
    print('SELECTED:',json.dumps([str(p.relative_to(ROOT)) for p in sources]),flush=True)
    document=json.loads(ROI_FILE.read_text(encoding='utf-8'))
    rois=document['rois']
    assert len(rois)==43
    reference_path=ROOT/document['source_image']
    assert sha(reference_path)==document['source_sha256']
    # Snapshot every existing dataset file, including all OK data and old runs.
    existing={path:sha(path) for path in dataset.rglob('*') if path.is_file()}
    reference=read(reference_path)
    reference_holes,reference_hole_detection=mounting_holes(reference)
    run=f'bridge_candidates_{datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    annotations=dataset/'annotations'/run
    output=dataset/'crops/BRIDGE_candidates'/run
    annotations.mkdir(parents=True,exist_ok=False)
    output.mkdir(parents=True,exist_ok=False)
    summaries=[]
    all_records=[]
    for source in sources:
        original=read(source)
        h,w=original.shape
        print(f'INPUT {source.name}: {w} x {h}',flush=True)
        folder=annotations/source.stem
        crop_folder=output/source.stem
        folder.mkdir(exist_ok=False)
        crop_folder.mkdir(exist_ok=False)
        try:
            aligned,valid,registration=align_by_mounting_holes(original,reference,reference_holes)
            registration['reference_hole_detection']=reference_hole_detection
        except (ValueError,cv2.error) as exc:
            summary=dict(source_path=str(source.relative_to(ROOT)),source_size=dict(width=w,height=h),
                alignment_success=False,error=str(exc),crop_count=0)
            json_write(folder/'alignment_report.json',summary)
            summaries.append(summary)
            print(json.dumps(summary),flush=True)
            continue
        # A single global homography preserves the observed solder geometry.
        # No pad/template-driven local correction is applied to bridge defects.
        save(folder/'pcb_aligned.png',aligned)
        save(folder/'valid_pixel_mask.png',valid)
        edge_overlay=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
        edge_overlay[cv2.Canny(reference,40,100)>0]=(0,255,0)
        save(folder/'reference_edges_on_aligned.png',cv2.resize(edge_overlay,(1234,1234),interpolation=cv2.INTER_AREA))
        overlay=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
        entries=[]
        for roi in rois:
            crop=crop_with_roi(aligned,roi)
            path=crop_folder/f'{roi["id"]}.png'
            save(path,crop)
            coverage=float(np.mean(crop_with_roi(valid,roi,nearest=True)==255))
            record=dict(candidate_id=f'{source.stem}__{roi["id"]}',source_image=source.name,
                source_path=str(source.relative_to(ROOT)),source_sha256=existing[source],
                roi_id=roi['id'],pad_ids=roi['pad_ids'],
                source_to_crop_affine=roi['source_to_crop_affine'],
                polygon_in_reference_xy=roi['polygon_xy'],crop_size=roi['crop_size'],
                crop_path=str(path.relative_to(ROOT)),crop_sha256=sha(path),
                valid_pixel_fraction=coverage,keep=True,label=None,formal_label=None,
                manual_review_status='pending',
                warnings=['incomplete_source_coverage'] if coverage<.999 else [])
            entries.append((record,crop))
            color=(0,100,230) if coverage<.999 else (255,170,0)
            cv2.polylines(overlay,[np.rint(roi['polygon_xy']).astype(np.int32)],True,color,2,cv2.LINE_AA)
            center=tuple(np.rint(roi['center_xy']).astype(int))
            cv2.putText(overlay,str(roi['number']),center,cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        contact_sheets(folder,entries)
        save(folder/'roi_overlay.png',overlay)
        summary=dict(source_path=str(source.relative_to(ROOT)),source_sha256=existing[source],
            source_size=dict(width=w,height=h),aligned_size=dict(width=aligned.shape[1],height=aligned.shape[0]),
            alignment_success=True,crop_count=len(entries),
            incomplete_coverage_count=sum(r['valid_pixel_fraction']<.999 for r,_ in entries),
            aligned_image=str((folder/'pcb_aligned.png').relative_to(ROOT)),
            crop_directory=str(crop_folder.relative_to(ROOT)),
            contact_sheet=str((folder/'contact_sheet.png').relative_to(ROOT)),
            registration=registration)
        json_write(folder/'alignment_report.json',dict(**summary,crops=[r for r,_ in entries]))
        all_records.extend(r for r,_ in entries)
        summaries.append(summary)
        print(f'EXPORTED {source.name}: {len(entries)} unlabeled crops, 4 independent mounting-hole anchors',flush=True)
    with (annotations/'candidate_list.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['candidate_id','source_image','roi_id','crop_path',
            'crop_sha256','valid_pixel_fraction','keep','label','formal_label','manual_review_status'])
        writer.writeheader()
        for record in all_records:
            writer.writerow({key:record[key] for key in writer.fieldnames})
    assert all(sha(path)==checksum for path,checksum in existing.items())
    report=dict(source_roi_file=str(ROI_FILE.relative_to(ROOT)),source_roi_sha256=existing[ROI_FILE],
        reference_image=str(reference_path.relative_to(ROOT)),reference_sha256=existing[reference_path],
        source_count=len(sources),selection_policy=f'latest {args.latest} original captures by mtime' if args.latest else 'original three-photo batch',
        selected_sources=[dict(path=str(p.relative_to(ROOT)),sha256=existing[p],
            modified_at=datetime.fromtimestamp(p.stat().st_mtime,ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()) for p in sources],
        roi_count_per_image=43,total_crop_count=len(all_records),
        all_class_labels_null=True,manual_review_status='pending',images=summaries,
        note='BRIDGE_candidates means source boards may contain bridges; individual crops are not assigned BRIDGE.',
        integrity=dict(existing_dataset_files_checked=len(existing),existing_files_changed=0),
        crops=all_records)
    json_write(annotations/'candidate_manifest.json',report)
    text='# Crop ứng viên BRIDGE v2 — chưa gán nhãn\n\n'
    text+=f'Tổng {len(all_records)} crop từ {len(sources)} ảnh, dùng nguyên 43 ROI hiện có.\n\n'
    text+='Mọi crop có nhãn trống và chờ duyệt. Không suy ra tất cả ROI là BRIDGE từ tên ảnh nguồn.\n\n'
    for item in summaries:
        name=Path(item['source_path']).name
        text+=f'## {name}\n\n'
        text+=f'Ảnh gốc: {item["source_size"]["width"]} × {item["source_size"]["height"]} px.\n\n'
        if item['alignment_success']:
            stem=Path(name).stem
            text+=f'- [Ảnh căn chỉnh]({stem}/pcb_aligned.png)\n'
            text+=f'- [Contact sheet]({stem}/contact_sheet.png)\n'
            text+=f'- [Trang 1]({stem}/contact_sheet_01.png), [trang 2]({stem}/contact_sheet_02.png), [trang 3]({stem}/contact_sheet_03.png)\n'
            text+=f'- Crop: `{item["crop_directory"]}`\n'
            text+=f'- Số crop: {item["crop_count"]}; thiếu vùng nguồn: {item["incomplete_coverage_count"]}.\n\n'
        else:
            text+=f'Căn chỉnh chưa xác nhận: {item["error"]}. Không xuất crop sai tọa độ.\n\n'
    text+='Căn chỉnh bằng tâm bốn lỗ bắt vít (Hough + fit ellipse trên vòng biên ở ảnh gốc) và homography toàn ảnh, sau đó áp dụng đúng ma trận ROI cũ; không nắn cục bộ mối hàn. Sai số khớp bốn mốc chỉ là sai số fit, không phải độ chính xác đo độc lập. Cần kiểm tra contact sheet và ảnh phủ biên trước khi gán nhãn.\n\n'
    text+='Đã kiểm tra checksum mọi file dữ liệu có trước đợt chạy. Không sửa ảnh gốc, dữ liệu OK, GUI/camera; chưa huấn luyện.\n'
    with (annotations/'REPORT.md').open('x',encoding='utf-8') as stream:
        stream.write(text)
    print(json.dumps(dict(annotations=str(annotations),crop_directory=str(output),
                         total_crops=len(all_records)),indent=2),flush=True)


if __name__=='__main__':
    main()
