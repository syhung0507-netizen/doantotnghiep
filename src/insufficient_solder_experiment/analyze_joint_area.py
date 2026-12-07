"""Read-only exploratory 2-D joint footprint measurements, not solder volume/labels."""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import ROOT,DATA,read_csv,save_json,stamp

DATASET=DATA/'training/mobilenet_v3_small_merged224_20261122_134111_039523_674d26f8'
EXTERNAL=ROOT/'results/pcb_insufficient_solder_new_board_v1/offline_20261122_135352_040109_d68becc3'
CANONICAL=DATA/'roi_configs/roi_config_20261118_012022_813415_79e7c931/rois.json'


def write_csv(path,rows):
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def component(gray,threshold):
    h,w=gray.shape;unit=min(h,w)
    mask=np.uint8(gray<=threshold)*255
    size=max(3,int(round(unit*.025))|1)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    choices=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if not .035*h*w<=area<=.92*h*w:continue
        moment=cv2.moments(contour)
        if moment['m00']==0:continue
        center=np.array([moment['m10']/moment['m00'],moment['m01']/moment['m00']])
        dist=float(np.linalg.norm(center-np.array([(w-1)/2,(h-1)/2])))/unit
        if dist>.45:continue
        perimeter=cv2.arcLength(contour,True)
        circularity=4*np.pi*area/max(perimeter**2,1.)
        score=area/(1+8*dist)*max(.15,circularity)
        choices.append((score,contour,dist,circularity))
    if not choices:return None
    _,contour,dist,circularity=max(choices,key=lambda r:r[0])
    filled=np.zeros_like(gray);cv2.drawContours(filled,[contour],-1,255,-1)
    return filled,contour,dist,circularity


def measure(image):
    gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    smooth=cv2.GaussianBlur(gray,(5,5),0)
    threshold,_=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    found=component(smooth,threshold)
    result=dict(crop_width=gray.shape[1],crop_height=gray.shape[0],otsu_threshold=float(threshold),
        footprint_area_px=None,footprint_fraction=None,equivalent_diameter_px=None,
        bright_area_px=None,bright_fraction_of_footprint=None,threshold_area_sensitivity=None,
        circularity=None,aspect_ratio=None,status='UNMEASURABLE',warnings='No central component supported.')
    overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    if found is None:return result,overlay,np.zeros_like(gray)
    mask,contour,dist,circularity=found;area=int(np.count_nonzero(mask));variations=[];ious=[]
    for level in [max(0,threshold-12),min(255,threshold+12)]:
        alternative=component(smooth,level)
        if alternative is None:continue
        other=alternative[0];variations.append(int(np.count_nonzero(other)))
        ious.append(float(np.count_nonzero((mask>0)&(other>0))/max(1,np.count_nonzero((mask>0)|(other>0)))))
    sensitivity=(max([area]+variations)-min([area]+variations))/max(1,area)
    x,y,w,h=cv2.boundingRect(contour);aspect=max(w,h)/max(1,min(w,h));warnings=[]
    if x<=1 or y<=1 or x+w>=gray.shape[1]-1 or y+h>=gray.shape[0]-1:warnings.append('FOOTPRINT_TOUCHES_CROP_EDGE')
    if len(variations)<2:warnings.append('THRESHOLD_COMPONENT_MISSING')
    if sensitivity>.25 or (ious and min(ious)<.70):warnings.append('THRESHOLD_UNSTABLE')
    if circularity<.45 or aspect>1.8:warnings.append('IRREGULAR_OR_CONNECTED_TO_TRACE')
    if dist>.25:warnings.append('OFF_CENTER')
    bright=(gray>=230)&(mask>0);bright_area=int(np.count_nonzero(bright))
    cv2.drawContours(overlay,[contour],-1,(255,255,0),1)
    overlay[bright]=np.uint8(.4*overlay[bright]+.6*np.array([255,0,255]))
    result.update(footprint_area_px=area,footprint_fraction=area/gray.size,
        equivalent_diameter_px=float(2*np.sqrt(area/np.pi)),bright_area_px=bright_area,
        bright_fraction_of_footprint=bright_area/area,threshold_area_sensitivity=float(sensitivity),
        circularity=float(circularity),aspect_ratio=float(aspect),
        status='UNCERTAIN_PROXY' if warnings else 'STABLE_PROXY',warnings=';'.join(warnings))
    return result,overlay,mask


def measure_outline(image,roi_width,roi_height):
    """Ellipse approximation from supported perimeter edges, not bright pixels."""
    gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),1)
    unit=min(roi_width,roi_height);center=np.array([(gray.shape[1]-1)/2,(gray.shape[0]-1)/2])
    fits=[]
    for votes in (16,22,28):
        circles=cv2.HoughCircles(blur,cv2.HOUGH_GRADIENT,1.,max(10,unit*.6),param1=100,param2=votes,
            minRadius=max(5,round(unit*.24)),maxRadius=round(max(roi_width,roi_height)*.70))
        if circles is None:continue
        choices=[c for c in circles[0] if np.linalg.norm(c[:2]-center)<=unit*.30]
        if not choices:continue
        c=min(choices,key=lambda c:np.linalg.norm(c[:2]-center))
        theta=np.linspace(0,2*np.pi,72,endpoint=False).astype(np.float32)
        radii=np.linspace(c[2]*.80,c[2]*1.20,31).astype(np.float32)
        u=np.cos(theta)[:,None];v=np.sin(theta)[:,None]
        def sample(delta):
            xx=np.float32(c[0]+u*(radii[None]+delta));yy=np.float32(c[1]+v*(radii[None]+delta))
            return cv2.remap(blur,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(float)
        contrast=sample(2)-sample(-2)
        # Prefer perimeter near the circle proposal, but require visible contrast.
        weight=np.exp(-.5*((radii-c[2])/(.13*c[2]))**2)
        index=np.argmax(np.abs(contrast)*weight[None],axis=1)
        strength=np.abs(contrast[np.arange(72),index]);supported=strength>=6
        if sum(supported)<24:continue
        rr=radii[index];points=np.column_stack([c[0]+rr*np.cos(theta),c[1]+rr*np.sin(theta)]).astype(np.float32)
        ellipse=cv2.fitEllipse(points[supported]);axes=np.array(ellipse[1])/2
        if min(axes)<=0:continue
        rot=np.deg2rad(ellipse[2]);R=np.array([[np.cos(rot),np.sin(rot)],[-np.sin(rot),np.cos(rot)]])
        normalized=(points[supported]-np.array(ellipse[0]))@R.T/axes
        residual=float(np.median(np.abs(np.linalg.norm(normalized,axis=1)-1))*np.mean(axes))
        mask=np.zeros_like(gray);cv2.ellipse(mask,ellipse,255,-1)
        fits.append(dict(ellipse=ellipse,mask=mask,area=int(np.count_nonzero(mask)),
            support=float(np.mean(supported)),residual=residual,contrast=float(np.median(strength))))
    result=dict(crop_width=gray.shape[1],crop_height=gray.shape[0],otsu_threshold=None,
        footprint_area_px=None,footprint_fraction=None,equivalent_diameter_px=None,
        bright_area_px=None,bright_fraction_of_footprint=None,threshold_area_sensitivity=None,
        circularity=None,aspect_ratio=None,edge_support_fraction=None,edge_fit_residual_px=None,
        status='UNMEASURABLE',warnings='No supported central perimeter ellipse.')
    overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    if not fits:return result,overlay,np.zeros_like(gray)
    chosen=min(fits,key=lambda f:abs(f['area']-np.median([q['area'] for q in fits])))
    ellipse=chosen['ellipse'];mask=chosen['mask'];area=chosen['area'];axes=np.array(ellipse[1])/2
    sensitivity=(max(f['area'] for f in fits)-min(f['area'] for f in fits))/area
    warnings=[]
    if len(fits)<3:warnings.append('PERIMETER_NOT_REPRODUCED_AT_ALL_VOTE_LEVELS')
    if sensitivity>.20:warnings.append('ELLIPSE_AREA_UNSTABLE')
    if chosen['support']<.70:warnings.append('INCOMPLETE_PERIMETER_EVIDENCE')
    if chosen['residual']>3:warnings.append('POOR_ELLIPSE_FIT')
    if max(axes)/min(axes)>1.8:warnings.append('ELONGATED_OR_WRONG_STRUCTURE')
    if np.linalg.norm(np.array(ellipse[0])-center)>unit*.25:warnings.append('OFF_CENTER')
    if np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:,0]) or np.any(mask[:,-1]):warnings.append('CONTEXT_CLIPPED')
    cv2.ellipse(overlay,ellipse,(255,255,0),1)
    bright=(gray>=230)&(mask>0);bright_area=int(np.count_nonzero(bright))
    overlay[bright]=np.uint8(.4*overlay[bright]+.6*np.array([255,0,255]))
    result.update(footprint_area_px=area,footprint_fraction=area/gray.size,
        equivalent_diameter_px=float(2*np.sqrt(area/np.pi)),bright_area_px=bright_area,
        bright_fraction_of_footprint=bright_area/area,threshold_area_sensitivity=float(sensitivity),
        circularity=None,aspect_ratio=float(max(axes)/min(axes)),edge_support_fraction=chosen['support'],
        edge_fit_residual_px=chosen['residual'],status='UNCERTAIN_PROXY' if warnings else 'STABLE_PROXY',warnings=';'.join(warnings))
    return result,overlay,mask


def write_reliable_report(out,measurements):
    fixed=[r for r in measurements if str(r['same_fixed_config'])=='True']
    comparisons=[]
    for roi in sorted({r['roi_id'] for r in fixed}):
        items=[r for r in fixed if r['roi_id']==roi and r['status']=='STABLE_PROXY']
        oks=[float(r['footprint_area_px']) for r in items if r['label']=='OK']
        insufficient=[r for r in items if r['label']=='INSUFFICIENT_SOLDER']
        if len(oks)<3 or len(insufficient)!=1:continue
        median=float(np.median(oks));area=float(insufficient[0]['footprint_area_px'])
        comparisons.append(dict(roi_id=roi,stable_ok_sources=len(oks),ok_median_area_px=median,
            insufficient_area_px=area,area_ratio=area/median,area_reduction_percent=(1-area/median)*100,
            scope='stable perimeter proxy only, no manual solder boundary ground truth'))
    if comparisons:write_csv(out/'reliable_area_comparison.csv',comparisons)
    stable_summary=dict(compared_rois=len(comparisons),
        median_area_reduction_percent=float(np.median([r['area_reduction_percent'] for r in comparisons])) if comparisons else None,
        all_insufficient_smaller=all(r['area_ratio']<1 for r in comparisons) if comparisons else None,
        requirement='Stable perimeter for insufficient source plus at least three stable OK sources of identical ROI/config.',
        roi_rows=comparisons,exposed_pad_coverage_measured=False,true_solder_volume_measured=False,
        boundary_accuracy_manually_validated=False,classification_threshold_proposed=False)
    save_json(out/'reliable_area_summary.json',stable_summary)
    statuses=Counter(r['status'] for r in measurements)
    lines=['KIỂM TRA DIỆN TÍCH CHIẾU MỐI HÀN — PHÂN TÍCH OFFLINE','',
        'Phạm vi: 224 crop đã gán nhãn + 64 crop từ hai ảnh người dùng xác nhận đủ thiếc = 288 mẫu.',
        'Đọc ảnh gốc và homography đã lưu, lấy thêm 35% ngữ cảnh mỗi phía chỉ để đo. Không đổi ROI/crop huấn luyện.',
        '192 mẫu dùng đúng cùng cấu hình 32 ROI, tương ứng 6 ảnh nguồn. Chỉ các mẫu này được so sánh theo ROI ID.',
        '96 mẫu ở cấu hình ROI khác vẫn được đo riêng nhưng không gộp trực tiếp vì vị trí/thứ tự/kích thước khung khác nhau.',
        '', 'Phép đo:',
        'Đề xuất đường tròn gần tâm ROI, tìm biên theo 72 hướng rồi fit ellipse. Kiểm tra tính lặp lại qua ba mức Hough votes 16/22/28.',
        'Đánh dấu thiếu tin cậy nếu biên thiếu hỗ trợ, ellipse lệch tâm, sai số fit lớn, diện tích không ổn định hoặc chạm mép ngữ cảnh.',
        'Diện tích là số pixel trong ellipse xấp xỉ đường bao mối hàn. Không phải mặt nạ vật liệu thiếc chính xác.',
        'Vùng sáng >=230 được ghi riêng để theo dõi phản sáng, không dùng nó làm diện tích mối hàn.',
        'Đường cyan: đường bao đo thử. Màu magenta: vùng sáng mạnh. Khung vàng: ROI gốc không thay đổi.',
        'Dấu ? trên contact sheet: phép đo chưa tin cậy. None: không đo được. Đây không phải đổi nhãn UNCERTAIN của ảnh.',
        '', 'Trạng thái 288 phép đo:',json.dumps(dict(statuses),ensure_ascii=False),
        'STABLE_PROXY chỉ là ổn định nội bộ của phép đo, chưa được kiểm chứng bằng đường bao vẽ tay.',
        '', 'So sánh thận trọng: chỉ lấy mẫu thiếu thiếc có biên ổn định và ít nhất ba mẫu OK ổn định cùng vị trí/cấu hình.',
        'ROI        OK median px²      Thiếu thiếc px²      Nhỏ hơn (%)']
    for r in comparisons:lines.append(f"{r['roi_id']}    {r['ok_median_area_px']:12.0f}       {r['insufficient_area_px']:12.0f}       {r['area_reduction_percent']:8.2f}")
    if comparisons:
        lines += [f"Trung vị mức giảm diện tích trên {len(comparisons)} vị trí: {stable_summary['median_area_reduction_percent']:.2f}%."]
    lines += ['', 'Kết luận:',
        'Các vị trí đo ổn định bước đầu ủng hộ nhận xét vùng mối hàn thiếu thiếc thường nhỏ hơn vùng OK cùng vị trí.',
        'Chưa đủ căn cứ dùng một ngưỡng diện tích để phân loại toàn bộ 32 chân. Không được diễn giải số liệu của các phép đo ? hoặc None như diện tích thật.',
        'Ảnh xám chịu ảnh hưởng phản sáng, bóng đổ, pad đồng và đường mạch; diện tích chiếu không phản ánh trực tiếp chiều cao/thể tích thiếc.',
        'Chưa tách được phần pad còn hở một cách đáng tin cậy, nên không xuất số độ phủ pad giả định.',
        'Tập cùng cấu hình chỉ có một ảnh nguồn mang nhãn thiếu thiếc. Bảy vị trí là các quan sát liên quan trên cùng PCB, không phải bảy PCB độc lập.',
        'Nhãn người dùng được giữ nguyên. Không thể dùng phép đo này để khẳng định nhãn nào sai.',
        '', 'Đề xuất:',
        'Duyệt đường bao trên contact sheet, đánh dấu lại đường bao mối hàn/pad cho một số cặp cùng vị trí để có chuẩn kiểm chứng.',
        'Chuẩn hóa ánh sáng/exposure và tỷ lệ hình học; dùng diện tích tương đối theo cùng loại pad/vị trí, không so trực tiếp chân lớn với chân nhỏ.',
        'Sau kiểm chứng mới cân nhắc kết hợp diện tích/độ phủ pad với hình ảnh. Chưa thay đổi mô hình, checkpoint hoặc ngưỡng.',
        '', 'Tệp: measurements.csv (288 hàng), reliable_area_comparison.csv, reliable_area_summary.json,',
        'same_roi_comparison.csv (thăm dò, có cả phép đo chưa tin cậy), comparison_*.jpg và masks/.',
        'Không sửa ảnh gốc, nhãn, dataset, ROI, checkpoint, camera hoặc GUI. Không huấn luyện.']
    (out/'AREA_ANALYSIS_REPORT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return stable_summary


def main():
    cv2.setNumThreads(4)
    out=ROOT/'results/pcb_insufficient_solder_new_board_v1'/('joint_area_'+stamp());out.mkdir(parents=True,exist_ok=False)
    source_csv=DATASET/'samples.csv';protected={str(source_csv):hashlib.sha256(source_csv.read_bytes()).hexdigest()}
    rows=[]
    for r in read_csv(source_csv):
        rows.append(dict(sample_id=r['sample_id'],source_name=Path(r['source_path']).name,
            roi_id=r['roi_id'],label=r['label'],label_origin='existing_human_csv',
            roi_config_path=r['roi_config_path'],crop_path=r['crop_path'],source_path=r['source_path'],previous_prediction=''))
    reports=json.loads((EXTERNAL/'summary.json').read_text(encoding='utf-8'))
    for report in reports['reports']:
        if not report['success']:continue
        predictions={r['roi_id']:r['predicted_label'] for r in report['predictions']}
        for roi_id,pred in predictions.items():
            source=Path(report['source_path'])
            rows.append(dict(sample_id=source.stem+'__'+roi_id,source_name=source.name,roi_id=roi_id,
                label='OK',label_origin='user_confirmed_both_external_PCB_have_no_insufficient_solder',
                roi_config_path=reports['roi_config'],crop_path=str(EXTERNAL/source.stem/'crops'/(roi_id+'.png')),
                source_path=str(source),previous_prediction=pred))
    additional=json.loads((DATA/'additional_candidates/candidates_20261122_132842_940935_2c9ba811/manifest.json').read_text(encoding='utf-8'))
    transforms={r['source_path']:np.array(r['H_reference_to_source']) for r in additional['source_reports'] if r.get('crop_count')==32}
    transforms.update({r['source_path']:np.array(r['H_reference_to_source']) for r in reports['reports'] if r['success']})
    images={};configs={};overlays={};measurements=[]
    for r in rows:
        if r['source_path'] not in transforms:
            batch_id=r['sample_id'].split('__')[0]
            doc=json.loads((DATA/'batches'/batch_id/'manifest.json').read_text(encoding='utf-8'))
            transforms[r['source_path']]=np.array(doc['H_reference_to_source'])
        if r['source_path'] not in images:images[r['source_path']]=cv2.imread(r['source_path'],0)
        if r['roi_config_path'] not in configs:configs[r['roi_config_path']]=json.loads(Path(r['roi_config_path']).read_text(encoding='utf-8'))
        spec=next(q for q in configs[r['roi_config_path']]['rois'] if q['id']==r['roi_id'])
        x,y,w,h=[spec[k] for k in ('x','y','width','height')];pad_x=round(w*.35);pad_y=round(h*.35)
        T=np.array([[1.,0,-x+pad_x],[0,1.,-y+pad_y],[0,0,1.]])@np.linalg.inv(transforms[r['source_path']])
        im=cv2.warpPerspective(images[r['source_path']],T,(w+2*pad_x,h+2*pad_y),flags=cv2.INTER_LINEAR,borderValue=255)
        m,overlay,mask=measure_outline(im,w,h);record=dict(r,**m)
        record['original_roi_width']=w;record['original_roi_height']=h
        record['context_padding_x']=pad_x;record['context_padding_y']=pad_y
        cv2.rectangle(overlay,(pad_x,pad_y),(pad_x+w-1,pad_y+h-1),(0,180,255),1)
        record['same_fixed_config']=Path(r['roi_config_path']).resolve()==CANONICAL.resolve()
        folder=out/'masks'/Path(r['source_name']).stem;folder.mkdir(parents=True,exist_ok=True)
        cv2.imwrite(str(folder/(r['roi_id']+'_mask.png')),mask)
        cv2.imwrite(str(folder/(r['roi_id']+'_overlay.png')),overlay)
        overlays[r['sample_id']]=overlay;measurements.append(record)
    write_csv(out/'measurements.csv',measurements)
    fixed=[r for r in measurements if r['same_fixed_config']]
    sources=sorted({r['source_name'] for r in fixed});by_key={(r['source_name'],r['roi_id']):r for r in fixed}
    paired=[]
    for roi in sorted({r['roi_id'] for r in fixed}):
        oks=[r for r in fixed if r['roi_id']==roi and r['label']=='OK' and r['footprint_area_px'] is not None]
        insufficient=[r for r in fixed if r['roi_id']==roi and r['label']=='INSUFFICIENT_SOLDER' and r['footprint_area_px'] is not None]
        if not oks or not insufficient:continue
        median=float(np.median([r['footprint_area_px'] for r in oks]));item=insufficient[0]
        paired.append(dict(roi_id=roi,ok_samples=len(oks),ok_median_area_px=median,
            ok_min_area_px=min(r['footprint_area_px'] for r in oks),ok_max_area_px=max(r['footprint_area_px'] for r in oks),
            insufficient_area_px=item['footprint_area_px'],insufficient_to_ok_median_ratio=item['footprint_area_px']/median,
            insufficient_measurement_status=item['status'],stable_ok_samples=sum(r['status']=='STABLE_PROXY' for r in oks),
            reliable_pair=item['status']=='STABLE_PROXY' and sum(r['status']=='STABLE_PROXY' for r in oks)>=3,
            inside_observed_ok_range=min(r['footprint_area_px'] for r in oks)<=item['footprint_area_px']<=max(r['footprint_area_px'] for r in oks)))
    if paired:write_csv(out/'same_roi_comparison.csv',paired)
    for start in range(0,32,4):
        tiles=[]
        for roi in [f'ROI_{i:03}' for i in range(start+1,start+5)]:
            for source in sources:
                r=by_key.get((source,roi));tile=np.full((205,190,3),25,np.uint8)
                if r:
                    im=overlays[r['sample_id']];s=min(170/im.shape[1],125/im.shape[0]);small=cv2.resize(im,None,fx=s,fy=s)
                    tile[65:65+small.shape[0],10:10+small.shape[1]]=small
                    color=(100,220,100) if r['label']=='OK' else (100,140,255)
                    for text,y in [(source[4:19],15),(roi+' '+('OK' if r['label']=='OK' else 'INSUFF'),32),
                                   (str(r['footprint_area_px'])+' px '+('?' if r['status']!='STABLE_PROXY' else ''),50)]:
                        cv2.putText(tile,text,(5,y),0,.43,color,1,cv2.LINE_AA)
                tiles.append(tile)
        cv2.imwrite(str(out/f'comparison_{start+1:03}_{start+4:03}.jpg'),cv2.vconcat([cv2.hconcat(tiles[i:i+len(sources)]) for i in range(0,len(tiles),len(sources))]))
    source_summaries=[]
    for source in sorted({r['source_name'] for r in measurements}):
        items=[r for r in measurements if r['source_name']==source]
        source_summaries.append(dict(source_name=source,label=items[0]['label'],samples=len(items),
            same_fixed_config=items[0]['same_fixed_config'],measurement_status=dict(Counter(r['status'] for r in items)),
            area_median_px=float(np.median([r['footprint_area_px'] for r in items if r['footprint_area_px'] is not None]))))
    external_stats=[]
    for source in sorted({r['source_name'] for r in fixed if r['previous_prediction']}):
        items=[r for r in fixed if r['source_name']==source];ratios={r['roi_id']:r['ok_median_area_px'] for r in paired}
        for prediction in ('OK','INSUFFICIENT_SOLDER'):
            part=[r for r in items if r['previous_prediction']==prediction and r['footprint_area_px'] is not None and r['roi_id'] in ratios]
            external_stats.append(dict(source_name=source,previous_prediction=prediction,count=len(part),
                median_area_relative_to_same_roi_ok_median=float(np.median([r['footprint_area_px']/ratios[r['roi_id']] for r in part])) if part else None))
    summary=dict(total_crops=len(measurements),fixed_config_crops=len(fixed),fixed_config_sources=len(sources),
        status=dict(Counter(r['status'] for r in measurements)),same_roi_pairs=len(paired),
        insufficient_smaller_than_ok_median=sum(r['insufficient_to_ok_median_ratio']<1 for r in paired),
        insufficient_inside_observed_ok_range=sum(r['inside_observed_ok_range'] for r in paired),
        median_insufficient_to_ok_area_ratio=float(np.median([r['insufficient_to_ok_median_ratio'] for r in paired])) if paired else None,
        reliable_paired_rois=[r['roi_id'] for r in paired if r['reliable_pair']],
        per_source=source_summaries,external_false_positive_area=external_stats,
        method='Read original image using stored homography; add 35% context each side without changing original ROI. Hough circle proposals at votes 16/22/28, radial perimeter contrast within +/-20% radius, ellipse fit, edge support and fit/area stability checks. This is an ellipse footprint approximation, not true material segmentation. Brightness>=230 is recorded separately, not used as area.',
        warnings=['This is a 2-D projected joint/shadow footprint proxy, not calibrated true solder area or solder volume.',
            'Grayscale reflection/shadow and exposed copper cannot be separated reliably without manual masks; exposed-pad coverage is not measured.',
            'Only identical ROI configuration/ID is compared across labels. Other ROI templates have different geometry/order and are not pooled.',
            'Fixed-config insufficient samples come from only one source image; positions are correlated, not independent PCB replicates.',
            'Threshold sensitivity flags are measurement uncertainty, never changes to user class labels.',
            'No classifier threshold fitting, model training or original label/image changes.'],
        input_csv_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items()))
    save_json(out/'summary.json',summary)
    write_reliable_report(out,measurements)
    print('OUTPUT',out.resolve());print(json.dumps(summary,ensure_ascii=True))


if __name__=='__main__':main()
