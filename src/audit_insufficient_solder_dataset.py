"""Read-only dataset audit. Writes only a new results directory, never input data."""
import csv
import hashlib
import io
import json
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/pcb_insufficient_solder_new_board_v1'
CONFIG=dict(phash_candidate_distance=12,dhash_candidate_distance=10,near_ncc=.94,near_ssim=.88,
    analysis_size=96,analysis_translation_px=6,overlap_iou=.70,overlap_min_area_fraction=.85,
    overlap_center_distance_fraction=.25)


def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def write_json(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def write_csv(path,rows,fields=None):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        if rows or fields:
            w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


class Inputs:
    def __init__(self):self.hashes={};self.images={};self.errors={};self.jsons={}
    def bytes(self,path):
        p=Path(path).resolve();data=p.read_bytes();digest=sha_bytes(data)
        if str(p) in self.hashes and self.hashes[str(p)]!=digest:raise ValueError('Input changed during audit: '+str(p))
        self.hashes[str(p)]=digest;return data
    def json(self,path):
        key=str(Path(path).resolve())
        if key not in self.jsons:self.jsons[key]=json.loads(self.bytes(path).decode('utf-8-sig'))
        return self.jsons[key]
    def image(self,path):
        key=str(Path(path).resolve())
        if key not in self.images and key not in self.errors:
            try:
                data=self.bytes(path);image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
                if image is None or image.size==0:raise ValueError('Image decode failed')
                header=json.dumps([list(image.shape),str(image.dtype)],separators=(',',':')).encode()
                self.images[key]=dict(image=image,file_sha256=self.hashes[key],pixel_sha256=sha_bytes(header+image.tobytes()),
                    width=image.shape[1],height=image.shape[0],channels=1 if image.ndim==2 else image.shape[2],dtype=str(image.dtype),
                    format='BMP' if data[:2]==b'BM' else 'PNG' if data.startswith(b'\x89PNG\r\n\x1a\n') else 'OTHER')
            except Exception as e:self.errors[key]=str(e)
        if key in self.errors:raise ValueError(self.errors[key])
        return self.images[key]


def gray(image):
    if image.ndim==3:image=cv2.cvtColor(image,cv2.COLOR_BGRA2GRAY if image.shape[2]==4 else cv2.COLOR_BGR2GRAY)
    if image.dtype!=np.uint8:image=np.clip(image.astype(float)*255/np.iinfo(image.dtype).max,0,255).astype(np.uint8)
    return image


def signature(image):
    g=gray(image);small=cv2.resize(g,(96,96),interpolation=cv2.INTER_AREA)
    dct=cv2.dct(cv2.resize(g,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel()[1:]
    phash=sum(int(bit)<<i for i,bit in enumerate(dct>np.median(dct)))
    thumb=cv2.resize(g,(9,8),interpolation=cv2.INTER_AREA)
    dhash=sum(int(bit)<<i for i,bit in enumerate((thumb[:,1:]>thumb[:,:-1]).ravel()))
    return small,phash,dhash


def ssim(a,b):
    a=a.astype(float);b=b.astype(float);ma=cv2.GaussianBlur(a,(11,11),1.5);mb=cv2.GaussianBlur(b,(11,11),1.5)
    va=cv2.GaussianBlur(a*a,(11,11),1.5)-ma*ma;vb=cv2.GaussianBlur(b*b,(11,11),1.5)-mb*mb
    cov=cv2.GaussianBlur(a*b,(11,11),1.5)-ma*mb
    result=((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))
    return float(np.mean(result[5:-5,5:-5]))


def visual_similarity(a,b):
    k=CONFIG['analysis_translation_px'];template=a[k:-k,k:-k]
    scores=cv2.matchTemplate(b,template,cv2.TM_CCOEFF_NORMED)
    scores=np.nan_to_num(scores,nan=-1,posinf=-1,neginf=-1);_,ncc,_,(x,y)=cv2.minMaxLoc(scores)
    matched=b[y:y+template.shape[0],x:x+template.shape[1]]
    return float(ncc),ssim(template,matched),[x-k,y-k]


def overlap(a,b):
    xa,ya,wa,ha=a;xb,yb,wb,hb=b
    x0,y0=max(xa,xb),max(ya,yb);x1,y1=min(xa+wa,xb+wb),min(ya+ha,yb+hb)
    area=max(0,x1-x0)*max(0,y1-y0)
    iou=area/(wa*ha+wb*hb-area) if area else 0.;fraction=area/min(wa*ha,wb*hb)
    distance=float(np.linalg.norm(np.array([xa+wa/2,ya+ha/2])-[xb+wb/2,yb+hb/2]))
    return iou,fraction,distance,[x0,y0,x1,y1]


def pair_sheet(folder,name,pairs,rows,inputs,limit=32):
    cards=[]
    for number,pair in enumerate(pairs[:limit],1):
        cards2=[]
        for side in ['a_index','b_index']:
            row=rows[pair[side]];image=inputs.image(row['crop_path'])['image']
            image=cv2.cvtColor(gray(image),cv2.COLOR_GRAY2BGR);scale=min(230/image.shape[1],200/image.shape[0])
            image=cv2.resize(image,None,fx=scale,fy=scale);tile=np.full((250,250,3),28,np.uint8)
            tile[45:45+image.shape[0],10:10+image.shape[1]]=image
            color=(0,210,0) if row['label']=='OK' else (0,150,255)
            cv2.putText(tile,row['label'],(6,20),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1)
            cv2.putText(tile,row['roi_id']+' batch '+row['sample_id'].split('_')[2],(6,38),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1)
            cards2.append(tile)
        header=np.full((40,500,3),28,np.uint8)
        cv2.putText(header,f'{name} {number:03} | source overlap={pair.get("same_source_strong_overlap",False)}',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,100),1)
        cards.append(cv2.vconcat([header,cv2.hconcat(cards2)]))
    paths=[]
    for start in range(0,len(cards),8):
        chunk=cards[start:start+8]
        while len(chunk)%2:chunk.append(np.zeros_like(chunk[0]))
        path=folder/f'{name}_{start//8+1:02}.jpg'
        cv2.imwrite(str(path),cv2.vconcat([cv2.hconcat(chunk[i:i+2]) for i in range(0,len(chunk),2)]));paths.append(path.name)
    return paths


def main():
    cv2.setNumThreads(4);inputs=Inputs();csv_path=DATA/'labels/labels.csv'
    data=inputs.bytes(csv_path);rows=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    output=ROOT/'results/insufficient_solder_data_audit'/('audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]);output.mkdir(parents=True,exist_ok=False)
    write_json(output/'configuration.json',CONFIG)
    manifests={};membership=defaultdict(list)
    for p in sorted((DATA/'batches').glob('batch_*/manifest.json')):
        doc=inputs.json(p)
        if doc.get('status')!='READY':continue
        manifests[p.parent.name]=(p,doc)
        for r in doc['rows']:membership[r['sample_id']].append((p,doc,r))
    audit=[];rectangles={};features={};sample_counts=Counter(r['sample_id'] for r in rows)
    for i,row in enumerate(rows):
        errors=[];warnings=[];item=dict(index=i+1,**row)
        if row['label'] not in ('OK','INSUFFICIENT_SOLDER','UNCERTAIN',''):errors.append('INVALID_LABEL')
        if row['label'] and not row['labeled_at']:warnings.append('MISSING_LABEL_TIMESTAMP')
        if row['labeled_at']:
            try:datetime.fromisoformat(row['labeled_at'])
            except ValueError:warnings.append('INVALID_LABEL_TIMESTAMP')
        if sample_counts[row['sample_id']]>1:errors.append('DUPLICATE_SAMPLE_ID')
        for field in ['source_path','reference_path','crop_path']:
            try:
                info=inputs.image(row[field]);item[field+'_exists']=True;item[field+'_readable']=True
                item[field+'_format']=info['format']
                if field=='crop_path':
                    item.update(crop_width=info['width'],crop_height=info['height'],crop_dtype=info['dtype'],crop_pixel_sha256=info['pixel_sha256'],crop_actual_sha256=info['file_sha256'])
                    features[i]=signature(info['image']);g=gray(info['image']);item.update(gray_mean=float(g.mean()),gray_std=float(g.std()),laplacian_variance=float(cv2.Laplacian(g,cv2.CV_64F).var()))
                if field in ['source_path','crop_path'] and info['file_sha256']!=row[field.replace('_path','_sha256')]:errors.append(field+':CHECKSUM_MISMATCH')
                if field=='source_path':item.update(source_width=info['width'],source_height=info['height'],source_pixel_sha256=info['pixel_sha256'])
            except Exception as e:
                item[field+'_exists']=Path(row[field]).exists();item[field+'_readable']=False;errors.append(field+':'+str(e))
        try:
            config=inputs.json(row['roi_config_path']);refmeta=inputs.json(config['reference_json'])
            if config['reference_path']!=row['reference_path'] or inputs.hashes[str(Path(row['reference_path']).resolve())]!=config['reference_sha256']:errors.append('REFERENCE_CONFIG_MISMATCH')
            if inputs.hashes[str(Path(config['reference_json']).resolve())]!=config['reference_json_sha256']:errors.append('REFERENCE_METADATA_CHANGED')
            refs=[r for r in config['rois'] if r['id']==row['roi_id']]
            if len(refs)!=1:raise ValueError('ROI_ID_MISSING_OR_DUPLICATE')
            r=refs[0];box=[r[k] for k in ['x','y','width','height']];item['roi_xywh']=str(box)
            if [item.get('crop_width'),item.get('crop_height')]!=box[2:]:errors.append('CROP_DIMENSION_MISMATCH')
            members=membership[row['sample_id']]
            if len(members)!=1:raise ValueError('SAMPLE_MANIFEST_MEMBERSHIP_NOT_UNIQUE')
            manifest_path,manifest,original=members[0];item['batch']=manifest_path.parent.name
            for key in [k for k in original if k not in ('label','labeled_at')]:
                if row.get(key)!=original[key]:errors.append('MANIFEST_ROW_MISMATCH:'+key)
            if inputs.hashes[str(Path(row['roi_config_path']).resolve())]!=manifest['roi_config_sha256']:errors.append('ROI_CONFIG_CHECKSUM_MISMATCH')
            capture=inputs.json(Path(row['source_path']).parent/'capture.json')
            if capture['capture_id']!=row['capture_id'] or capture['source_sha256']!=row['source_sha256']:errors.append('CAPTURE_METADATA_MISMATCH')
            if [capture['width'],capture['height']]!=[item.get('source_width'),item.get('source_height')]:errors.append('SOURCE_DIMENSION_MISMATCH')
            if capture.get('pixel_sha256')!=item.get('source_pixel_sha256'):
                # Capture checksum stores the decoded bytes WITHOUT shape header.
                image=inputs.image(row['source_path'])['image']
                if capture.get('pixel_sha256')!=sha_bytes(image.tobytes()):errors.append('CAPTURE_PIXEL_CHECKSUM_MISMATCH')
            H=np.array(manifest['H_reference_to_source'],float)
            if np.allclose(H,np.eye(3),rtol=0,atol=1e-10):
                x,y,w,h=box;source=inputs.image(row['source_path'])['image'];crop=inputs.image(row['crop_path'])['image']
                rectangles[i]=box
                item['crop_matches_source_pixels']=bool(np.array_equal(crop,source[y:y+h,x:x+w]))
                if not item['crop_matches_source_pixels']:errors.append('CROP_DOES_NOT_MATCH_SOURCE_REGION')
            else:item['crop_matches_source_pixels']='NOT_IDENTITY_NOT_BYTE_COMPARABLE'
            if refmeta['reference_sha256']!=config['reference_sha256']:errors.append('REFERENCE_METADATA_IMAGE_MISMATCH')
        except Exception as e:errors.append('METADATA:'+str(e))
        item.update(structurally_valid=not errors,errors=';'.join(errors),warnings=';'.join(warnings));audit.append(item)
    write_csv(output/'sample_checks.csv',audit,fields=list(dict.fromkeys(k for a in audit for k in a)))
    path_groups=defaultdict(list);file_groups=defaultdict(list);pixel_groups=defaultdict(list);basenames=defaultdict(list)
    for i,row in enumerate(audit):
        path_groups[str(Path(row['crop_path']).resolve())].append(i);basenames[Path(row['crop_path']).name].append(i)
        if row.get('crop_actual_sha256'):file_groups[row['crop_actual_sha256']].append(i)
        if row.get('crop_pixel_sha256'):pixel_groups[row['crop_pixel_sha256']].append(i)
    duplicates=[]
    for kind,groups in [('same_crop_path',path_groups),('same_file_sha256',file_groups),('same_decoded_pixel_sha256',pixel_groups)]:
        for key,indices in groups.items():
            if len(indices)>1:
                duplicates.append(dict(kind=kind,key=key,sample_ids=';'.join(rows[i]['sample_id'] for i in indices),
                    count=len(indices),labels=';'.join(sorted({rows[i]['label'] for i in indices}))))
    write_csv(output/'exact_duplicates.csv',duplicates,fields=['kind','key','sample_ids','count','labels'])
    pair_rows=[];conflicts=[];near_visual=[]
    for i in range(len(rows)):
        for j in range(i+1,len(rows)):
            if i not in features or j not in features:continue
            same_source=audit[i].get('source_pixel_sha256')==audit[j].get('source_pixel_sha256')
            iou=coverage=distance=0.;intersection=[];strong=False;shared_equal=None
            if same_source and i in rectangles and j in rectangles:
                iou,coverage,distance,intersection=overlap(rectangles[i],rectangles[j])
                strong=bool((iou>=CONFIG['overlap_iou'] or coverage>=CONFIG['overlap_min_area_fraction']) and distance<=CONFIG['overlap_center_distance_fraction']*np.sqrt(min(np.prod(rectangles[i][2:]),np.prod(rectangles[j][2:]))))
                if strong:
                    x0,y0,x1,y1=intersection;xa,ya,wa,ha=rectangles[i];xb,yb,wb,hb=rectangles[j]
                    a=inputs.image(rows[i]['crop_path'])['image'][y0-ya:y1-ya,x0-xa:x1-xa]
                    b=inputs.image(rows[j]['crop_path'])['image'][y0-yb:y1-yb,x0-xb:x1-xb]
                    shared_equal=bool(np.array_equal(a,b))
            a,ph1,dh1=features[i];b,ph2,dh2=features[j];ph=(ph1^ph2).bit_count();dh=(dh1^dh2).bit_count()
            if not strong and ph>CONFIG['phash_candidate_distance'] and dh>CONFIG['dhash_candidate_distance']:continue
            ncc,similar,shift=visual_similarity(a,b);near=bool(ncc>=CONFIG['near_ncc'] and similar>=CONFIG['near_ssim'])
            if not strong and not near:continue
            cross=rows[i]['label']!=rows[j]['label'] and rows[i]['label'] in ('OK','INSUFFICIENT_SOLDER') and rows[j]['label'] in ('OK','INSUFFICIENT_SOLDER')
            pair=dict(pair_id=f'PAIR_{len(pair_rows)+1:04}',a_index=i,b_index=j,a_sample_id=rows[i]['sample_id'],b_sample_id=rows[j]['sample_id'],
                a_crop_path=rows[i]['crop_path'],b_crop_path=rows[j]['crop_path'],a_label=rows[i]['label'],b_label=rows[j]['label'],
                same_source_pixels=same_source,same_source_strong_overlap=strong,source_roi_iou=iou,shared_min_area_fraction=coverage,
                source_center_distance_px=distance,shared_overlap_pixels_identical=shared_equal,
                phash_distance=ph,dhash_distance=dh,near_visual_candidate=near,ncc=ncc,ssim=similar,analysis_translation=shift,
                same_source_label_conflict=bool(strong and cross),cross_label_visual_review=bool(near and cross))
            pair_rows.append(pair)
            if pair['same_source_label_conflict']:conflicts.append(pair)
            if near:near_visual.append(pair)
    fields=list(pair_rows[0]) if pair_rows else ['pair_id','a_sample_id','b_sample_id']
    write_csv(output/'similarity_and_overlap_pairs.csv',pair_rows,fields)
    write_csv(output/'same_source_label_conflicts.csv',conflicts,fields)
    conflict_sheets=pair_sheet(output,'label_conflicts',conflicts,rows,inputs,limit=len(conflicts))
    visual_sheets=pair_sheet(output,'visual_neighbours',sorted([p for p in near_visual if not p['same_source_strong_overlap']],key=lambda x:x['ncc'],reverse=True),rows,inputs,limit=24)
    # Group by source pixel identity, even if another capture aliases the same pixels.
    source_indices=defaultdict(list)
    for i,row in enumerate(audit):source_indices[row.get('source_pixel_sha256','UNREADABLE:'+row['source_path'])].append(i)
    source_rows=[]
    for index,(pixel,indices) in enumerate(sorted(source_indices.items(),key=lambda x:rows[x[1][0]]['source_path']),1):
        selected=[rows[i] for i in indices];counts=Counter(r['label'] for r in selected)
        source_rows.append(dict(group_id=f'G{index:03}',source_paths=';'.join(sorted({r['source_path'] for r in selected})),
            capture_ids=';'.join(sorted({r['capture_id'] for r in selected})),source_pixel_sha256=pixel,samples=len(indices),
            OK=counts['OK'],INSUFFICIENT_SOLDER=counts['INSUFFICIENT_SOLDER'],UNCERTAIN=counts['UNCERTAIN'],UNLABELED=counts[''],
            batches=';'.join(sorted({audit[i].get('batch','UNKNOWN') for i in indices})),
            conflict_samples=sum(i in {p[k] for p in conflicts for k in ['a_index','b_index']} for i in indices),
            physical_pcb_identity='UNVERIFIED',assigned_split='NOT_ASSIGNED'))
    write_csv(output/'source_groups_and_split_status.csv',source_rows)
    groups=[]
    for group in source_rows:
        for capture in group['capture_ids'].split(';'):
            for row in rows:
                if row['capture_id']==capture:groups.append(dict(sample_id=row['sample_id'],source_group=group['group_id'],capture_id=capture,
                    label=row['label'],split='NOT_ASSIGNED',reason='Pending label conflict review and physical PCB identity; not enough independent groups'))
    write_csv(output/'sample_leakage_groups.csv',groups)
    # Reference copies are intentional aliases, not extra independently captured boards.
    originals=[]
    for kind,paths in [('camera_source',sorted({r['source_path'] for r in rows})),('reference_copy',sorted({r['reference_path'] for r in rows}))]:
        for p in paths:
            try:
                info=inputs.image(p);originals.append(dict(kind=kind,path=p,width=info['width'],height=info['height'],format=info['format'],
                    file_sha256=info['file_sha256'],pixel_sha256=info['pixel_sha256']))
            except Exception as e:originals.append(dict(kind=kind,path=p,error=str(e)))
    write_csv(output/'source_reference_inventory.csv',originals,fields=list(dict.fromkeys(k for a in originals for k in a)))
    conflict_samples={p[k] for p in conflicts for k in ['a_index','b_index']}
    overlap_pairs=[p for p in pair_rows if p['same_source_strong_overlap']]
    label_counts=Counter(r['label'] or 'UNLABELED' for r in rows)
    summary=dict(input_csv=str(csv_path),input_csv_sha256=inputs.hashes[str(csv_path.resolve())],rows=len(rows),
        labels={name:label_counts[name] for name in ['OK','INSUFFICIENT_SOLDER','UNCERTAIN','UNLABELED']},
        invalid_label_rows=sum('INVALID_LABEL' in r['errors'] for r in audit),
        readable_image_files=len(inputs.images),image_read_failures=len(inputs.errors),
        structurally_valid=sum(a['structurally_valid'] for a in audit),structurally_invalid=sum(not a['structurally_valid'] for a in audit),
        duplicate_sample_id_surplus=sum(n-1 for n in sample_counts.values()),
        repeated_crop_path_surplus=sum(len(v)-1 for v in path_groups.values()),
        duplicate_file_groups=sum(len(v)>1 for v in file_groups.values()),duplicate_file_surplus=sum(len(v)-1 for v in file_groups.values()),
        exact_pixel_duplicate_groups=sum(len(v)>1 for v in pixel_groups.values()),exact_pixel_duplicate_surplus=sum(len(v)-1 for v in pixel_groups.values()),
        same_basename_groups=sum(len(v)>1 for v in basenames.values()),same_source_overlap_pairs=len(overlap_pairs),
        overlapping_pixel_equality_confirmed=sum(p['shared_overlap_pixels_identical'] is True for p in overlap_pairs),
        source_overlap_label_conflict_pairs=len(conflicts),samples_in_label_conflicts=len(conflict_samples),
        near_visual_candidate_pairs=len(near_visual),near_visual_cross_source_pairs=sum(not p['same_source_pixels'] for p in near_visual),
        near_visual_pairs_already_counted_as_source_overlap=sum(p['same_source_strong_overlap'] for p in near_visual),
        unique_camera_source_paths=len({r['source_path'] for r in rows}),source_pixel_groups=len(source_rows),reference_copy_paths=len({r['reference_path'] for r in rows}),
        physical_pcb_identity='UNVERIFIED',training_ready=False,actual_split_created=False,configuration=CONFIG,
        conflict_sheets=conflict_sheets,visual_sheets=visual_sheets)
    changed=[]
    for p,digest in inputs.hashes.items():
        try:
            if sha_bytes(Path(p).read_bytes())!=digest:changed.append(p)
        except Exception:changed.append(p)
    summary['inputs_unchanged']=not changed
    write_json(output/'summary.json',summary);write_json(output/'input_preservation.json',dict(sha256=inputs.hashes,changed_paths=changed))
    report(output,summary,source_rows,conflicts)
    print('OUTPUT',output);print(json.dumps(summary,ensure_ascii=True))
    if changed:raise RuntimeError('Inputs changed during audit; do not use report as a stable snapshot')


def report(output,s,groups,conflicts):
    lines=['# Kiểm tra dữ liệu thiếu thiếc — chỉ đọc', '',
        f"CSV: `{s['input_csv']}`",f"Tổng {s['rows']} mẫu; nhãn {s['labels']}.",
        f"Hợp lệ về tệp/metadata/checksum: {s['structurally_valid']}; lỗi cấu trúc: {s['structurally_invalid']}.",
        f"Trùng file SHA-256: {s['duplicate_file_surplus']} mẫu dư; trùng pixel: {s['exact_pixel_duplicate_surplus']} mẫu dư. Trùng sample ID: {s['duplicate_sample_id_surplus']}.", '',
        '## Vấn đề quan trọng nhất',
        f"Có {s['source_overlap_label_conflict_pairs']} cặp crop cùng vùng trên cùng ảnh nguồn nhưng gán OK/INSUFFICIENT_SOLDER đối lập, liên quan {s['samples_in_label_conflicts']} mẫu. Chỉ đánh dấu cần duyệt, chưa kết luận bên nào đúng và không sửa nhãn.",
        f"{s['overlapping_pixel_equality_confirmed']} cặp có phần pixel giao nhau bằng nhau hoàn toàn. Crop có biên/kích thước khác nên SHA toàn ảnh khác; không thể chỉ dùng checksum crop để phát hiện lặp dữ liệu.",
        'Đặc biệt nguồn PCB_20261118_005718_342357.bmp xuất hiện trong hai batch: một batch 32 INSUFFICIENT_SOLDER và một batch 32 OK. Hãy mở contact sheet để đối chiếu từng chân hàn.', '',
        '## Theo ảnh nguồn / lần chụp',
        '|Nhóm|Ảnh nguồn|OK|INSUFFICIENT_SOLDER|Tổng|Mẫu nghi xung đột|', '|---|---|---:|---:|---:|---:|']
    for g in groups:lines.append(f"|{g['group_id']}|{Path(g['source_paths'].split(';')[0]).name}|{g['OK']}|{g['INSUFFICIENT_SOLDER']}|{g['samples']}|{g['conflict_samples']}|")
    lines += ['', 'Chỉ có 3 lần chụp/ảnh nguồn, không phải 128 quan sát độc lập. Các batch/config/reference khác nhau không làm cùng ảnh nguồn trở thành nhóm mới. Danh tính PCB vật lý chưa có metadata xác minh; không suy từ hình ảnh rằng ba nguồn là ba PCB khác nhau.',
        'Mỗi batch hiện thuần một nhãn: có thể là chủ ý, không tự coi là sai; nhưng dễ làm mô hình học ánh sáng/đặc trưng ảnh nguồn thay vì lượng thiếc. Cân bằng 64/64 không giải quyết nguy cơ này.', '',
        '## Trùng và gần giống',
        f"Có {s['same_source_overlap_pairs']} cặp phủ gần cùng vị trí nguồn. Dùng IoU >=0,70 hoặc phủ >=85% vùng nhỏ hơn, kèm khoảng cách tâm giới hạn để tránh nhầm hai chân bên cạnh. Phần giao được đối chiếu pixel trực tiếp, không suy chỉ từ ID ROI.",
        f"Có {s['near_visual_candidate_pairs']} cặp gần giống theo kiểm tra hình ảnh, trong đó {s['near_visual_cross_source_pairs']} cặp khác nguồn. Đây là ứng viên rà soát, không phải bằng chứng cùng PCB hay dữ liệu trùng tuyệt đối.",
        f"{s['near_visual_pairs_already_counted_as_source_overlap']} cặp near-visual đã nằm trong nhóm chồng lắp nguồn; không cộng lặp vào tổng số cặp trùng vùng.",
        'Near-visual: pHash/dHash tạo ứng viên; crop chuyển grayscale/resize 96 chỉ trong bộ nhớ để so sánh, cho dịch tối đa 6 px; NCC >=0,94 và SSIM >=0,88. Không resize/ghi lại crop gốc. Những cặp không đạt ngưỡng không được kết luận là độc lập.',
        f"{s['same_basename_groups']} nhóm tên ROI PNG lặp giữa các batch là quy ước bình thường, không đồng nghĩa file trùng. Các reference BMP là bản sao có chủ đích của nguồn, không tính là ảnh camera độc lập.", '',
        '## Đề xuất Train / Validation / Test',
        '**Chưa nên tạo split huấn luyện chính thức.** Cần duyệt xung đột nhãn trước và xác minh nhóm PCB vật lý.',
        '1. Giữ mọi crop từ cùng source/capture và mọi bản crop lại của nó trong cùng nhóm. Nếu nguồn khác có cùng pixel, cũng phải gộp nhóm. Nếu cùng PCB vật lý được chụp nhiều lần, ưu tiên cùng nhóm PCB sau khi người dùng xác nhận.',
        '2. Không chia ngẫu nhiên 128 crop hoặc chia theo batch/config: ảnh 005718 thuộc hai batch và có pixel giao lặp; cách đó gây rò rỉ.',
        '3. Hiện chỉ có ba nhóm nguồn. Nếu dành một nhóm cho mỗi tập, hai nhóm thuần nhãn làm Validation/Test hoặc Train mất một lớp. Không thể tạo ba tập đều có đủ hai lớp với cấu trúc nhãn hiện tại.',
        '4. Sau rà soát, bổ sung nhóm ảnh/PCB độc lập để từng lớp xuất hiện trong cả Train/Validation/Test. Điều kiện tối thiểu là mỗi lớp có mặt ở ít nhất ba nhóm phân chia; nếu mỗi nhóm thuần một lớp thì cần ít nhất ba nhóm OK và ba nhóm thiếu thiếc. Đây chỉ là điều kiện chia được, chưa đủ để đánh giá ổn định.',
        '5. Khi đủ nhóm, có thể nhắm khoảng 70/15/15 theo nhóm và cân bằng lớp ở cấp nhóm; không tách một nhóm để ép tỷ lệ crop. Với dữ liệu rất ít, leave-one-group-out chỉ là khảo sát có điều kiện, phải kiểm tra mỗi fold còn cả hai lớp; không thay được Test độc lập.',
        'Sau khi duyệt lại nhãn, có thể giữ các crop biên khác nhau như biến thể cùng nguồn; không tự coi chúng là hai quan sát độc lập. Bước này không xóa/loại mẫu, không sửa nhãn và không tạo split thật.', '',
        '## Các tệp báo cáo',
        '- sample_checks.csv: đường dẫn, kích thước, checksum, metadata/ROI, so pixel crop với nguồn, cảnh báo từng mẫu.',
        '- exact_duplicates.csv: trùng đường dẫn/file/pixel (có header dù không có bản trùng).',
        '- same_source_label_conflicts.csv: từng cặp xung đột và đường dẫn hai crop.',
        '- similarity_and_overlap_pairs.csv: overlap, pixel giao, pHash/dHash, NCC/SSIM và nhãn hai mẫu.',
        '- source_groups_and_split_status.csv, sample_leakage_groups.csv: nhóm nguồn; split luôn NOT_ASSIGNED.',
        '- source_reference_inventory.csv: nguồn camera và reference copy.',
        '- label_conflicts_01…jpg: các cặp cần duyệt; visual_neighbours_…jpg: ứng viên gần giống.',
        '- summary.json, input_preservation.json: số liệu và hash đầu vào trước/sau.', '',
        f"Đầu vào giữ nguyên trong suốt audit: {s['inputs_unchanged']}. Không sửa nhãn, không di chuyển/xóa ảnh, không huấn luyện hoặc thay đổi GUI/checkpoint/ROI/pipeline."]
    (output/'BAO_CAO_CHAT_LUONG_DU_LIEU.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
