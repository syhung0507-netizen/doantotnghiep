"""Separate 32-pad crop candidates and resumable labeling; never edits old data."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from insufficient_solder_new_data import DEFAULT_ROOT, LABELS, dump, load, sha, stamp, projected_rois
from pcb_bridge_hole_alignment import mounting_holes

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('PCB_20261116_162905_864020.bmp', 'PCB_20261116_163405_719480.bmp',
         'PCB_20261117_163213_860755.bmp')
FIELDS = ['sample_id', 'pcb', 'capture_id', 'source_path', 'source_sha256',
          'source_pixel_sha256', 'reference_path', 'roi_config_path', 'roi_id',
          'crop_path', 'crop_sha256', 'label', 'labeled_at']


def write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        fields=FIELDS+[key for key in (rows[0] if rows else {}) if key not in FIELDS]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def pixels(im):
    return hashlib.sha256(str((im.shape, str(im.dtype))).encode()+im.tobytes()).hexdigest()


def features(reference, source, config, H):
    """Independent diagnostics only: these numbers do not approve crop positions."""
    small = cv2.resize(reference, None, fx=.5, fy=.5)
    mask = np.zeros_like(small)
    rs = config['rois']
    x = max(0, min(r['x'] for r in rs)-200)//2
    y = max(0, min(r['y'] for r in rs)-200)//2
    xx = (max(r['x']+r['width'] for r in rs)+200)//2
    yy = (max(r['y']+r['height'] for r in rs)+200)//2
    cv2.rectangle(mask, (x,y), (xx,yy), 255, -1)
    for r in rs:
        cv2.rectangle(mask, ((r['x']-5)//2,(r['y']-5)//2),
                      ((r['x']+r['width']+5)//2,(r['y']+r['height']+5)//2), 0,-1)
    sift = cv2.SIFT_create(nfeatures=6000)
    a, da = sift.detectAndCompute(small, mask)
    b, db = sift.detectAndCompute(cv2.resize(source,None,fx=.5,fy=.5), None)
    matches = [] if da is None or db is None else [p[0] for p in cv2.BFMatcher().knnMatch(da,db,k=2)
                                                  if len(p)==2 and p[0].distance < .75*p[1].distance]
    if not matches:
        return dict(reference_keypoints=len(a), source_keypoints=len(b), good_matches=0)
    xy = np.float32([a[m.queryIdx].pt for m in matches])*2
    uv = np.float32([b[m.trainIdx].pt for m in matches])*2
    errors = np.linalg.norm(cv2.perspectiveTransform(xy[None],H)[0]-uv,axis=1)
    return dict(reference_keypoints=len(a),source_keypoints=len(b),good_matches=len(matches),
                median_match_error_full_resolution_px=float(np.median(errors)),
                matches_within_10px=int(sum(errors<=10)),
                warning='Diagnostic only; no automatic acceptance and no global SIFT threshold changed.')


def prepare(names=None,physical_groups=None,physical_group_ids=None):
    cv2.setNumThreads(4)
    default_sources=names is None
    names=tuple(NAMES if names is None else names)
    if len(names)!=len(set(names)):raise ValueError('Duplicate source names.')
    if physical_groups is not None and (len(physical_groups)!=len(names) or not all(physical_groups)):
        raise ValueError('Provide exactly one nonempty physical group per source, in source order.')
    if physical_group_ids is not None and (physical_groups is None or len(physical_group_ids)!=len(names) or not all(physical_group_ids)):
        raise ValueError('Global physical IDs require exactly one ID and alias per source.')
    active = load(DEFAULT_ROOT/'active_selection.json')
    with Path(active['samples_csv']).open(encoding='utf-8-sig',newline='') as f:
        selected = list(csv.DictReader(f))
    # Reuse exactly the user's selected 005718 batch, not its excluded duplicate.
    configs = {r['roi_config_path'] for r in selected
               if Path(r['source_path']).name=='PCB_20261118_005718_342357.bmp'}
    if len(configs)!=1: raise ValueError('Cannot identify one selected 005718 ROI template.')
    config_path = Path(configs.pop()); config = load(config_path)
    if len(config['rois'])!=32: raise ValueError('Expected existing 32 individual solder ROI.')
    reference_path = Path(config['reference_path'])
    if sha(reference_path)!=config['reference_sha256']: raise ValueError('Reference checksum mismatch.')
    reference = cv2.imread(str(reference_path),0)
    ref_holes, _ = mounting_holes(reference)
    originals = list(DEFAULT_ROOT.rglob('*'))
    protected = {str(p.resolve()):sha(p) for p in originals if p.is_file() and p.suffix.lower() in ('.csv','.json','.bmp','.png')}
    source_paths = []
    for name in names:
        found = list((ROOT/'results/mobilenet_camera_inspection').rglob(name))
        if len(found)!=1: raise ValueError(f'Expected exactly one camera original: {name}; found {len(found)}')
        source_paths.append(found[0].resolve())
    out = DEFAULT_ROOT/'additional_candidates'/('candidates_'+stamp())
    known_group_ids=set()
    for old_csv in (DEFAULT_ROOT/'additional_candidates').glob('candidates_*/source_groups.csv'):
        with old_csv.open(encoding='utf-8-sig',newline='') as f:
            known_group_ids.update(row['physical_group_id'] for row in csv.DictReader(f))
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'input_hashes.json',protected)
    rows=[]; reports=[]; source_pixels=set()
    group_rows=[]
    for index,path in enumerate(source_paths):
        record = dict(source_path=str(path),status='BLOCKED',crop_count=0)
        physical_group_id=None
        if physical_groups is not None:
            physical_group_id=physical_group_ids[index] if physical_group_ids is not None else out.name+'__'+physical_groups[index]
            record.update(physical_group_id=physical_group_id,physical_group_confirmation='User-provided physical PCB group assignment; aliases do not imply class labels.')
            group_rows.append(dict(source_path=str(path),physical_group_id=physical_group_id,
                group_alias=physical_groups[index],source_order=index+1,
                relation_to_previous_physical_pcbs='CONFIRMED_SAME_AS_PRIOR_GROUP' if physical_group_id in known_group_ids else 'UNVERIFIED'))
        reports.append(record)
        try:
            metadata = load(path.parent/'report.json')
            if Path(metadata['source_path']).resolve()!=path: raise ValueError('Camera report source_path mismatch.')
            source_hash=sha(path); protected[str(path)]=source_hash
            image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if image is None or image.shape[:2]!=(3648,5472): raise ValueError('Expected readable original 5472x3648 BMP.')
            pixel_hash=pixels(image)
            if pixel_hash in source_pixels: raise ValueError('Exact duplicate among new camera frames.')
            for oldsource in {r['source_path'] for r in selected}:
                old=cv2.imread(oldsource,cv2.IMREAD_UNCHANGED)
                if pixels(old)==pixel_hash: raise ValueError('Exact pixel duplicate of selected old source.')
            source_pixels.add(pixel_hash)
            gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            holes, details=mounting_holes(gray)
            H=cv2.getPerspectiveTransform(np.float32(ref_holes),np.float32(holes))
            projected=projected_rois(config,H,image.shape[1::-1])
            diagnostics=features(reference,gray,config,H)
            folder=out/path.stem;folder.mkdir();(folder/'crops').mkdir()
            overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR);tiles=[];source_rows=[]
            for r,q in zip(config['rois'],projected):
                x,y,w,h=[r[k] for k in ('x','y','width','height')]
                T=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])@np.linalg.inv(H)
                valid=cv2.warpPerspective(np.full(gray.shape,255,np.uint8),T,(w,h),flags=cv2.INTER_NEAREST)
                if not np.all(valid==255): raise ValueError('Missing source pixels: '+r['id'])
                crop=cv2.warpPerspective(image,T,(w,h),flags=cv2.INTER_LINEAR)
                p=folder/'crops'/(r['id']+'.png')
                if not cv2.imwrite(str(p),crop):raise IOError('Cannot save crop.')
                source_rows.append(dict(sample_id=path.stem+'__'+r['id'],pcb=path.stem,capture_id=path.parent.name,
                    source_path=str(path),source_sha256=source_hash,source_pixel_sha256=pixel_hash,
                    reference_path=str(reference_path),roi_config_path=str(config_path),roi_id=r['id'],
                    crop_path=str(p.resolve()),crop_sha256=sha(p),label='',labeled_at=''))
                if physical_group_id is not None:source_rows[-1]['physical_group_id']=physical_group_id
                poly=np.rint(q['polygon_xy']).astype(np.int32)
                cv2.polylines(overlay,[poly],True,(0,165,255),3)
                cv2.putText(overlay,r['id'],tuple(poly[0]),0,.7,(0,165,255),2)
                color=cv2.cvtColor(crop,cv2.COLOR_GRAY2BGR) if crop.ndim==2 else crop
                tile=np.full((185,210,3),25,np.uint8);scale=min(190/w,145/h)
                small=cv2.resize(color,None,fx=scale,fy=scale)
                tile[32:32+small.shape[0],10:10+small.shape[1]]=small
                cv2.putText(tile,r['id'],(8,22),0,.6,(255,255,255),1);tiles.append(tile)
            while len(tiles)%4:tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(folder/'contact_sheet.jpg'),cv2.vconcat([cv2.hconcat(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
            cv2.imwrite(str(folder/'source_roi_overlay.jpg'),overlay)
            inverse=np.linalg.inv(H)
            aligned=cv2.warpPerspective(image,inverse,(reference.shape[1],reference.shape[0]))
            cv2.imwrite(str(folder/'aligned_to_reference.png'),aligned)
            rows.extend(source_rows)
            record.update(status='CANDIDATES_PENDING_POSITION_REVIEW',crop_count=len(source_rows),
                source_sha256=source_hash,source_pixel_sha256=pixel_hash,H_reference_to_source=H.tolist(),
                reference_holes_xy=ref_holes.tolist(),source_holes_xy=holes.tolist(),hole_evidence=details,
                feature_diagnostics=diagnostics,projected_rois=projected,folder=str(folder.resolve()))
        except (ValueError,OSError,cv2.error,KeyError) as e:
            record['error']=str(e)
    write_csv(out/'labels.csv',rows)
    if group_rows:
        with (out/'source_groups.csv').open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(group_rows[0]));writer.writeheader();writer.writerows(group_rows)
    dump(out/'manifest.json',dict(status='PENDING_POSITION_REVIEW',source_reports=reports,
        sample_count=len(rows),reference_path=str(reference_path),reference_sha256=sha(reference_path),
        roi_config_path=str(config_path),roi_config_sha256=sha(config_path),roi_count=32,
        rows=rows,labels_initially_blank=True,operator_approved=False,
        physical_group_relation=('User confirms original three sources are different physical PCB from the old four sources.' if default_sources else 'See physical_group_id in CSV and source reports; group identity supplied by user.'),
        relation_to_previous_physical_pcbs=('CONFIRMED_DIFFERENT' if default_sources else 'UNVERIFIED'),
        physical_grouping_confirmed=physical_groups is not None,
        physical_group_count=len(set(physical_group_ids or physical_groups)) if physical_groups is not None else None,
        global_physical_group_ids_supplied=physical_group_ids is not None,
        training_split_updated=False,
        note='Four verified holes produce candidate geometry; review all pad positions before labeling. Sticker can occlude pads.'))
    changed=[p for p,h in protected.items() if sha(p)!=h]
    dump(out/'preservation_check.json',dict(checked_inputs=len(protected),changed_inputs=changed))
    if changed:raise ValueError('Original input changed: '+str(changed))
    dump(out/'position_approvals.json',{})
    print('BATCH',out.resolve());print('CROPS',len(rows))
    for r in reports:print(Path(r['source_path']).name,r['status'],r['crop_count'],r.get('error',''),r.get('feature_diagnostics',{}))
    return out


class CandidateStore:
    def __init__(self,batch):
        from PyQt5.QtCore import QLockFile
        self.batch=Path(batch).resolve();self.csv_path=self.batch/'labels.csv';self.blocked_sources=[]
        self.lock=QLockFile(str(self.batch/'labels.lock'))
        if not self.lock.tryLock(100):raise ValueError('This batch is already open.')
        try:
            self.manifest=load(self.batch/'manifest.json')
            for key in ('reference','roi_config'):
                if sha(self.manifest[key+'_path'])!=self.manifest[key+'_sha256']:
                    raise ValueError('Reference or ROI configuration changed.')
            with self.csv_path.open(encoding='utf-8-sig',newline='') as f:self.rows=list(csv.DictReader(f))
            expected={r['sample_id']:r for r in self.manifest['rows']}
            if len(self.rows)!=len(expected):raise ValueError('CSV row count mismatch.')
            seen=set()
            for r in self.rows:
                if r['sample_id'] in seen or r['label'] not in ('',*LABELS):raise ValueError('Duplicate ID or invalid label.')
                seen.add(r['sample_id']);orig=expected[r['sample_id']]
                if set(r)!=set(orig) or any(r[k]!=orig[k] for k in orig if k not in ('label','labeled_at')):raise ValueError('CSV metadata changed.')
                if sha(r['crop_path'])!=r['crop_sha256'] or sha(r['source_path'])!=r['source_sha256']:raise ValueError('Image checksum changed.')
            self.paths=[Path(r['crop_path']) for r in self.rows]
        except Exception:self.close();raise

    def assign(self,index,label):
        from datetime import datetime
        if label not in LABELS:raise ValueError('Invalid label.')
        row=self.rows[index];approved=load(self.batch/'position_approvals.json').get(row['source_sha256'])
        if not approved:raise ValueError('Hãy bấm “Kiểm tra vị trí 32 ROI” và duyệt overlay trước khi gán nhãn.')
        row['label']=label;row['labeled_at']=datetime.now().isoformat()
        backup=self.batch/'label_backups';backup.mkdir(exist_ok=True)
        with (backup/(stamp()+'.csv')).open('xb') as f:f.write(self.csv_path.read_bytes())
        temp=self.batch/(stamp()+'.tmp');write_csv(temp,self.rows);os.replace(temp,self.csv_path)

    def close(self):
        if hasattr(self,'lock'):self.lock.unlock()


def review(batch):
    from PyQt5.QtWidgets import QApplication,QPushButton,QDialog,QVBoxLayout,QHBoxLayout,QLabel
    from label_insufficient_solder import LabelWindow
    from insufficient_solder_new_workbench import Canvas
    from label_bridge_candidates import configure_font
    app=QApplication(sys.argv[:1]);configure_font(app);store=CandidateStore(batch)
    if not store.rows:store.close();raise ValueError('No extracted candidates; see manifest diagnostics.')
    window=LabelWindow(store);window.setWindowTitle('THIẾU THIẾC — 32 ROI ứng viên / ảnh — chưa đưa vào Train')
    def inspect():
        row=store.rows[window.index]
        report=next(r for r in store.manifest['source_reports'] if r.get('source_sha256')==row['source_sha256'])
        config=load(store.manifest['roi_config_path'])
        dialog=QDialog(window);dialog.resize(1450,900);dialog.setWindowTitle('Duyệt vị trí — không xác nhận đủ/thiếu thiếc')
        layout=QVBoxLayout(dialog);layout.addWidget(QLabel('Trái: 32 ROI tham chiếu. Phải: vị trí dự kiến trên ảnh mới. Zoom kiểm tra TẤT CẢ khung; tem che không đồng nghĩa thiếu thiếc.'))
        views=QHBoxLayout();a=Canvas(config['reference_path'],'point');b=Canvas(row['source_path'],'point')
        a.decorate([(r['id'],r['polygon_xy']) for r in config['rois']])
        b.decorate([(r['id'],r['polygon_xy']) for r in report['projected_rois']])
        views.addWidget(a);views.addWidget(b);layout.addLayout(views)
        yes=QPushButton('Tôi đã kiểm tra: cả 32 ROI đúng vị trí');no=QPushButton('Chưa xác nhận / vị trí sai')
        yes.clicked.connect(dialog.accept);no.clicked.connect(dialog.reject);layout.addWidget(yes);layout.addWidget(no)
        if dialog.exec_()==QDialog.Accepted:
            from insufficient_solder_new_data import atomic_json
            d=load(store.batch/'position_approvals.json');d[row['source_sha256']]=dict(operator_approved=True,
                roi_config_sha256=store.manifest['roi_config_sha256'],H_reference_to_source=report['H_reference_to_source'])
            atomic_json(store.batch/'position_approvals.json',d)
    button=QPushButton('Kiểm tra vị trí 32 ROI của ảnh hiện tại — cần duyệt trước khi gán nhãn')
    button.clicked.connect(inspect);window.centralWidget().layout().insertWidget(0,button)
    blocked=[r for r in store.manifest['source_reports'] if r.get('status')=='BLOCKED']
    if blocked:
        warning=QLabel(f"Chỉ có {len(store.rows)}/{32*len(store.manifest['source_reports'])} crop ứng viên. Chưa tạo crop cho: "+
            ', '.join(Path(r['source_path']).name for r in blocked)+'. Xem manifest.json để biết lý do; không tự gán nhãn hoặc ép căn chỉnh.')
        warning.setWordWrap(True);warning.setStyleSheet('color:#a23b00;font-weight:bold')
        window.centralWidget().layout().insertWidget(0,warning)
    try:window.show();app.exec_()
    finally:store.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    selection=p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--prepare',action='store_true')
    selection.add_argument('--batch',type=Path)
    selection.add_argument('--review-latest',action='store_true')
    p.add_argument('--names',nargs='+',help='Exact camera BMP names in chronological order (prepare only).')
    p.add_argument('--physical-groups',nargs='+',help='One physical PCB group alias per source, in the same order (prepare only).')
    p.add_argument('--physical-group-ids',nargs='+',help='Optional global PCB IDs to reuse confirmed identities across batches.')
    args=p.parse_args()
    if not args.prepare and (args.names or args.physical_groups or args.physical_group_ids):p.error('Source/group options require --prepare.')
    if args.physical_groups and not args.names:p.error('--physical-groups requires explicit --names.')
    if args.physical_group_ids and not args.physical_groups:p.error('--physical-group-ids requires --physical-groups.')
    if args.prepare:prepare(args.names,args.physical_groups,args.physical_group_ids)
    elif args.batch:review(args.batch)
    elif args.review_latest:
        candidates=sorted((DEFAULT_ROOT/'additional_candidates').glob('candidates_*/manifest.json'))
        if not candidates:p.error('No prepared candidates. Run --prepare first.')
        review(candidates[-1].parent)
