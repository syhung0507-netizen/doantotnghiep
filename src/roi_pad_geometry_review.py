"""Offline manual pad geometry review. Never changes ROI definitions or camera code.

Prepare: python src/roi_pad_geometry_review.py --prepare
Review:  python src/roi_pad_geometry_review.py --batch <review directory>
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / 'results/roi_geometry_manual_review'


def stamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex[:8]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data, exclusive=False):
    with Path(path).open('x' if exclusive else 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def transform(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(1, -1, 2),
                                    np.asarray(matrix, np.float64))[0].tolist()


def valid_pad(pad, size):
    """Complete geometry only; partial autosaved annotations are not measurements."""
    try:
        center = np.asarray(pad['center_xy'], float)
        polygon = np.asarray(pad['polygon_xy'], float)
        if center.shape != (2,) or polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
            return False
        if not np.isfinite(center).all() or not np.isfinite(polygon).all():
            return False
        if len(np.unique(polygon, axis=0)) != len(polygon):
            return False
        allpoints = np.vstack([center, polygon])
        if np.any(allpoints < 0) or np.any(allpoints[:, 0] > size[0]-1) or np.any(allpoints[:, 1] > size[1]-1):
            return False
        # A simple pad outline may be concave, but must not intersect itself.
        for i in range(len(polygon)):
            a, b = polygon[i], polygon[(i+1) % len(polygon)]
            for j in range(i+1, len(polygon)):
                if j == i+1 or (i == 0 and j == len(polygon)-1):
                    continue
                c, d = polygon[j], polygon[(j+1) % len(polygon)]
                def cross(u, v):
                    return float(u[0]*v[1]-u[1]*v[0])
                ac, ad = cross(b-a, c-a), cross(b-a, d-a)
                ca, cb = cross(d-c, a-c), cross(d-c, b-c)
                if ac*ad <= 0 and ca*cb <= 0 and np.all(np.maximum(np.minimum(a,b),np.minimum(c,d)) <= np.minimum(np.maximum(a,b),np.maximum(c,d))):
                    return False
        contour = polygon.astype(np.float32)
        return abs(cv2.contourArea(contour)) > 1 and cv2.pointPolygonTest(contour, tuple(center), False) >= 0
    except (KeyError, TypeError, ValueError):
        return False


class ReviewStore:
    def __init__(self, batch, verify=True):
        self.batch = Path(batch).resolve()
        self.manifest_path = self.batch / 'manifest.json'
        self.manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        self.rois = self.manifest['rois']
        self.images = self.manifest['images']
        self.path = self.batch / 'pad_annotations.json'
        self.data = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {
            'schema_version': 1, 'manifest_sha256': sha(self.manifest_path),
            'coordinate_system': 'aligned reference pixels; no display coordinates',
            'not_defect_labels': True, 'images': {im['id']: {'pads': {}, 'rois': {r['id']: {
                'status': 'UNREVIEWED', 'note': ''} for r in self.rois}} for im in self.images}}
        if self.data['manifest_sha256'] != sha(self.manifest_path):
            raise ValueError('Manifest changed; refusing to mix annotation coordinate systems')
        if verify:
            for p, digest in self.manifest['protected_files'].items():
                if sha(p) != digest:
                    raise ValueError('Protected source changed: ' + p)
            for im in self.images:
                for item in im['assets']:
                    if sha(self.batch/item['path']) != item['sha256']:
                        raise ValueError('Review image changed: ' + item['path'])

    def save(self):
        # Keep history of this NEW annotation file, never touch source labels.
        if self.path.exists():
            backups = self.batch / 'annotation_backups'
            backups.mkdir(exist_ok=True)
            (backups/(stamp()+'.json')).write_bytes(self.path.read_bytes())
        temp = self.batch / ('annotation_' + uuid4().hex + '.tmp')
        dump(temp, self.data, exclusive=True)
        os.replace(temp, self.path)

    def set_pad(self, image_id, pad_id, field, points):
        state = self.data['images'][image_id]
        state['pads'].setdefault(pad_id, {})[field] = points
        # Shared pad edits invalidate prior confirmations, never create a failure label.
        for roi in self.rois:
            if pad_id in roi['pad_ids'] and state['rois'][roi['id']]['status'] == 'CONFIRMED':
                state['rois'][roi['id']]['status'] = 'UNREVIEWED'
        self.save()

    def status(self, image_id, roi, status, note=''):
        state = self.data['images'][image_id]
        if status == 'CONFIRMED':
            if not all(valid_pad(state['pads'].get(p, {}), self.manifest['aligned_size']) for p in roi['pad_ids']):
                raise ValueError('Cần tâm và đường bao hợp lệ của CẢ HAI pad; tâm phải nằm trong đường bao.')
        if status not in ('CONFIRMED', 'UNREVIEWED', 'UNKNOWN'):
            raise ValueError('Invalid geometry review status')
        state['rois'][roi['id']] = dict(status=status, note=note)
        self.save()

    def rows(self):
        rows = []
        for im in self.images:
            state = self.data['images'][im['id']]
            for roi in self.rois:
                review = state['rois'][roi['id']]
                confirmed = review['status'] == 'CONFIRMED'
                if confirmed and not all(valid_pad(state['pads'].get(p, {}), self.manifest['aligned_size']) for p in roi['pad_ids']):
                    raise ValueError('Invalid geometry marked CONFIRMED')
                for pid, nominal in zip(roi['pad_ids'], roi['pad_centers_xy']):
                    row = dict(image=im['id'], roi_id=roi['id'], pad_id=pid, status=review['status'],
                               nominal_margin_px=roi['context_margin_px'], dx_px='', dy_px='', center_error_px='',
                               actual_min_clearance_px='', region_fully_in_crop='', note=review['note'])
                    if confirmed:
                        pad = state['pads'][pid]
                        delta = np.asarray(pad['center_xy']) - nominal
                        points = np.asarray(pad['polygon_xy'])
                        a = np.asarray(roi['source_to_crop_affine'])
                        q = points @ a[:, :2].T + a[:, 2]
                        w,h = roi['crop_size']['width'],roi['crop_size']['height']
                        margin = float(np.min(np.column_stack([q[:,0], q[:,1], w-1-q[:,0], h-1-q[:,1]])))
                        row.update(dx_px=float(delta[0]), dy_px=float(delta[1]), center_error_px=float(np.linalg.norm(delta)),
                                   actual_min_clearance_px=margin, region_fully_in_crop=margin >= 0)
                    rows.append(row)
        return rows

    def export(self):
        folder = self.batch / 'reports' / ('report_' + stamp())
        folder.mkdir(parents=True, exist_ok=False)
        rows = self.rows()
        write_csv(folder/'per_roi_pad_errors.csv', rows)
        write_csv(folder/'margin_2px_ROI_032_033.csv', [r for r in rows if r['roi_id'] in ('ROI_032','ROI_033')])
        aggregate = []
        for im in self.images:
            for roi in self.rois:
                pair = [r for r in rows if r['image']==im['id'] and r['roi_id']==roi['id']]
                confirmed = pair[0]['status']=='CONFIRMED'
                aggregate.append(dict(image=im['id'],roi_id=roi['id'],status=pair[0]['status'],
                    max_center_error_px=max(r['center_error_px'] for r in pair) if confirmed else '',
                    min_actual_clearance_px=min(r['actual_min_clearance_px'] for r in pair) if confirmed else '',
                    both_regions_in_crop=all(r['region_fully_in_crop'] for r in pair) if confirmed else '',
                    nominal_margin_px=roi['context_margin_px']))
        write_csv(folder/'per_roi_summary.csv',aggregate)
        # Include the original-camera coordinates without changing the editing space.
        original = {}
        for im in self.images:
            inverse = np.linalg.inv(np.asarray(im['registration']['source_to_reference_homography']))
            original[im['id']] = {pid: {
                'center_camera_xy': transform([p['center_xy']], inverse)[0] if p.get('center_xy') else None,
                'polygon_camera_xy': transform(p['polygon_xy'], inverse) if p.get('polygon_xy') else []
            } for pid,p in self.data['images'][im['id']]['pads'].items()}
        dump(folder/'original_camera_coordinates.json', original, True)
        self._write_overlays(folder)
        self._write_contact_sheets(folder)
        lines = ['# Rà soát hình học 43 ROI — offline', '',
                 'Chỉ đo từ annotation được người dùng xác nhận. UNREVIEWED/UNKNOWN không phải ROI sai và không phải lỗi cầu hàn.',
                 'Không tự hiệu chỉnh tọa độ ROI, không sửa bộ xác nhận hay nới ngưỡng. SIFT thấp chỉ là dữ liệu chẩn đoán; không cho phép MobileNet chạy.', '',
                 '|Ảnh|Vai trò|SIFT hỗ trợ|CONFIRMED|UNKNOWN|UNREVIEWED|', '|---|---|---:|---:|---:|---:|']
        for im in self.images:
            counts = Counter(x['status'] for x in self.data['images'][im['id']]['rois'].values())
            lines.append(f"|{im['id']}|{im['role']}|{im['sift']['support_fraction']:.2%}|{counts['CONFIRMED']}|{counts['UNKNOWN']}|{counts['UNREVIEWED']}|")
        measured = [r for r in rows if r['center_error_px'] != '']
        lines += ['', '## Sai lệch thực tế', '']
        if measured:
            errors = [r['center_error_px'] for r in measured]
            lines += [f"Sai lệch tâm: mean {np.mean(errors):.3f} px, P95 {np.percentile(errors,95):.3f} px, max {max(errors):.3f} px.",
                      'Thống kê trên từng cặp ROI–pad; pad dùng chung có thể xuất hiện nhiều dòng. Xem CSV để tách từng ROI.']
        else:
            lines += ['Chưa có pad/ROI được xác nhận: chưa thể kết luận sai lệch hoặc hiệu chuẩn ngưỡng. Các ô đo để trống, không điền 0.']
        lines += ['', '## Hai ROI margin danh nghĩa 2 px', '',
                  'ROI_032 và ROI_033 có dự phòng theo envelope danh nghĩa chỉ 2 px. Đây không phải khoảng hở đo trên pad thật.',
                  'Xem crop có thêm 64 px ngữ cảnh; vẽ toàn bộ pad thực tế, kể cả phần vượt khung. Kiểm tra riêng tâm và đường bao hai pad.',
                  'actual_min_clearance_px âm chỉ có nghĩa đường bao đã xác nhận vượt khung crop; không phải kết luận BRIDGE.',
                  'Không tăng margin/đổi tọa độ hoặc nới gate trong công cụ này. Xem margin_2px_ROI_032_033.csv.', '',
                  '## Quy trình và giới hạn', '',
                  'Tâm thực tế trừ tâm danh nghĩa được đo trong hệ reference. Đường bao thực tế được đưa qua affine crop gốc để tính khoảng hở có dấu đến bốn cạnh.',
                  'H chỉ dùng bốn tâm lỗ đã xác nhận; SIFT giữ nguyên ngưỡng và ghi kết quả riêng. ROI overlay chưa phải xác nhận nội dung pad.',
                  'Annotation thủ công là đầu vào còn thiếu để phân biệt local matching báo sai với pad thực sự vượt khung. Chưa sửa bộ xác nhận hình học.',
                  'Các ảnh OK/BRIDGE dựa trên CSV nhãn người dùng; hai ảnh kiểm soát khác không được gán nhãn vật lý từ dự đoán mô hình.',
                  self.manifest.get('selection_note',''),
                  'Ảnh overlay: cyan = ROI cố định, xanh = đường bao pad do người dùng vẽ, vàng = tâm thực tế; không thể hiện nhãn cầu hàn.', '',
                  '## Tệp và bảo toàn', '',
                  f"Batch: `{self.batch}`", 'Manifest lưu SHA-256 ảnh gốc, reference, JSON ROI, mã căn chỉnh và các ảnh dẫn xuất. Mỗi lần mở kiểm tra lại checksum.',
                  'Nguồn/ROI/checkpoint/dữ liệu cũ chỉ đọc; báo cáo và annotation được lưu riêng trong batch mới.']
        (folder/'BAO_CAO_HIEU_CHUAN.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        return folder

    def _write_overlays(self, folder):
        for im in self.images:
            image = cv2.imread(str(self.batch/im['aligned_path']), cv2.IMREAD_COLOR)
            for roi in self.rois:
                polygon = np.rint(roi['polygon_xy']).astype(np.int32)
                cv2.polylines(image, [polygon], True, (255,200,0), 1)
            for pad in self.data['images'][im['id']]['pads'].values():
                if pad.get('polygon_xy'):
                    cv2.polylines(image,[np.rint(pad['polygon_xy']).astype(np.int32)],True,(0,220,0),2)
                if pad.get('center_xy'):
                    cv2.drawMarker(image,tuple(np.rint(pad['center_xy']).astype(int)),(0,255,255),cv2.MARKER_CROSS,14,2)
            cv2.imwrite(str(folder/(im['id']+'_manual_overlay.jpg')),image)

    def _write_contact_sheets(self, folder):
        tiles=[]
        for im in self.images:
            tile=cv2.imread(str(folder/(im['id']+'_manual_overlay.jpg')))
            tile=cv2.resize(tile,(600,600))
            cv2.rectangle(tile,(0,0),(599,54),(25,25,25),-1)
            cv2.putText(tile,im['id'],(10,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            cv2.putText(tile,f"SIFT {100*im['sift']['support_fraction']:.2f}% | geometry NOT YET CONFIRMED",(10,45),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,230,100),1)
            tiles.append(tile)
        while len(tiles)%2:tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(folder/'representative_images.jpg'),cv2.vconcat([cv2.hconcat(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
        reference=cv2.imread(self.manifest['reference_path'])
        rows=[]
        for roi in self.rois:
            if roi['id'] not in ('ROI_032','ROI_033'):continue
            panels=[]
            for im in [None]+self.images:
                context=self.images[0]['contexts'][roi['id']] if im is None else im['contexts'][roi['id']]
                x,y,xx,yy=context['box_xyxy']
                image=reference[y:yy,x:xx].copy() if im is None else cv2.imread(str(self.batch/context['path']))
                points=np.rint(np.asarray(roi['polygon_xy'])-[x,y]).astype(np.int32)
                cv2.polylines(image,[points],True,(255,200,0),1)
                for p in roi['pad_centers_xy']:
                    cv2.drawMarker(image,tuple(np.rint(np.asarray(p)-[x,y]).astype(int)),(255,200,0),cv2.MARKER_CROSS,10,1)
                # Square display padding does not alter any saved crop or annotation coordinates.
                scale=340/max(image.shape[:2]);small=cv2.resize(image,None,fx=scale,fy=scale)
                panel=np.full((410,360,3),30,np.uint8)
                oy=65+(340-small.shape[0])//2;ox=(360-small.shape[1])//2
                panel[oy:oy+small.shape[0],ox:ox+small.shape[1]]=small
                title='REFERENCE' if im is None else im['id']
                cv2.putText(panel,title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1)
                cv2.putText(panel,roi['id']+' | nominal margin 2 px',(8,45),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,230,100),1)
                panels.append(panel)
            rows.append(cv2.hconcat(panels))
        cv2.imwrite(str(folder/'ROI_032_033_reference_comparison.jpg'),cv2.vconcat(rows))


def prepare():
    """Fixed representative sources with explicit manual-label provenance."""
    from pcb_mobilenet_inspection import PcbMobileNetInspector, AlignmentVerificationError
    from pcb_bridge_hole_alignment import align_by_mounting_holes
    cv2.setNumThreads(4)
    base = PcbMobileNetInspector(predictor=object())  # No torch/checkpoint execution.
    ok_csv = ROOT/'datasets/pcb_pairs_v2/annotations/ok_labels_20261030_173020_155194_cd8dd348/labels_172.csv'
    bridge_csv = ROOT/'datasets/pcb_pairs_v2/annotations/manual_labels/bridge_candidates_20261030_203735_941265_121dd8ab/labels.csv'
    ok_rows = list(csv.DictReader(ok_csv.open(encoding='utf-8-sig', newline='')))
    ok_rows = [r for r in ok_rows if r['source_image']=='PCB_20261030_112412_269545.bmp']
    br_rows = list(csv.DictReader(bridge_csv.open(encoding='utf-8-sig', newline='')))
    br_rows = [r for r in br_rows if r['pcb']=='PCB_20261030_202700_960093']
    if len(ok_rows)!=43 or Counter(r['formal_label'] for r in ok_rows) != {'OK':43}:
        raise ValueError('OK source labels do not match expected human-confirmed 43 OK')
    if len(br_rows)!=43 or Counter(r['label'] for r in br_rows) != {'OK':38,'BRIDGE':5}:
        raise ValueError('BRIDGE labels changed; verify source selection first')
    cases = [
        ('datasets/pcb_pairs_v2/reference/capture_20261030_112412_268530_387c5a376067479688eb4cd91a4e2c16/PCB_20261030_112412_269545.bmp', 'OK: user-confirmed 43 OK', str(ok_csv)),
        ('datasets/pcb_pairs_v2/sources/BRIDGE/capture_20261030_202700_958413_b82d8c080b424d6f8e70bf0999f4c34e/PCB_20261030_202700_960093.bmp', 'BRIDGE: human labels 38 OK / 5 BRIDGE', str(bridge_csv)),
        ('results/mobilenet_camera_inspection/20261116_163405_718277_8ea20b8c/PCB_20261116_163405_719480.bmp', 'high-SIFT control; physical defect label unspecified', None),
        ('results/mobilenet_camera_inspection/20261117_163213_859540_c78114f1/PCB_20261117_163213_860755.bmp', 'low-SIFT control; physical defect label unspecified', None),
    ]
    doc = json.loads(base.roi_file.read_text(encoding='utf-8'))
    if len(base.rois)!=43 or len({r['id'] for r in base.rois})!=43:
        raise ValueError('Expected 43 unique original ROIs')
    protected_paths = [base.reference_path, base.roi_file, ok_csv, bridge_csv] + [ROOT/p for p,_,_ in cases]
    protected_paths += [ROOT/'src'/name for name in ['test_2.py','pcb_bridge_hole_alignment.py','pcb_mobilenet_inspection.py',
                        'pcb_bridge_roi_geometry_experiment.py','build_bridge_v2_candidates.py']]
    protected_paths += [ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt']
    protected = {str(p.resolve()):sha(p) for p in protected_paths}
    batch = REVIEWS/('review_'+stamp())
    batch.mkdir(parents=True, exist_ok=False)
    dump(batch/'protected_before.json',protected,True)
    images, failures = [], []
    for relative,role,labels in cases:
        source = ROOT/relative
        image = cv2.imread(str(source),0)
        if image is None:
            raise ValueError('Unreadable source: '+str(source))
        try:
            aligned, valid, reg = align_by_mounting_holes(image, base.reference, base.holes)
        except Exception as e:
            failures.append(dict(source=str(source),error=str(e),diagnostics=getattr(e,'diagnostics',{})))
            continue
        try:
            sift = base.verify_alignment(aligned)
        except AlignmentVerificationError as e:
            sift = e.metrics
        folder = batch/source.stem
        folder.mkdir()
        assets = []
        for name,array in [('pcb_aligned.png',aligned),('valid_mask.png',valid)]:
            p = folder/name
            if not cv2.imwrite(str(p),array):raise IOError(str(p))
            assets.append(dict(path=str(p.relative_to(batch)),sha256=sha(p)))
        context_boxes = {}
        for roi in base.rois:
            p = np.asarray(roi['polygon_xy'])
            lo = np.maximum(0,np.floor(p.min(axis=0)).astype(int)-64)
            hi = np.minimum(np.array(aligned.shape[::-1]),np.ceil(p.max(axis=0)).astype(int)+65)
            x,y = lo; xx,yy = hi
            name = roi['id']+'_context.png'
            path = folder/name
            if not cv2.imwrite(str(path),aligned[y:yy,x:xx]):raise IOError(str(path))
            assets.append(dict(path=str(path.relative_to(batch)),sha256=sha(path)))
            context_boxes[roi['id']] = dict(path=str(path.relative_to(batch)),box_xyxy=[int(v) for v in (x,y,xx,yy)],
                                           valid_fraction=float(np.mean(valid[y:yy,x:xx]==255)))
        images.append(dict(id=source.stem,source_path=str(source.resolve()),source_size=list(image.shape[::-1]),
                           source_sha256=sha(source),role=role,label_evidence_csv=labels,
                           registration=reg,sift=sift,aligned_path=str((folder/'pcb_aligned.png').relative_to(batch)),
                           assets=assets,contexts=context_boxes))
        print(source.name,'SIFT',round(100*sift['support_fraction'],2),flush=True)
    if failures:
        dump(batch/'alignment_failures.json',failures,True)
    if len(images)<3 or not all(any(k in im['role'] for im in images) for k in ('OK:','BRIDGE:','low-SIFT')):
        dump(batch/'PREPARATION_INCOMPLETE.json',dict(failures=failures,successful_sources=[im['id'] for im in images]),True)
        raise ValueError(f'Representative selection incomplete; no ready batch published. See {batch}')
    manifest = dict(schema_version=1,created_at=datetime.now().isoformat(),aligned_size=list(base.reference.shape[::-1]),
                    roi_file=str(base.roi_file),reference_path=str(base.reference_path),protected_files=protected,
                    pads=doc['pads'],rois=base.rois,images=images,alignment_failures=failures,
                    purpose='Manual calibration only; not permission for MobileNet inference',
                    selection_note='PCB_20261103_210907_934325 rejected: ambiguous bottom-right ring; no H. Earlier incomplete selection preserved in review_20261117_182852_250708_63488647. Selected human-labeled 20261030_202700 instead after four-center verification.',
                    context_padding_px=64,geometry_thresholds_changed=False)
    dump(batch/'manifest.json',manifest,True)
    store = ReviewStore(batch)
    store.save()
    report = store.export()
    unchanged = {p:sha(p)==digest for p,digest in protected.items()}
    dump(batch/'preservation_check.json',unchanged,True)
    if not all(unchanged.values()):raise ValueError('Source preservation check failed')
    print('BATCH',batch,flush=True)
    print('REPORT',report,flush=True)
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--batch',type=Path)
    parser.add_argument('--export',action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    batch = args.batch
    if batch is None:
        ready = sorted(p.parent for p in REVIEWS.glob('review_*/manifest.json'))
        if not ready:raise ValueError('No prepared batch. Run with --prepare first.')
        batch = ready[-1]
    if args.export:
        print(ReviewStore(batch).export())
        return
    from roi_pad_geometry_review_ui import launch
    launch(batch)


if __name__=='__main__':
    main()
