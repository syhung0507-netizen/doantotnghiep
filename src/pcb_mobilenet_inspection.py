"""Read-only reference/ROI inspection service used inside the original GUI."""

import csv
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from build_bridge_v2_candidates import mounting_holes, align_by_mounting_holes
from build_ok_v2_aligned_crops import ROI_FILE, crop_with_roi
from mobilenet_bridge_inference import MobileNetBridgePredictor

# Fixed physical rows in the approved 43-pair reference.
SAME_ROW_ROI_IDS = frozenset(f'ROI_{n:03}' for n in (
    *range(1, 7), *range(21, 28), 30, *range(37, 44),
))
ALL_ROI_IDS = frozenset(f'ROI_{n:03}' for n in range(1, 44))
SAME_COLUMN_ROI_IDS = frozenset({'ROI_028', 'ROI_029', 'ROI_031', 'ROI_034'})
BRIDGE_SCOPE_IDS = {
    'all_pairs': ALL_ROI_IDS,
    'same_row': SAME_ROW_ROI_IDS,
    'same_row_or_column': SAME_ROW_ROI_IDS | SAME_COLUMN_ROI_IDS,
}

class InspectionError(RuntimeError):
    def __init__(self,message,stage,output_dir):
        super().__init__(message)
        self.stage = stage
        self.output_dir = str(output_dir)


class AlignmentVerificationError(ValueError):
    """Carry failure metrics to report.json without accepting a failed alignment."""

    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics


def save_image(path, image):
    ok, data = cv2.imencode('.png',image)
    if not ok:
        raise RuntimeError('Không mã hóa được ảnh kết quả.')
    with path.open('xb') as stream:
        stream.write(data.tobytes())


def build_prediction_display(aligned, rois, predictions, *, expected_ids=ALL_ROI_IDS):
    """Draw and count the same complete, current set of ROI predictions."""
    expected = set(expected_ids)
    count = len(expected)
    if (not count or len(rois) != count or {r['id'] for r in rois} != expected or
            len(predictions) != count or {p['roi_id'] for p in predictions} != expected or
            any(p['label'] not in ('OK', 'BRIDGE') for p in predictions)):
        raise ValueError(f'Kết quả phải có đủ {count} ROI đúng phạm vi với nhãn OK/BRIDGE.')
    if aligned is None or aligned.ndim != 2 or not aligned.size:
        raise ValueError('Thiếu ảnh PCB đã căn chỉnh của lần chụp hiện tại.')
    by_id = {p['roi_id']: p for p in predictions}
    counts = {'OK': 0, 'BRIDGE': 0}
    marked = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    for roi in rois:
        row = by_id[roi['id']]
        counts[row['label']] += 1
        color = (0, 210, 0) if row['label'] == 'OK' else (0, 0, 255)
        polygon = np.rint(roi['polygon_xy']).astype(np.int32)
        cv2.polylines(marked, [polygon], True, color, 3, cv2.LINE_AA)
        x, y = np.rint(roi['center_xy']).astype(int)
        text = f'{roi["number"]}:{row["label"]}'
        position = (max(0, x-35), max(25, y+(-28 if roi['number'] % 2 else 35)))
        cv2.putText(marked, text, position, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(marked, text, position, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
    if counts['OK'] + counts['BRIDGE'] != count:
        raise ValueError(f'Tổng số OK và BRIDGE phải bằng {count}.')
    return marked, counts


class PcbMobileNetInspector:
    def __init__(self, predictor=None, roi_file=ROI_FILE, *, scope='all_pairs'):
        self.roi_file = Path(roi_file).resolve(strict=True)
        raw = self.roi_file.read_bytes()
        self.roi_sha = hashlib.sha256(raw).hexdigest()
        document = json.loads(raw.decode('utf-8'))
        self.rois = document['rois']
        expected = [f'ROI_{i:03}' for i in range(1,44)]
        if len(self.rois)!=43 or sorted(r['id'] for r in self.rois)!=expected:
            raise ValueError('Bộ JSON phải có đúng 43 ROI duy nhất, ROI_001…ROI_043.')
        self.rois.sort(key=lambda r:r['number'])
        if scope not in BRIDGE_SCOPE_IDS:
            raise ValueError(f'Phạm vi cầu hàn không được hỗ trợ: {scope}')
        self.scope = scope
        self.active_ids = BRIDGE_SCOPE_IDS[scope]
        self.active_rois = [r for r in self.rois if r['id'] in self.active_ids]
        root = Path(__file__).resolve().parents[1]
        self.reference_path = root/document['source_image']
        data = self.reference_path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=document['source_sha256']:
            raise ValueError('Ảnh reference không khớp checksum đã phê duyệt.')
        self.reference = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
        if self.reference is None or self.reference.shape!=(2467,2467):
            raise ValueError('Ảnh reference không đúng 2467×2467.')
        for roi in self.rois:
            matrix = np.asarray(roi['source_to_crop_affine'],np.float64)
            polygon = np.asarray(roi['polygon_xy'],np.float64)
            size = roi['crop_size']
            if (matrix.shape!=(2,3) or polygon.shape!=(4,2) or
                not np.isfinite(matrix).all() or not np.isfinite(polygon).all() or
                polygon.min()<0 or polygon.max()>=2467 or
                not 2<=size['width']<=4096 or not 2<=size['height']<=4096):
                raise ValueError(f'ROI không hợp lệ: {roi["id"]}')
            mapped = polygon@matrix[:,:2].T+matrix[:,2]
            target = np.array([[0,0],[size['width']-1,0],
                [size['width']-1,size['height']-1],[0,size['height']-1]])
            if not np.allclose(mapped,target,atol=.02):
                raise ValueError(f'Polygon và ma trận ROI không khớp: {roi["id"]}')
        self.holes, _ = mounting_holes(self.reference)
        # Independent orientation/content check excludes solder domes and hole rings.
        self.scale = 1000/2467
        mask = np.full(self.reference.shape,255,np.uint8)
        mask[:50]=mask[-50:]=0; mask[:,:50]=mask[:,-50:]=0
        for pad in document['pads']:
            cv2.circle(mask,tuple(np.rint(pad['center_xy']).astype(int)),pad['radius_px']+40,0,-1)
        for point in self.holes:
            cv2.circle(mask,tuple(np.rint(point).astype(int)),180,0,-1)
        self.feature_mask = cv2.resize(mask,(1000,1000),interpolation=cv2.INTER_NEAREST)
        self.sift = cv2.SIFT_create(nfeatures=3500)
        self.ref_keys,self.ref_desc = self.sift.detectAndCompute(self._feature_image(self.reference),self.feature_mask)
        if self.ref_desc is None:
            raise ValueError('Reference không có đủ đặc trưng để xác nhận hướng PCB.')
        self.predictor = predictor if predictor is not None else MobileNetBridgePredictor()

    def _feature_image(self,image):
        small = cv2.resize(image,(1000,1000),interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(2,(8,8)).apply(small)

    def verify_alignment(self,aligned):
        keys,desc = self.sift.detectAndCompute(self._feature_image(aligned),self.feature_mask)
        if desc is None:
            metrics = dict(keypoints=len(keys), reference_keypoints=len(self.ref_keys),
                matches=0, supported_matches=0, support_fraction=0., median_supported_error_px=None,
                solder_regions_excluded=True, passed=False,
                thresholds=dict(min_supported_matches=12, min_support_fraction=.45,
                    max_supported_distance_px=20, max_median_supported_error_px=12),
                failed_conditions=['no_descriptors'])
            logging.getLogger(__name__).warning('PCB SIFT verification failed: %s', json.dumps(metrics))
            raise AlignmentVerificationError('Không xác nhận được hướng/độ khớp PCB sau căn chỉnh. '
                'matches=0, supported=0, ratio=0.00%, median=n/a.', metrics)
        pairs = cv2.BFMatcher().knnMatch(desc,self.ref_desc,k=2)
        unique = {}
        for pair in pairs:
            if len(pair)==2 and pair[0].distance<.75*pair[1].distance:
                match=pair[0]
                if match.trainIdx not in unique or match.distance<unique[match.trainIdx].distance:
                    unique[match.trainIdx]=match
        distances = [np.linalg.norm(np.array(keys[m.queryIdx].pt)-self.ref_keys[m.trainIdx].pt)/self.scale for m in unique.values()]
        supported = [d for d in distances if d<=20]
        fraction = len(supported)/max(1,len(distances))
        median = float(np.median(supported)) if supported else None
        failed = []
        if len(supported)<12:
            failed.append('supported_matches_below_12')
        if fraction<.45:
            failed.append('support_fraction_below_0.45')
        if median is not None and median>12:
            failed.append('median_supported_error_above_12px')
        metrics = dict(keypoints=len(keys), reference_keypoints=len(self.ref_keys),
            matches=len(distances), supported_matches=len(supported), support_fraction=fraction,
            median_supported_error_px=median, solder_regions_excluded=True, passed=not failed,
            thresholds=dict(min_supported_matches=12, min_support_fraction=.45,
                max_supported_distance_px=20, max_median_supported_error_px=12),
            failed_conditions=failed)
        if failed:
            logging.getLogger(__name__).warning('PCB SIFT verification failed: %s', json.dumps(metrics))
            median_text = f'{median:.2f}px' if median is not None else 'n/a'
            raise AlignmentVerificationError('PCB chưa khớp đủ đặc trưng mạch/chữ in; không đưa ra kết luận. '
                f'matches={len(distances)}, supported={len(supported)}, ratio={fraction:.2%}, median={median_text}.', metrics)
        return metrics

    def inspect(self,source_path,output_dir,progress=lambda text:None,snapshot_metadata=None):
        folder=Path(output_dir)
        count = len(self.active_ids)
        report=dict(success=False,mobilenet_v2=True,expected_roi_count=count,executed_roi_count=0,
            inspection_scope=self.scope, active_roi_ids=sorted(self.active_ids),
            skipped_roi_ids=sorted(ALL_ROI_IDS-self.active_ids),
            counts=None,predictions=[],source_path=str(source_path),snapshot=snapshot_metadata,
            roi_file=str(self.roi_file),roi_sha256=self.roi_sha,model=self.predictor.metadata)
        stage='alignment'
        try:
            progress('Đang căn chỉnh PCB theo 4 lỗ vít…')
            source=cv2.imdecode(np.fromfile(str(source_path),np.uint8),cv2.IMREAD_GRAYSCALE)
            if source is None:
                raise ValueError('Không đọc được ảnh camera đã lưu.')
            aligned,valid,registration=align_by_mounting_holes(source,self.reference,self.holes)
            save_image(folder/'pcb_aligned.png',aligned)
            save_image(folder/'valid_pixel_mask.png',valid)
            report['registration']=registration
            report['alignment_verification']=self.verify_alignment(aligned)
            stage='roi'
            progress(f'Đang cắt và kiểm tra đủ {count} ROI…')
            (folder/'crops').mkdir(exist_ok=False)
            crops=[]
            if len(self.active_rois)!=count or {r['id'] for r in self.active_rois}!=self.active_ids:
                raise ValueError('Danh sách ROI đang kiểm tra không khớp phạm vi đã chọn.')
            for roi in self.active_rois:
                coverage=crop_with_roi(valid,roi,nearest=True)
                if float(np.mean(coverage==255))<.999:
                    raise ValueError(f'{roi["id"]}: thiếu vùng ảnh nguồn, không kiểm tra PCB.')
                crop=crop_with_roi(aligned,roi)
                if crop.shape!=(roi['crop_size']['height'],roi['crop_size']['width']) or not crop.size:
                    raise ValueError(f'{roi["id"]}: kích thước crop không đúng.')
                crops.append(crop)
                save_image(folder/'crops'/f'{roi["id"]}.png',crop)
            stage='inference'
            progress(f'MobileNetV3-Small đang kiểm tra {count} cặp…')
            predictions=self.predictor.predict(crops)
            if len(predictions)!=count or any(p.get('label') not in ('OK','BRIDGE') for p in predictions):
                raise ValueError(f'Mô hình không trả đủ {count} nhãn OK/BRIDGE.')
            if any(not np.isfinite([p['probability_ok'],p['probability_bridge'],p['confidence']]).all() for p in predictions):
                raise ValueError('Xác suất mô hình không hợp lệ.')
            rows=[dict(prediction, roi_id=roi['id']) for roi,prediction in zip(self.active_rois,predictions)]
            marked,counts=build_prediction_display(aligned,self.active_rois,rows,expected_ids=self.active_ids)
            stage='output'
            save_image(folder/'roi_predictions.png',marked)
            with (folder/'predictions.csv').open('x',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            report.update(success=True,executed_roi_count=count,predictions=rows,
                counts=counts)
            with (folder/'report.json').open('x',encoding='utf-8') as stream:
                json.dump(report,stream,ensure_ascii=False,indent=2)
            return dict(report=report,preview_image=marked,aligned_image=aligned,output_dir=str(folder))
        except Exception as exc:
            if isinstance(exc, AlignmentVerificationError):
                report['alignment_verification'] = exc.metrics
            report.update(success=False,counts=None,predictions=[],error=str(exc),stage=stage)
            # Never publish a partial set as a completed classification.
            if not (folder/'report.json').exists():
                with (folder/'report.json').open('x',encoding='utf-8') as stream:
                    json.dump(report,stream,ensure_ascii=False,indent=2)
            raise InspectionError(str(exc),stage,folder) from exc
