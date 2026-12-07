"""Read-only count-threshold ablation of the GUI direct-SIFT reference mode."""
import argparse
from collections import Counter
from datetime import datetime
import inspect
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import numpy as np

import experiment_pcb_direct_sift as sift
import pcb_sift_reference_experiment as gui
from bridge_alignment_4holes_4pads import frame
from pcb_mobilenet_inspection import PcbMobileNetInspector
from pcb_insufficient_solder_camera_inspection import CONFIG


ROOT = sift.ROOT
BASE = dict(sift.LIMITS)
CONFIGS = {name: dict(BASE, min_matches=math.ceil(BASE['min_matches']*factor),
                     min_inliers=math.ceil(BASE['min_inliers']*factor))
           for name, factor in [('original', 1), ('reduce15', .85), ('reduce30', .7)]}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Optional latest-N smoke run; default all verified captures.')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    out = ROOT/'results/sift_count_threshold_experiment'/(
        datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    # This does not instantiate a classifier or load any checkpoint.
    inspector = PcbMobileNetInspector(predictor=object(), scope='same_row_or_column')
    inspector.solder_inspector = SimpleNamespace(config=sift.load(CONFIG))
    reference_path, ref, rois, projected, old_to_new, transfer, _ = gui.reference_assets()
    if projected is None or old_to_new is None:
        raise ValueError('Cannot project the unchanged approved 25 ROI into the active reference.')
    detector, clahe = gui.sift_tools()
    protected = [ROOT/'src/test_2.py', Path(sift.__file__), Path(gui.__file__), sift.ROI_FILE,
                 sift.NEW, reference_path, inspector.reference_path, CONFIG]
    hashes = {str(p): sift.sha(p.read_bytes()) for p in protected}
    inventory, skipped = [], []
    for name in ('mobilenet_camera_inspection', 'sift_new_reference_gui_experiment', 'auto_rotation_gui_experiment'):
        for metadata in sorted((ROOT/'results'/name).glob('*/report.json')):
            doc = sift.load(metadata)
            source = doc.get('source_path')
            snapshot = doc.get('snapshot')
            if not source or not snapshot:
                skipped.append(dict(report=str(metadata), reason='missing top-level source_path/snapshot'))
                continue
            path = Path(source)
            if path.suffix.lower() != '.bmp' or path.resolve().parent != metadata.parent.resolve():
                skipped.append(dict(report=str(metadata), reason='not an original BMP in this capture directory'))
                continue
            inventory.append((snapshot['snapshot_at'], path))
    inventory = sorted({str(p.resolve()): (t, p) for t, p in inventory}.values())
    if args.limit:
        inventory = inventory[-args.limit:]
    sift.save_json(out/'thresholds.json', dict(configurations=CONFIGS,
        rounding='ceil: 24 -> 21 -> 17; inlier ratio stays 0.35',
        reference=str(reference_path), reference_transfer=transfer,
        query_max_side=2000, reference_max_side=1100, nfeatures=8500,
        clahe=dict(clipLimit=2, tileGridSize=[8, 8]), ransac=dict(maxIters=5000, confidence=.999),
        current_functions={f.__name__: inspect.getsource(f) for f in (
            sift.projected_geometry, gui.verify_roi_geometry, gui.verify_fixed_roi_context,
            gui.verify_missing_bridge_pads, gui.prediction_crops)},
        source_sha256=hashes, skipped_reports=skipped,
        note='Direct SIFT new-reference mode, Auto Rotation OFF. No classifier is run. '
             'The old hole+45% support mode is documented, not altered or substituted.'))
    rows, roi_rows, image_rows = [], [], []
    centers = sift.points(old_to_new, [r['center_xy'] for r in rois])
    for number, (taken, path) in enumerate(inventory, 1):
        folder = out/(path.stem+'_'+sift.sha(str(path).encode())[:6])
        folder.mkdir()
        image, digest = frame(path)
        image_rows.append(dict(image=path.name, source_path=str(path), sha256=digest,
                               snapshot_at=taken, pixel_sha256=sift.sha(image.tobytes())))
        query = sift.Features(image, 2000, detector, clahe)
        # Cache only feature matching. RANSAC still runs identically under each configuration.
        pair = sift.ratio_matches(query, ref)
        original_matcher = sift.ratio_matches
        panels, matrices, geometry_cache = [], {}, {}
        try:
            sift.ratio_matches = lambda q, r: pair
            for name, limits in CONFIGS.items():
                sift.LIMITS.clear()
                sift.LIMITS.update(limits)
                cv2.setRNGSeed(42)
                report, H, matches, mask = sift.register(query, ref)
                geometry = dict(passed=False, reason='No homography')
                max_error = None
                if H is not None:
                    matrices[name] = H
                    if mask is not None and mask.any():
                        a = np.float64([query.keys[m.queryIdx].pt for m, yes in zip(matches, mask) if yes])
                        b = np.float64([ref.keys[m.trainIdx].pt for m, yes in zip(matches, mask) if yes])
                        normal = ref.scale @ H @ np.linalg.inv(query.scale)
                        max_error = float(np.linalg.norm(sift.points(normal, a)-b, axis=1).max())
                    cache_key = H.tobytes()
                    if cache_key not in geometry_cache:
                        try:
                            sift.mapped_rois(projected, np.linalg.inv(H), image.shape)
                            to_old = np.linalg.solve(old_to_new, H)
                            geometry = gui.verify_roi_geometry(image, to_old, transfer, inspector, rois)
                            gui.verify_missing_bridge_pads(path, to_old, geometry, dict(
                                snapshot=sift.load(path.parent/'report.json')['snapshot'],
                                sift_status='PASS', source_to_reference=H.tolist()), rois, inspector)
                            # Keep the GUI's full source coverage test for every actual crop.
                            if geometry['passed']:
                                gui.prediction_crops(image, to_old, rois)
                        except (ValueError, KeyError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                            geometry = dict(passed=False, reason=str(exc))
                        geometry_cache[cache_key] = geometry
                    geometry = geometry_cache[cache_key]
                final = 'PASS' if report['status']=='PASS' and geometry['passed'] else (
                    'UNCERTAIN' if report['status']=='PASS' else report['status'])
                row = dict(image=path.name, config=name, sift_status=report['status'], final_status=final,
                    matches=report['mutual_matches'], inliers=report['inliers'],
                    inlier_ratio=report['inlier_ratio'], median_error_feature_px=report['median_px'],
                    p90_error_feature_px=report['p90_px'], maximum_error_feature_px=max_error,
                    geometry_pass=geometry['passed'], orientation=report['orientation'],
                    reason=report['reason'] if report['status']!='PASS' else geometry.get('reason',''),
                    roi_delta_median_source_px=None, roi_delta_max_source_px=None,
                    context_median_reference_px=geometry.get('context',{}).get('median_residual_px'))
                if H is not None and 'original' in matrices:
                    base_points = sift.points(np.linalg.inv(matrices['original']), centers)
                    candidate = sift.points(np.linalg.inv(H), centers)
                    distances = np.linalg.norm(candidate-base_points, axis=1)
                    row.update(roi_delta_median_source_px=float(np.median(distances)),
                               roi_delta_max_source_px=float(distances.max()))
                    roi_rows.extend(dict(image=path.name, config=name, roi_id=r['id'],
                        delta_vs_original_source_px=float(d), source_x=float(p[0]), source_y=float(p[1]))
                        for r, d, p in zip(rois, distances, candidate))
                rows.append(row)
                sift.save_json(folder/f'{name}.json', dict(metrics=row, sift=report, geometry=geometry,
                               H=H.tolist() if H is not None else None))
                if H is not None:
                    aligned = cv2.warpPerspective(image, H, ref.image.shape[::-1])
                    view = sift.overlay(aligned, projected, f'{name}: {final}', final!='PASS')
                else:
                    view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                panel = cv2.resize(view, (650, 650))
                cv2.rectangle(panel, (0,0),(650,54),(20,20,20),-1)
                cv2.putText(panel, f'{name}: {final} | n={report["inliers"]}', (8,24),0,.65,(255,255,255),1)
                cv2.putText(panel, f'ratio={report["inlier_ratio"]:.3f}', (8,47),0,.6,(255,255,255),1)
                panels.append(panel)
            sift.save_image(folder/'comparison.jpg', np.hstack(panels))
            sift.save_image(folder/'matching.jpg', sift.match_image(query, ref, pair[0], mask))
        finally:
            sift.ratio_matches = original_matcher
            sift.LIMITS.clear()
            sift.LIMITS.update(BASE)
        if number % 5 == 0 or number==len(inventory):
            print(f'{number}/{len(inventory)} '+str(Counter((r['config'],r['final_status']) for r in rows)),flush=True)
    sift.save_csv(out/'images.csv', image_rows)
    sift.save_csv(out/'per_image.csv', rows)
    if roi_rows:
        sift.save_csv(out/'per_roi.csv', roi_rows)
    assert all(sift.sha(Path(p).read_bytes())==h for p,h in hashes.items())
    assert all(sift.sha(Path(r['source_path']).read_bytes())==r['sha256'] for r in image_rows)
    summarize(out, rows)


def summarize(out, rows):
    baseline = {r['image']: r for r in rows if r['config']=='original'}
    lines = ['# Thử nghiệm giảm số matches/inlier SIFT', '',
        f'Tập ảnh: {len(baseline)} BMP camera xác minh bằng metadata và checksum pixel. '
        'Dùng đúng reference mới của GUI, Auto Rotation tắt. Không chạy mô hình phân loại.', '',
        'Chỉ giảm số lượng tối thiểu 24 → 21 → 17 (làm tròn lên). Inlier ratio 35%, '
        'Lowe 0,75, RANSAC 3 px, median 2 px, P90 3 px, phân bố và kiểm tra 25 ROI giữ nguyên.', '',
        '| Cấu hình | SIFT PASS | Cuối PASS | FAIL | UNCERTAIN | PASS mới | SIFT PASS mới nhưng hình học chưa đạt |',
        '|---|---:|---:|---:|---:|---:|---:|']
    changes, statistics = [], []
    for name in CONFIGS:
        group = [r for r in rows if r['config']==name]
        counts = Counter(r['final_status'] for r in group)
        new = [r for r in group if r['final_status']=='PASS' and baseline[r['image']]['final_status']!='PASS']
        unsafe = [r for r in group if r['sift_status']=='PASS' and not r['geometry_pass']
                  and baseline[r['image']]['sift_status']!='PASS']
        accepted = [r for r in group if r['final_status']=='PASS']
        stats = dict(config=name, images=len(group), sift_pass=sum(r['sift_status']=='PASS' for r in group),
                     final_pass=len(accepted), fail=counts['FAIL'], uncertain=counts['UNCERTAIN'],
                     new_final_pass=len(new), new_sift_pass_geometry_untrusted=len(unsafe))
        for key in ('inliers', 'inlier_ratio', 'median_error_feature_px', 'maximum_error_feature_px',
                    'roi_delta_max_source_px'):
            values = [float(r[key]) for r in accepted if r[key] is not None and r[key]!='']
            stats[key+'_median_on_pass'] = float(np.median(values)) if values else None
            stats[key+'_max_on_pass'] = max(values) if values else None
        statistics.append(stats)
        lines.append(f'| {name} | {sum(r["sift_status"]=="PASS" for r in group)} | {counts["PASS"]} | '
                     f'{counts["FAIL"]} | {counts["UNCERTAIN"]} | {len(new)} | {len(unsafe)} |')
        for r in group:
            if r['final_status']!=baseline[r['image']]['final_status'] or r in unsafe:
                changes.append(dict(r, baseline_status=baseline[r['image']]['final_status'],
                    classification='NEW_SIFT_PASS_GEOMETRY_UNTRUSTED' if r in unsafe else 'STATUS_CHANGED'))
    if changes and not (out/'changed_cases.csv').exists():
        sift.save_csv(out/'changed_cases.csv', changes)
    stats_path = out/'summary_statistics.csv'
    if not stats_path.exists():
        sift.save_csv(stats_path, statistics)
    lines += ['', '## Giới hạn và kết luận', '',
        'Median/P90/maximum reprojection error đo trên lưới đặc trưng reference cạnh dài 1100 px; '
        'maximum là thông tin chẩn đoán, không thêm điều kiện lọc mới. '
        'Sai lệch ROI trong CSV là chênh lệch phép chiếu so với cấu hình gốc trên ảnh camera, '
        'không phải sai số so với tâm pad thật. Khi cấu hình gốc không tính được H, để trống.', '',
        'Không có ground truth tâm pad cho toàn bộ tập nên không thể khẳng định không tăng căn chỉnh sai. '
        'PASS nghĩa là đạt các kiểm tra hiện hành, không phải đã được duyệt thủ công. '
        'Nếu không có PASS mới, giữ cấu hình gốc. Nếu có PASS mới, cần duyệt overlay và vị trí pad trước khi đề xuất áp dụng.', '',
        'Ngưỡng cũ của chế độ lỗ vít + xác nhận nội dung (không phải direct SIFT): Lowe 0,75, '
        'ít nhất 12 location-support matches, tỷ lệ 45%, sai lệch hỗ trợ ≤20 px, median ≤12 px. '
        'Các ngưỡng này tiếp tục được giữ nguyên nếu bộ kiểm chứng ROI gọi tới.', '',
        'Checksum ảnh nguồn, reference, ROI, các module pipeline và GUI đã kiểm tra nguyên vẹn. '
        'Không nạp hoặc ghi checkpoint, không sửa dataset.', '',
        '[Từng ảnh](per_image.csv) · [Ngưỡng và mã kiểm chứng hiện hành](thresholds.json) · '
        '[Nguồn camera](images.csv) · [Sai lệch ROI](per_roi.csv) · [Thống kê tổng hợp](summary_statistics.csv)', '']
    lines += ['## Các ảnh PASS mới', '',
              '| Ảnh | Cấu hình | Inlier | Tỷ lệ | Median / Max error (feature px) | Lệch ROI tối đa so với gốc (camera px) |',
              '|---|---|---:|---:|---|---:|']
    for r in changes:
        if r['final_status']=='PASS':
            lines.append(f'| {r["image"]} | {r["config"]} | {r["inliers"]} | {float(r["inlier_ratio"]):.3f} | '
                         f'{r["median_error_feature_px"]} / {r["maximum_error_feature_px"]} | '
                         f'{r["roi_delta_max_source_px"]} |')
    lines += ['', 'Giá trị inlier bằng 0 khi không vượt min_matches nghĩa là RANSAC chưa được chạy, '
              'không phải đo được 0 inlier. Sai lệch ROI để trống khi thiếu phép biến đổi đối chiếu.', '']
    (out/'BAO_CAO.md').write_text('\n'.join(lines), encoding='utf-8')
    print('DONE '+str(out), flush=True)


if __name__=='__main__':
    run()
