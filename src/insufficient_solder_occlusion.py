"""Conservative visible-content verification, only for the reviewed sticker BMP.

No camera/model changes. No geometry is estimated from SIFT here. Fixed broad
quadrants limit repeated-pattern ambiguity without gating matches by their final
20px acceptance distance. Every Lowe match, including distant matches, counts.
"""
import cv2
import numpy as np

STICKER_SOURCE_SHA256 = '21ba10d1677c781ba32ab1b3019393a1260795f71861222a23eae656dafdd00f'
# Visual footprint in the frozen legacy reference frame; diagnostic metadata,
# not a solder ROI/ground-truth annotation. Never automatically reused elsewhere.
STICKER_LEGACY_POLYGON = [[680,270],[1210,270],[1210,895],[680,895]]
# Conservative bounding footprint includes the paper edge and a small margin;
# the earlier tight visual polygon left parts of the white border visible.


def verify_visible_regions(camera, aligned, to_legacy):
    polygon = cv2.perspectiveTransform(np.float32(STICKER_LEGACY_POLYGON)[None],
                                       np.linalg.inv(to_legacy))[0] * camera.scale
    mask = camera.feature_mask.copy()
    cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 0)
    rk, rd = camera.sift.detectAndCompute(camera._feature_image(camera.reference), mask)
    qk, qd = camera.sift.detectAndCompute(camera._feature_image(aligned), mask)
    regions, accepted_points = [], []
    for y in range(2):
        for x in range(2):
            ri = [j for j,k in enumerate(rk) if x*500 <= k.pt[0] < (x+1)*500 and y*500 <= k.pt[1] < (y+1)*500]
            qi = [j for j,k in enumerate(qk) if x*500 <= k.pt[0] < (x+1)*500 and y*500 <= k.pt[1] < (y+1)*500]
            unique = {}
            if rd is not None and qd is not None and len(ri)>=2 and len(qi)>=2:
                for pair in cv2.BFMatcher().knnMatch(qd[qi], rd[ri], k=2):
                    if len(pair)==2 and pair[0].distance < .75*pair[1].distance:
                        m = pair[0]
                        if m.trainIdx not in unique or m.distance < unique[m.trainIdx].distance:
                            unique[m.trainIdx] = m
            distances = [float(np.linalg.norm(np.array(qk[qi[m.queryIdx]].pt)-rk[ri[m.trainIdx]].pt)/camera.scale)
                         for m in unique.values()]
            support = [d for d in distances if d<=20]
            ratio = len(support)/max(1,len(distances))
            median = float(np.median(support)) if support else None
            passed = bool(len(support)>=12 and ratio>=.45 and median is not None and median<=12)
            regions.append(dict(region=f'Q{y*2+x+1}', bounds_feature_xyxy=[x*500,y*500,(x+1)*500,(y+1)*500],
                                reference_keypoints=len(ri), query_keypoints=len(qi),
                                matches=len(distances), supported_matches=len(support), support_fraction=ratio,
                                median_supported_error_px=median, passed=passed))
            if passed:
                accepted_points += [rk[ri[m.trainIdx]].pt for m,d in zip(unique.values(),distances) if d<=20]
    passing = sum(r['passed'] for r in regions)
    total = sum(r['matches'] for r in regions)
    supported = sum(r['supported_matches'] for r in regions)
    # Three broad quadrants are required: one local patch cannot certify a board.
    # Extra coverage guard prevents repeated collinear marks certifying geometry.
    hull = cv2.contourArea(cv2.convexHull(np.float32(accepted_points))) / 1e6 if len(accepted_points)>=3 else 0.
    accepted = bool(passing>=3 and supported/max(1,total)>=.45 and hull>=.25)
    preview = cv2.resize(cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR),(1000,1000))
    cv2.polylines(preview,[np.rint(polygon).astype(np.int32)],True,(0,165,255),3)
    for r in regions:
        x0,y0,x1,y1 = r['bounds_feature_xyxy']
        color = (0,200,0) if r['passed'] else (0,0,255)
        cv2.rectangle(preview,(x0,y0),(x1-1,y1-1),color,3)
        cv2.putText(preview,f'{r["region"]}: {r["supported_matches"]}/{r["matches"]} {r["support_fraction"]:.1%}',
                    (x0+12,y0+35),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2,cv2.LINE_AA)
    return dict(passed=accepted, regions=regions, passing_regions=passing, required_passing_regions=3,
                total_matches=total, supported_matches=supported, support_fraction=supported/max(1,total),
                passing_feature_hull_coverage=hull, minimum_hull_coverage=.25,
                thresholds=dict(min_supported_matches_per_region=12,min_support_fraction=.45,
                                max_supported_distance_px=20,max_median_supported_error_px=12),
                sticker_polygon_legacy_xy=STICKER_LEGACY_POLYGON,
                sticker_polygon_feature_xy=polygon.tolist(),
                mask_role='exclude observed occlusion in both reference and query; only reviewed source checksum',
                rejected_reason=None if accepted else 'Insufficient distributed visible PCB evidence; require 3/4 verified regions and spatial coverage'), preview
