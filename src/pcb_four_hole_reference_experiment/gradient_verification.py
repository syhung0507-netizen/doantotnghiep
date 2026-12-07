"""Unchanged non-feature gradient check copied from the existing GUI context verifier. No SIFT or robust estimator."""
import cv2
import numpy as np

def verify_fixed_roi_context(reference, aligned, feature_mask, rois, *, support_radius=350):
    """Check the fixed warp using distributed, non-solder gradient patches."""
    def gradient(image):
        small = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        smooth = cv2.GaussianBlur(small, (5, 5), 1.2)
        return np.clip(cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
                                    cv2.Sobel(smooth, cv2.CV_32F, 0, 1)), 0, 180)

    ref, query = gradient(reference), gradient(aligned)
    mask = cv2.resize(feature_mask, ref.shape[::-1], interpolation=cv2.INTER_NEAREST)
    def measure(radius, centers, step):
        search = 20
        border = radius+search
        controls = []
        for y in range(border+9, ref.shape[0]-border-9, step):
            for x in range(border+9, ref.shape[1]-border-9, step):
                if centers is not None and np.min(np.linalg.norm(centers-[2*x, 2*y], axis=1)) > support_radius:
                    continue
                delta = match(x, y, radius, search, border)
                if delta is not None:
                    controls.append((2*x, 2*y, delta))
        return np.asarray(controls, np.float64).reshape(-1, 3)

    def match(x, y, radius, search, border):
        template = ref[y-radius:y+radius+1, x-radius:x+radius+1]
        visible = mask[y-radius:y+radius+1, x-radius:x+radius+1] > 0
        if visible.mean() < .75 or template[visible].std() < 13:
            return None
        window = query[y-border:y+border+1, x-border:x+border+1]
        score = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED, mask=visible.astype(np.uint8))
        score[~np.isfinite(score)] = -1
        _, peak, _, (u, v) = cv2.minMaxLoc(score)
        score[max(0, v-4):v+5, max(0, u-4):u+5] = -1
        if peak >= .55 and peak-score.max() >= .09 and 0 < u < 2*search and 0 < v < 2*search:
            return float(2*np.hypot(u-search, v-search))
        return None

    evidence = measure(26, None, 24)
    support = evidence[evidence[:, 2] <= 20]
    quadrants = (support[:, 0] >= reference.shape[1]/2).astype(int) + 2*(
        support[:, 1] >= reference.shape[0]/2).astype(int)
    counts = np.bincount(quadrants, minlength=4)
    fraction = len(support)/max(1, len(evidence))
    median = float(np.median(evidence[:, 2])) if len(evidence) else None
    uncovered = []
    nearest = {}
    for r in rois:
        distances = np.linalg.norm(support[:, :2]-r['center_xy'], axis=1)
        distance = float(distances.min()) if len(distances) else None
        nearest[r['id']] = distance
        if distance is None or distance > support_radius:
            uncovered.append(r['id'])
    additional = {}
    if uncovered and len(support) >= 20 and fraction >= .65 and counts.min() >= 3 and median <= 12:
        centers = {r['id']: r['center_xy'] for r in rois if r['id'] in uncovered}
        local = measure(16, np.asarray(list(centers.values())), 18)
        for roi_id, center in centers.items():
            distance = np.linalg.norm(local[:, :2]-center, axis=1)
            near = local[distance <= support_radius]
            accepted = near[near[:, 2] <= 20]
            additional[roi_id] = dict(matches=len(near), support=len(accepted))
            if len(accepted) >= 2 and len(accepted)/len(near) >= .65:
                uncovered.remove(roi_id)
    distributed_pass = bool(len(support) >= 20 and fraction >= .65 and counts.min() >= 3
                            and median is not None and median <= 12)
    passed = distributed_pass and not uncovered
    reason = ''
    if not passed:
        median_text = f'{median:.2f} px' if median is not None else 'chưa đo được'
        reason = (f'Đối chiếu vùng mạch cố định chưa đạt: {len(support)}/{len(evidence)} điểm hỗ trợ, '
                  f'median {median_text}, điểm hỗ trợ theo góc {counts.tolist()}.')
        if uncovered:
            reason += ' Thiếu điểm gần '+', '.join(uncovered)+'.'
    return dict(passed=passed, distributed_pass=distributed_pass, reason=reason,
                support_count=len(support), match_count=len(evidence),
                support_fraction=fraction, median_residual_px=median, quadrant_counts=counts.tolist(),
                nearest_support_px=nearest, additional_context=additional, uncovered_roi_ids=uncovered,
                thresholds=dict(min_support=20, min_fraction=.65, min_per_quadrant=3,
                                max_median_px=12, max_support_error_px=20, max_roi_distance_px=support_radius))
