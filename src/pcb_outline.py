"""Offline PCB outline experiment; no camera/SDK imports or solder inspection."""
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode: {path}")
    return image


def write_image(path, image):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Could not encode: {path}")
    encoded.tofile(str(path))


def _cyclic_corners(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    return np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)


def order_corners(points):
    """TL, TR, BR, BL; reject degenerate or ambiguous, strongly rotated boards.

    This labels corners in image coordinates, not the physical orientation of
    the board. Reference-image verification below checks that distinction.
    """
    points = np.asarray(points, np.float32)
    if points.size != 8 or not np.isfinite(points).all():
        raise ValueError("Four finite corner coordinates are required.")
    points = _cyclic_corners(points)
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 16:
        raise ValueError("Corners are repeated, collinear or do not form a convex board.")
    sides = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(sides, axis=1)
    expected = np.float32([[1, 0], [0, 1], [-1, 0], [0, -1]])
    if lengths.min() < 4 or np.any(np.sum(sides / lengths[:, None] * expected, axis=1)
                                  < np.cos(np.radians(25))):
        raise ValueError("Corner order is ambiguous: expected a board rotated by less than 25 degrees.")
    return points


def _rectification_geometry(image, corners, output_size):
    """Shared preselection/rectification checks; keep the original limits."""
    points = order_corners(corners)
    h, w = image.shape[:2]
    if (points.min() < 0 or points[:, 0].max() > w-1 or points[:, 1].max() > h-1):
        raise ValueError("At least one board corner is outside the original image.")
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if output_size is None:
        output_size = (int(round(max(lengths[0], lengths[2])))+1,
                       int(round(max(lengths[1], lengths[3])))+1)
    if (len(output_size) != 2 or any(not isinstance(v, (int, np.integer)) for v in output_size)
            or not all(32 <= v <= 12000 for v in output_size)
            or np.prod(output_size) > 40_000_000):
        raise ValueError("Invalid output size; dimensions must be 32..12000 and at most 40 megapixels.")
    out_w, out_h = map(int, output_size)
    observed_ratio = (lengths[0]+lengths[2])/(lengths[1]+lengths[3])
    if abs(np.log(observed_ratio/(out_w/out_h))) > .15:
        raise ValueError("Board aspect ratio differs too much from the reference output size.")
    return points, (out_w, out_h)


def rectify_board(image, corners, output_size=None):
    """Rectify full-resolution pixels; output_size is (width, height) from reference."""
    points, (out_w, out_h) = _rectification_geometry(image, corners, output_size)
    h, w = image.shape[:2]
    destination = np.float32([[0, 0], [out_w-1, 0], [out_w-1, out_h-1], [0, out_h-1]])
    transform = cv2.getPerspectiveTransform(points, destination)
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-10:
        raise ValueError("Singular or invalid perspective transform.")
    projected = cv2.perspectiveTransform(points[None], transform)[0]
    error = float(np.max(np.linalg.norm(projected-destination, axis=1)))
    if not np.isfinite(error) or error > .1:
        raise ValueError("Perspective transform does not map all four corners correctly.")
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), transform,
                                (out_w, out_h), flags=cv2.INTER_NEAREST)
    coverage = float(np.mean(valid == 255))
    if coverage < .999:
        raise ValueError("Rectified image contains pixels outside the source image.")
    aligned = cv2.warpPerspective(image, transform, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return aligned, transform, dict(corner_mapping_max_error=error, valid_pixel_fraction=coverage)


def verify_alignment(aligned, reference):
    """Independent content check: ORB + RANSAC; catches flipped/wrong board orientation.

    This measures registration against a reference, not solder quality. Too few
    distinctive features means rejection rather than a claim of correct alignment.
    """
    if aligned.shape != reference.shape:
        return dict(passed=False, reason="Aligned and reference dimensions differ.")
    width, height = 900, round(900 * aligned.shape[0]/aligned.shape[1])
    def features(image):
        gray = cv2.cvtColor(cv2.resize(image, (width, height)), cv2.COLOR_BGR2GRAY)
        return cv2.ORB_create(nfeatures=2500).detectAndCompute(gray, None)
    ka, da = features(aligned)
    kr, dr = features(reference)
    result = dict(passed=False, reason="Insufficient distinct reference features.")
    if da is None or dr is None or min(len(da), len(dr)) < 20:
        return result
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, dr, k=2)
    good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .72*pair[1].distance]
    # Repeated features must not inflate support by matching the same reference point.
    unique = {}
    for m in sorted(good, key=lambda m: m.distance):
        unique.setdefault(m.trainIdx, m)
    good = list(unique.values())
    result["distinct_matches"] = len(good)
    if len(good) < 20:
        return result
    source = np.float32([ka[m.queryIdx].pt for m in good])
    target = np.float32([kr[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(source, target, cv2.RANSAC, 3.)
    if homography is None or mask is None or not np.isfinite(homography).all():
        result["reason"] = "Reference feature registration failed."
        return result
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < 15:
        result["reason"] = "Too few reference-registration inliers."
        return result
    hull_area = min(cv2.contourArea(cv2.convexHull(p[inliers])) for p in (source, target))
    coverage = float(hull_area/(width*height))
    box = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    mapped = cv2.perspectiveTransform(box[None], homography)[0]
    corner_shift = float(np.max(np.linalg.norm(mapped-box, axis=1))/np.hypot(width, height))
    passed = bool(count/len(good) >= .45 and coverage >= .12 and
                  np.isfinite(corner_shift) and corner_shift <= .035)
    result.update(passed=passed, inliers=count, inlier_ratio=count/len(good),
                  feature_coverage=coverage, max_corner_shift_fraction=corner_shift,
                  reason=("Reference content agrees with the rectified orientation and position."
                          if passed else "Reference registration disagrees, or feature coverage is insufficient; alignment unconfirmed."))
    return result


def _line(segment):
    x1, y1, x2, y2 = map(float, segment)
    normal = np.array([y1 - y2, x2 - x1], np.float64)
    normal /= np.linalg.norm(normal)
    return np.r_[normal, -normal @ np.array([x1, y1])]


def _intersection(a, b):
    cross = np.cross(a, b)
    if abs(cross[2]) < 1e-6:
        return None
    return cross[:2] / cross[2]


def _proposals(edges, statistics=None):
    h, w = edges.shape
    contours, _ = cv2.findContours(
        cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
        cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    statistics = statistics if statistics is not None else {}
    statistics.update(contours_found=len(contours), contours_too_small=0,
                      contours_not_convex_quadrilateral=0, contour_proposals=0)
    for contour in contours:
        if cv2.contourArea(contour) < .08 * w * h:
            statistics['contours_too_small'] += 1
            continue
        polygon = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            statistics['contour_proposals'] += 1
            yield _cyclic_corners(polygon), "contour"
        else:
            statistics['contours_not_convex_quadrilateral'] += 1

    segments = cv2.HoughLinesP(edges, 1, np.pi / 1800, 80,
                              minLineLength=int(.22 * min(h, w)), maxLineGap=30)
    if segments is None:
        statistics['hough_segments'] = 0
        return
    statistics['hough_segments'] = len(segments)
    groups = [[], []]
    center = np.array([w / 2, h / 2, 1.])
    for s in sorted(segments[:, 0], key=lambda s: -np.hypot(s[2]-s[0], s[3]-s[1])):
        angle = np.degrees(np.arctan2(float(s[3]-s[1]), float(s[2]-s[0]))) % 180
        if min(angle, 180-angle) <= 20:
            group = groups[0]
        elif abs(angle-90) <= 20:
            group = groups[1]
        else:
            continue
        line = _line(s)
        if line[1 if group is groups[0] else 0] < 0:
            line = -line
        if not any(
                abs(line @ center - old @ center) < 8 and
                abs(line[:2] @ old[:2]) > np.cos(np.radians(2)) for old in group):
            group.append(line)
    # Long internal traces can otherwise consume all 18 slots and hide a PCB edge.
    # Keep the same maximum per direction, distributed over the full field of view.
    selected = []
    for direction, group in enumerate(groups):
        buckets = {}
        for line in group:
            position = (-(line[0]*w/2+line[2])/line[1] if direction == 0 else
                        -(line[1]*h/2+line[2])/line[0])
            bucket = int(np.clip(position/(h if direction == 0 else w)*6, 0, 5))
            bucket_lines = buckets.setdefault(bucket, [])
            if len(bucket_lines) < 3:
                bucket_lines.append(line)
        selected.append([line for bucket_lines in buckets.values() for line in bucket_lines])
    statistics['distinct_lines_per_direction'] = [len(group) for group in groups]
    statistics['selected_lines_per_direction'] = [len(group) for group in selected]
    groups = selected
    for a, b in combinations(groups[0], 2):
        for c, d in combinations(groups[1], 2):
            points = [_intersection(x, y) for x, y in ((a, c), (a, d), (b, d), (b, c))]
            if any(p is None for p in points):
                continue
            yield _cyclic_corners(points), "long_edges"


def _measure(points, gray, distance, rejection_reasons=None):
    def reject(reason):
        if rejection_reasons is not None:
            rejection_reasons.append(reason)
        return None

    h, w = gray.shape
    # Require the complete board inside the frame, with room to sample outside it.
    if (points[:, 0].min() < 10 or points[:, 1].min() < 10 or
            points[:, 0].max() >= w-10 or points[:, 1].max() >= h-10):
        return reject('OUTSIDE_SAMPLING_MARGIN')
    area = cv2.contourArea(points)
    if not .08 <= area/(h*w) <= .75 or not cv2.isContourConvex(points):
        return reject('AREA_OR_CONVEXITY')
    sides = np.roll(points, -1, axis=0)-points
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < .15 * min(h, w) or lengths.max()/lengths.min() > 3:
        return reject('SIDE_LENGTH_OR_ELONGATION')
    unit = sides / lengths[:, None]
    if np.max(np.abs(np.sum(unit*np.roll(unit, -1, axis=0), axis=1))) > .22:
        return reject('NON_ORTHOGONAL_SIDES')
    if max(lengths[0]/lengths[2], lengths[2]/lengths[0],
           lengths[1]/lengths[3], lengths[3]/lengths[1]) > 1.25:
        return reject('OPPOSITE_SIDE_RATIO')
    support, contrast = [], []
    for p, v, u in zip(points, sides, unit):
        samples = p + np.linspace(.06, .94, 100)[:, None]*v
        inward = np.array([-u[1], u[0]])
        xy = np.rint(samples).astype(int)
        support.append(float(np.mean(distance[xy[:, 1], xy[:, 0]] <= 3)))
        # Several offsets reduce sensitivity to a single noisy pixel row.
        differences = []
        for offset in (5, 8, 11):
            inside = np.rint(samples + offset*inward).astype(int)
            outside = np.rint(samples - offset*inward).astype(int)
            inside[:, 0] = inside[:, 0].clip(0, w-1)
            inside[:, 1] = inside[:, 1].clip(0, h-1)
            outside[:, 0] = outside[:, 0].clip(0, w-1)
            outside[:, 1] = outside[:, 1].clip(0, h-1)
            differences.append(gray[outside[:, 1], outside[:, 0]].astype(float) -
                               gray[inside[:, 1], inside[:, 0]].astype(float))
        contrast.append(float(np.median(differences)))
    # Specular copper may be brighter than the background. A boundary needs
    # contrast, not a prescribed brightness polarity. Retain signed values too.
    magnitude = np.abs(contrast)
    accepted = (min(support) >= .60 and np.mean(support) >= .78 and
                min(magnitude) >= 1.5 and np.mean(magnitude) >= 5)
    if rejection_reasons is not None:
        for failed, reason in ((min(support) < .60, 'MIN_EDGE_SUPPORT'),
                               (np.mean(support) < .78, 'MEAN_EDGE_SUPPORT'),
                               (min(magnitude) < 1.5, 'MIN_EDGE_CONTRAST'),
                               (np.mean(magnitude) < 5, 'MEAN_EDGE_CONTRAST')):
            if failed:
                rejection_reasons.append(reason)
    return dict(area_fraction=float(area/(h*w)), edge_support=support,
                outside_minus_inside=contrast, edge_contrast_magnitude=magnitude.tolist(),
                contrast_policy='absolute_per_edge_median_outside_minus_inside', accepted=bool(accepted))


def detect_outline(image, max_size=1200, output_size=None):
    h, w = image.shape[:2]
    scale = min(1., max_size/max(h, w))
    small = cv2.resize(image, (round(w*scale), round(h*scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.createCLAHE(2., (8, 8)).apply(blurred)
    # Low thresholds preserve the faint outer edges in this dark sample.
    edges = cv2.Canny(blurred, 10, 30)
    distance = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
    diagnostics = {"01_original": small, "02_gray": gray, "02_gray_blurred": blurred,
                   "03_local_contrast": enhanced, "04_edges": edges}
    candidates, eligible, candidate_records, seen = [], [], [], {}
    proposed = duplicates = 0
    proposal_statistics = {}
    full_scale = np.array([w/small.shape[1], h/small.shape[0]], np.float32)
    for points, source in _proposals(edges, proposal_statistics):
        proposed += 1
        key = tuple(np.rint(points.flatten()/4).astype(int))
        if key in seen:
            duplicates += 1
            seen[key]['duplicate_proposals'] += 1
            continue
        full = points * full_scale
        lengths = np.linalg.norm(np.roll(full, -1, axis=0)-full, axis=1)
        denominator = float(lengths[1]+lengths[3])
        record = dict(candidate_id=len(candidate_records)+1, source=source,
                      corners_processing=points.tolist(), corners_original=full.tolist(),
                      aspect_ratio=float((lengths[0]+lengths[2])/denominator) if denominator > 0 else None,
                      reference_aspect_ratio=float(output_size[0]/output_size[1]) if output_size else None,
                      area_fraction=float(cv2.contourArea(points)/(small.shape[0]*small.shape[1])),
                      convex=bool(cv2.isContourConvex(points)),
                      side_lengths_processing=np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1).tolist(),
                      duplicate_proposals=0, status='rejected', reasons=[],
                      rectification_attempted=False)
        seen[key] = record
        candidate_records.append(record)
        metrics = _measure(points, gray, distance, record['reasons'])
        if metrics is not None:
            record['metrics'] = metrics
            candidates.append((points, source, metrics, record))
            if metrics['accepted']:
                try:
                    _rectification_geometry(image, full, output_size)
                except (ValueError, cv2.error) as exc:
                    record['reasons'].append('RECTIFICATION_GEOMETRY: '+str(exc))
                else:
                    record['status'] = 'eligible'
                    eligible.append((points, source, metrics, record))
    reliable = sorted(eligible,
                      key=lambda c: (min(c[2]['edge_support']),
                                     float(np.mean(c[2]['edge_support'])), c[2]['area_fraction']), reverse=True)
    report = dict(success=False, original_width=w, original_height=h,
                  processing_width=small.shape[1], processing_height=small.shape[0],
                  evaluated_candidates=len(candidates),
                  accepted_candidates=sum(c[2]['accepted'] for c in candidates),
                  proposed_candidates=proposed, unique_candidates=len(candidate_records),
                  duplicate_candidates=duplicates, eligible_candidates=len(reliable),
                  candidates=candidate_records, rectification_attempts=[],
                  proposal_statistics=proposal_statistics,
                  selection_policy='minimum_edge_support_then_mean_support_then_area',
                  confirmation_thresholds=dict(min_edge_support=.60, mean_edge_support=.78,
                      min_edge_contrast=1.5, mean_edge_contrast=5, max_log_aspect_error=.15),
                  note="Heuristic outline checks, not a calibrated probability or solder verdict.")
    # All unique proposals are shown, with accepted/preselected outlines in green.
    all_overlay = small.copy()
    for record in candidate_records:
        pts = np.asarray(record['corners_processing'], np.float32)
        # Clip only the visualization; original coordinates/checks are untouched.
        pts = np.rint(np.clip(pts, -10000, 10000)).astype(np.int32)
        cv2.polylines(all_overlay, [pts], True,
                      (0, 200, 0) if record['status'] == 'eligible' else (0, 80, 180), 1)
    diagnostics['04_candidates_all'] = all_overlay

    def finish():
        report['rejection_counts'] = dict(Counter(reason for r in candidate_records for reason in r['reasons']))
        report['candidate_status_counts'] = dict(Counter(r['status'] for r in candidate_records))
        report['candidate_coordinate_space'] = 'original_image_and_processing_image_pixels'
        report['duplicate_policy'] = 'Same rounded corner key: skipped; counted on the first candidate.'
        return diagnostics, report

    overlay = small.copy()
    if not reliable:
        report['failure_code'] = 'NO_QUADRILATERAL_PROPOSAL' if not proposed else 'NO_VALID_BOARD_OUTLINE'
        report["reason"] = "No quadrilateral passed all edge-support, contrast and geometry checks (including reference aspect ratio)."
        best = sorted(candidates, key=lambda c: np.mean(c[2]["edge_support"]), reverse=True)[:3]
        report["rejected_candidates"] = [c[3] for c in best]
        for points, _, _, record in best:
            cv2.polylines(overlay, [np.rint(points).astype(np.int32)], True, (0, 165, 255), 2)
            cv2.putText(overlay, str(record['candidate_id']), tuple(np.rint(points[0]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 165, 255), 1)
        cv2.putText(overlay, "NOT CONFIRMED - see report.json", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
        diagnostics["05_outline"] = overlay
        return finish()
    for index, (points, source, metrics, record) in enumerate(reliable):
        # Keep the original ambiguity gate among geometrically eligible outlines.
        for other, _, om, other_record in reliable[index+1:]:
            intersection, _ = cv2.intersectConvexConvex(points, other)
            overlap = intersection / min(cv2.contourArea(points), cv2.contourArea(other))
            if om['area_fraction'] >= .85*metrics['area_fraction'] and overlap < .8:
                report['reason'] = 'Ambiguous: competing board outlines at different positions.'
                report['failure_code'] = 'AMBIGUOUS_BOARD_OUTLINE'
                report['ambiguous_candidate_ids'] = [record['candidate_id'], other_record['candidate_id']]
                for outline, entry in ((points, record), (other, other_record)):
                    entry['status'] = 'rejected'
                    entry['reasons'].append('AMBIGUOUS_COMPETING_OUTLINE')
                    cv2.polylines(overlay, [np.rint(outline).astype(np.int32)], True, (0, 165, 255), 2)
                diagnostics['05_outline'] = overlay
                return finish()
        full = order_corners(points * full_scale)
        record['rectification_attempted'] = True
        attempt = dict(candidate_id=record['candidate_id'])
        report['rectification_attempts'].append(attempt)
        try:
            aligned, transform, alignment_checks = rectify_board(image, full, output_size)
        except (ValueError, cv2.error) as exc:
            record['status'] = 'rejected'
            record['reasons'].append('RECTIFICATION_FAILED: '+str(exc))
            attempt.update(success=False, reason=str(exc))
            cv2.polylines(overlay, [np.rint(points).astype(np.int32)], True, (0, 165, 255), 2)
            continue
        attempt['success'] = True
        record['status'] = 'selected'
        report['selected_candidate_id'] = record['candidate_id']
        break
    else:
        report['failure_code'] = 'RECTIFICATION_FAILED'
        report['reason'] = 'Alignment rejected: all geometrically eligible candidates failed rectification.'
        diagnostics["05_outline"] = overlay
        return finish()
    annotated = image.copy()
    cv2.polylines(annotated, [np.rint(full).astype(np.int32)], True, (0, 255, 0), 8)
    for number, (x, y) in enumerate(full, 1):
        x, y = int(round(x)), int(round(y))
        cv2.circle(annotated, (x, y), 20, (0, 0, 255), -1)
        cv2.putText(annotated, str(number), (x+24, y-24),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    out_h, out_w = aligned.shape[:2]
    x, y, bw, bh = cv2.boundingRect(full.astype(np.float32))
    diagnostics.update({"05_outline": annotated, "06_board_crop": image[y:y+bh, x:x+bw],
                        "07_board_aligned": aligned})
    report.update(success=True, reason="Passed configured geometric and photometric checks; visually verify corners.",
                  source=source, metrics=metrics, corners_original=full.tolist(),
                  corner_order=["top_left", "top_right", "bottom_right", "bottom_left"],
                  aligned_width=out_w, aligned_height=out_h, homography=transform.tolist(),
                  alignment_checks=alignment_checks,
                  crop_bbox_original=dict(x=x, y=y, width=bw, height=bh),
                  crop_role='axis_aligned_candidate_bbox_may_include_corner_background',
                  rectified_role='perspective_warp_background_removed_content_not_yet_verified')
    return finish()
