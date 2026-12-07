"""Reference-free scratch proposals on native camera pixels; never a clean verdict.

Independent experiment. Imports existing geometry without changing SIFT or the
camera pipeline. A successful region search is not precise image registration.
"""
from dataclasses import dataclass, asdict, replace
import math

import cv2
import numpy as np

from build_bridge_v2_candidates import mounting_holes
from pcb_scratch_opencv import ScratchConfig, RegistrationError, normalize, ridge_profile


@dataclass(frozen=True)
class FallbackConfig:
    # Length/width/profile criteria are inherited from the fixed baseline.
    seed_length_canonical: float = 20.
    maximum_gap_canonical: float = 9.
    join_angle_degrees: float = 7.
    join_offset_canonical: float = 2.
    parallel_angle_degrees: float = 3.
    parallel_neighborhood_canonical: float = 100.
    parallel_minimum_lines: int = 4
    parallel_max_spacing_ratio: float = 1.5
    minimum_valid_fraction: float = .95
    polygon_expansion: float = 1.10
    hole_radius_side_fraction: float = .065


def pcb_region(original, config):
    holes, details = mounting_holes(original)
    center = holes.mean(axis=0)
    polygon = center+(holes-center)*config.polygon_expansion
    height, width = original.shape
    if (np.any(polygon < 0) or np.any(polygon[:, 0] >= width) or
            np.any(polygon[:, 1] >= height)):
        raise RegistrationError('Expanded PCB region leaves native image; no verdict')
    side = float(np.mean(np.linalg.norm(np.roll(holes, -1, axis=0)-holes, axis=1)))
    scale = 1296./side
    lo = np.maximum(0, np.floor(polygon.min(axis=0))-2).astype(int)
    hi = np.minimum([width, height], np.ceil(polygon.max(axis=0))+3).astype(int)
    x0, y0 = lo
    x1, y1 = hi
    mask = np.zeros((y1-y0, x1-x0), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(polygon-lo).astype(np.int32), 1)
    # Keep a small safety margin at the search-region boundary; hole centers
    # are suitable for a search mask, not assumed pixel-accurate for subtraction.
    radius = max(1, round(4./scale))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2))
    for point in holes:
        cv2.circle(mask, tuple(np.rint(point-lo).astype(int)),
                   math.ceil(side*config.hole_radius_side_fraction), 0, -1)
    return original[y0:y1, x0:x1], mask, lo, scale, dict(
        method='existing PCB-region and four board-relative corner-hole validation',
        hole_centers_original=holes.tolist(), hole_details=details,
        search_polygon_original=polygon.tolist(), crop_xyxy=[int(x0), int(y0), int(x1), int(y1)],
        canonical_pixels_per_original_pixel=scale,
        precise_registration_claimed=False)


def line_angle(a, b):
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    return math.degrees(math.acos(float(np.clip(abs(a@b), 0, 1))))


def merge_short_gaps(seeds, scale, config):
    """Join only near-collinear segments with short *measured* endpoint gaps."""
    groups = sorted(seeds, key=lambda r: r['length_original_px'], reverse=True)
    for item in groups:
        item['members'] = [item['candidate_id']]
        item['observed_length'] = item['length_original_px']
    changed = True
    while changed:
        changed = False
        for i, first in enumerate(groups):
            a, b = np.float32(first['points'])
            u = (b-a)/np.linalg.norm(b-a)
            n = np.array([-u[1], u[0]])
            for j in range(i+1, len(groups)):
                second = groups[j]
                c, d = np.float32(second['points'])
                if line_angle(b-a, d-c) > config.join_angle_degrees:
                    continue
                if max(abs((c-a)@n), abs((d-a)@n))*scale > config.join_offset_canonical:
                    continue
                projections = np.array([0., np.linalg.norm(b-a), (c-a)@u, (d-a)@u])
                interval = sorted(projections[2:])
                # Overlapping LSD borders are duplicates, not evidence for gaps.
                gap = max(interval[0]-projections[1], -interval[1])
                if not (0 <= gap*scale <= config.maximum_gap_canonical):
                    continue
                endpoints = [a+u*projections.min(), a+u*projections.max()]
                first.update(points=np.asarray(endpoints).tolist(),
                    length_original_px=float(projections.max()-projections.min()),
                    observed_length=first['observed_length']+second['observed_length'],
                    members=first['members']+second['members'])
                first['width_original_px'] = max(first['width_original_px'], second['width_original_px'])
                del groups[j]
                changed = True
                break
            if changed:
                break
    return groups


def is_parallel_bundle(item, proposals, scale, config):
    """Reject repeated, overlapping, similarly wide and regularly spaced tracks.

    This is a conservative geometric prior, not a semantic circuit classifier.
    Multiple parallel real scratches can also be rejected and must be evaluated.
    """
    a, b = np.float32(item['points'])
    length = np.linalg.norm(b-a)
    u = (b-a)/length
    n = np.array([-u[1], u[0]])
    offsets = [0.]
    for other in proposals:
        if other is item:
            continue
        c, d = np.float32(other['points'])
        if line_angle(b-a, d-c) > config.parallel_angle_degrees:
            continue
        widths = [item['width_original_px'], other['width_original_px']]
        if max(widths)/min(widths) > 2:
            continue
        positions = sorted([(c-a)@u, (d-a)@u])
        overlap = max(0., min(length, positions[1])-max(0., positions[0]))
        if overlap < .6*min(length, np.linalg.norm(d-c)):
            continue
        offset = float((((c+d)/2)-a)@n)*scale
        if 3 <= abs(offset) <= config.parallel_neighborhood_canonical:
            offsets.append(offset)
    if len(offsets) < config.parallel_minimum_lines:
        return False
    gaps = np.diff(sorted(offsets))
    return bool(gaps.min() >= 3 and gaps.max()/gaps.min() <= config.parallel_max_spacing_ratio)


def detect_fallback(original, config=None):
    config = config or FallbackConfig()
    base = ScratchConfig()
    try:
        crop, board, offset, scale, region = pcb_region(original, config)
    except ValueError as exc:
        raise RegistrationError('Fallback PCB region is not reliable: '+str(exc)) from exc
    native_config = replace(base, normalization_sigma=base.normalization_sigma/scale)
    normalized = normalize(crop, native_config)
    saturation = cv2.dilate((crop >= 250).astype(np.uint8), np.ones((7, 7), np.uint8))
    valid = (board > 0) & (saturation == 0)
    residual = crop.astype(np.float32)-cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.)
    values = residual[valid]
    if values.size < 1000:
        raise RegistrationError('Not enough non-saturated PCB pixels; no verdict')
    noise = 1.4826*float(np.median(np.abs(values-np.median(values))))
    segments, widths, _, _ = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(normalized)
    rejected, seeds = [], []
    short_segments = 0
    if segments is not None:
        for index, (segment, width) in enumerate(zip(segments[:, 0], widths.ravel())):
            a, b = segment[:2].astype(float), segment[2:].astype(float)
            length = float(np.linalg.norm(b-a))
            if length*scale < config.seed_length_canonical:
                short_segments += 1
                continue
            width = max(1., float(width))
            item = dict(candidate_id=f'NATIVE_{index}', points=[a.tolist(), b.tolist()],
                length_original_px=length, width_original_px=width, accepted=False, reasons=[])
            if width*scale > base.max_width or length/width < base.min_length_width_ratio:
                item['reasons'].append('wide_or_compact_geometry')
            else:
                points = np.linspace(a, b, max(3, math.ceil(length)+1)).astype(np.float32)
                normal = np.array([-(b-a)[1], (b-a)[0]])/length
                choices = []
                for shift in (-2., -1., 0., 1., 2.):
                    moved = points+normal*shift*max(1., width/4)
                    x = np.clip(np.rint(moved[:, 0]).astype(int), 0, crop.shape[1]-1)
                    y = np.clip(np.rint(moved[:, 1]).astype(int), 0, crop.shape[0]-1)
                    profile = ridge_profile(crop, moved, width, base, noise)
                    fraction = float(np.mean(valid[y, x]))
                    choices.append((profile['two_sided_ridge_fraction'], fraction, moved, profile))
                score, fraction, moved, profile = max(choices, key=lambda r: (r[0], r[1]))
                item.update(profile, valid_pcb_fraction=fraction, points=moved[[0, -1]].tolist())
                if fraction < config.minimum_valid_fraction:
                    item['reasons'].append('outside_safe_pcb_or_solder_glare')
                if score < base.min_two_sided_fraction:
                    item['reasons'].append('step_edge_or_sparse_spot_profile')
            if item['reasons']:
                rejected.append(item)
            else:
                seeds.append(item)
    groups = merge_short_gaps(seeds, scale, config)
    plausible = []
    for item in groups:
        length, width = item['length_original_px'], item['width_original_px']
        if length*scale < base.min_length:
            item['reasons'].append('too_short_after_short_gap_join')
        if item['observed_length']/length < base.min_observed_support:
            item['reasons'].append('unsupported_gap')
        if length/width < base.min_length_width_ratio:
            item['reasons'].append('low_length_width_ratio_after_join')
        if item['reasons']:
            rejected.append(item)
        else:
            plausible.append(item)
    accepted = np.zeros_like(crop)
    for item in plausible:
        if is_parallel_bundle(item, plausible, scale, config):
            item['reasons'].append('parallel_periodic_circuit_bundle')
        a, b = np.float32(item['points'])
        points = np.linspace(a, b, max(3, math.ceil(np.linalg.norm(b-a))+1)).astype(np.float32)
        profile = ridge_profile(crop, points, item['width_original_px'], base, noise)
        item.update(profile)
        if profile['two_sided_ridge_fraction'] < base.min_two_sided_fraction:
            item['reasons'].append('joined_line_lacks_ridge_profile')
        # Reject duplicate borders after profile-based centerline shifts.
        xy = np.rint(points).astype(int)
        xy[:, 0] = np.clip(xy[:, 0], 0, crop.shape[1]-1)
        xy[:, 1] = np.clip(xy[:, 1], 0, crop.shape[0]-1)
        if np.mean(cv2.dilate(accepted, np.ones((9, 9), np.uint8))[xy[:, 1], xy[:, 0]] > 0) > .65:
            item['reasons'].append('duplicate_line_evidence')
        if not item['reasons']:
            item.update(accepted=True, polyline_original=(np.float32(item['points'])+offset).tolist())
            cv2.polylines(accepted, [np.rint(item['points']).astype(np.int32)], False, 1,
                          max(1, min(round(base.max_width/scale), round(item['width_original_px']))))
    candidates = rejected+plausible
    mask = np.zeros(original.shape, np.uint8)
    x0, y0, x1, y1 = region['crop_xyxy']
    mask[y0:y1, x0:x1] = accepted
    return dict(status='FALLBACK_REVIEW_ONLY', conclusion='INCONCLUSIVE',
        no_clean_verdict=True, homography=np.eye(3), accepted_mask=mask,
        detections=[r for r in plausible if r['accepted']], candidates=candidates,
        region=region, noise_sigma_original=noise, ignored_short_segments=short_segments,
        geometry_config=base.dictionary(), fallback_config=asdict(config))
