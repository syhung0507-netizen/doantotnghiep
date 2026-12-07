"""Independent candidate-level clean-background profile verifier.

No proposal generation, alignment, morphology, masks or baseline thresholds are
changed. This post-filter can only remove an already accepted candidate.
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig
from evaluate_pcb_scratch_opencv import sample_line


@dataclass(frozen=True)
class ProfileConfig:
    minimum_shape_correlation: float = .90
    sample_step_canonical_px: float = 1.
    normal_offsets_canonical_px: tuple = (-8., -4., 0., 4., 8.)


def cross_sections(image, points, normals, width):
    """Seven samples across the line, using the baseline ridge-profile scale."""
    far = max(4., 1.5*width+2.)
    offsets = np.array([-far-2, -far, -1., 0., 1., far, far+2], np.float32)
    values = []
    for offset in offsets:
        coordinates = points+normals*offset
        values.append(cv2.remap(image, coordinates[:, :1].astype(np.float32),
            coordinates[:, 1:].astype(np.float32), cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE).ravel().astype(float))
    return np.asarray(values).T, offsets


def ridge_strength(values):
    left = values[:, :2].mean(axis=1)
    right = values[:, -2:].mean(axis=1)
    center = values[:, 2:5]
    bright = center.max(axis=1)-np.maximum(left, right)
    dark = np.minimum(left, right)-center.min(axis=1)
    return np.maximum(bright, dark), np.where(bright >= dark, 1, -1)


def compare_clean_profile(query, clean, candidate, query_noise, clean_noise,
                          config=None, baseline=None):
    config = config or ProfileConfig()
    baseline = baseline or ScratchConfig()
    points = sample_line(candidate['polyline_canonical'], config.sample_step_canonical_px)
    index = np.arange(len(points))
    tangent = points[np.minimum(index+4, len(points)-1)]-points[np.maximum(index-4, 0)]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    source, distances = cross_sections(query, points, normals, candidate['width_px'])
    source_strength, source_sign = ridge_strength(source)
    source_threshold = max(baseline.min_two_sided_contrast,
        baseline.sensor_noise_sigma_multiplier*query_noise)
    clean_threshold = max(baseline.min_two_sided_contrast,
        baseline.sensor_noise_sigma_multiplier*clean_noise)
    source_shape = source-source.mean(axis=1, keepdims=True)
    source_norm = np.linalg.norm(source_shape, axis=1)
    records = []
    for offset in config.normal_offsets_canonical_px:
        target, _ = cross_sections(clean, points+normals*offset, normals, candidate['width_px'])
        target_strength, target_sign = ridge_strength(target)
        target_shape = target-target.mean(axis=1, keepdims=True)
        denominator = source_norm*np.linalg.norm(target_shape, axis=1)
        correlation = np.sum(source_shape*target_shape, axis=1)/np.maximum(denominator, 1e-9)
        matching = ((source_strength >= source_threshold) & (target_strength >= clean_threshold) &
                    (source_sign == target_sign) & (correlation >= config.minimum_shape_correlation))
        records.append(dict(normal_offset_canonical_px=offset, matched_fraction=float(matching.mean()),
            clean_ridge_fraction=float(np.mean(target_strength >= clean_threshold)),
            median_shape_correlation=float(np.median(correlation)),
            source_profile_median=np.median(source, axis=0).tolist(),
            clean_profile_median=np.median(target, axis=0).tolist(),
            median_correlation_on_matched=float(np.median(correlation[matching])) if matching.any() else None))
    best = max(records, key=lambda r: (r['matched_fraction'], r['median_shape_correlation']))
    removed = best['matched_fraction'] >= baseline.max_normal_profile_fraction
    return dict(remove_as_clean_structure=bool(removed),
        source_ridge_fraction=float(np.mean(source_strength >= source_threshold)),
        source_contrast_threshold=source_threshold, clean_contrast_threshold=clean_threshold,
        required_matched_fraction=baseline.max_normal_profile_fraction,
        profile_sample_count=len(points), transverse_distances_canonical_px=distances.tolist(),
        best=best, offsets=records, config=asdict(config),
        decision='clean_profile_explains_candidate' if removed else 'insufficient_clean_profile_evidence')
