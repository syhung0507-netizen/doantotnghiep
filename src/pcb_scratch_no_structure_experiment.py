"""Standalone ablation: no structure-map creation, loading or application.

Alignment reuses the existing SIFT implementation; the ROI used by SIFT is a
spatial board boundary, not a structure map. Board and saturation guards remain.
All other detector formulas and configured thresholds are unchanged.
"""
from dataclasses import replace
import math

import cv2
import numpy as np

from pcb_scratch_opencv import (ScratchDetector, normalize, ridges, directional_support,
    component_geometry, longest_skeleton_path, ridge_profile)


class NoStructureMaskDetector(ScratchDetector):
    def calibrate(self, aligned_clean_images):
        c = self.config
        stack = np.stack([normalize(image, c) for image in aligned_clean_images])
        response = np.stack([ridges(image, c) for image in stack])
        self.normal_template = np.median(stack, axis=0).astype(np.uint8)
        self.normal_ridge = np.quantile(response, c.normal_quantile, axis=0).astype(np.float32)
        self.board_mask = np.zeros((c.canvas, c.canvas), np.uint8)
        self.board_mask[60:-60, 60:-60] = 255
        self.template_noise = self.noise_sigma(self.normal_template)

    def noise_sigma(self, image):
        residual = image.astype(np.float32)-cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.)
        values = residual[self.board_mask > 0]
        return 1.4826*float(np.median(np.abs(values-np.median(values))))

    def detect(self, original, alignment=None):
        if self.normal_template is None:
            raise RuntimeError('Calibrate on clean images before detection')
        c = self.config
        aligned, homography, registration = alignment if alignment is not None else self.align(original)
        normalized = normalize(aligned, c)
        response = ridges(normalized, c).astype(np.float32)
        raw_noise = self.noise_sigma(aligned)
        normalized_noise = self.noise_sigma(normalized)
        noise_margin = c.sensor_noise_sigma_multiplier*normalized_noise
        valid = self.board_mask > 0
        saturation = cv2.dilate((aligned >= 250).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        residual = cv2.absdiff(normalized, self.normal_template)
        raw = ((response >= max(c.min_ridge_response, noise_margin)) &
               (response >= self.normal_ridge+max(c.normal_ridge_margin, noise_margin)) &
               (residual >= max(c.min_photo_difference, noise_margin)) & valid & ~saturation).astype(np.uint8)
        supported = directional_support(raw, c)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(supported, 8)
        accepted = np.zeros_like(raw)
        candidates = []
        inverse = np.linalg.inv(homography)
        for index in range(1, count):
            x, y, width, height, _ = stats[index]
            component = (labels[y:y+height, x:x+width] == index).astype(np.uint8)
            # Pad the crop so distanceTransform sees the actual component edge.
            geometry = component_geometry(np.pad(component, 1), np.pad(raw[y:y+height, x:x+width] > 0, 1), c)
            record = dict(candidate_id=index, bbox=[int(x), int(y), int(width), int(height)], **geometry)
            if geometry['accepted']:
                path = longest_skeleton_path(component)
                if len(path) < 2:
                    record.update(accepted=False, reasons=['no_connected_centerline'])
                else:
                    points = np.float32(path)+[x, y]
                    profile = ridge_profile(aligned, points, geometry['width_px'], c, raw_noise)
                    record.update(profile)
                    if profile['two_sided_ridge_fraction'] < c.min_two_sided_fraction:
                        record.update(accepted=False, reasons=['printed_edge_or_one_sided_response'])
                    else:
                        points = cv2.approxPolyDP(points.astype(np.float32), 1., False).reshape(-1, 2)
                        native = cv2.perspectiveTransform(points[None], inverse)[0]
                        record.update(polyline_canonical=points.tolist(), polyline_original=native.tolist())
                        accepted[y:y+height, x:x+width][component > 0] = 1
            candidates.append(record)
        # LSD supplies subpixel line evidence when a faint scratch is fragmented
        # by a pixel threshold. All proposals must still pass width, elongation,
        # two-sided profile, clean-context and observed anomaly support tests.
        # No manual annotation is consulted here.
        x0, y0, x1, y1 = registration['feature_search_crop_original']
        native_crop = original[y0:y1, x0:x1]
        center = np.float32([[(x0+x1)/2, (y0+y1)/2], [(x0+x1)/2+100, (y0+y1)/2]])
        mapped = cv2.perspectiveTransform(center[None], homography)[0]
        native_to_canonical_scale = float(np.linalg.norm(mapped[1]-mapped[0])/100)
        native_config = replace(c, normalization_sigma=c.normalization_sigma/native_to_canonical_scale)
        native_normalized = normalize(native_crop, native_config)
        noise_residual = native_crop.astype(np.float32)-cv2.GaussianBlur(native_crop.astype(np.float32), (0, 0), 1.)
        native_noise = 1.4826*float(np.median(np.abs(noise_residual-np.median(noise_residual))))
        segments, widths, _, _ = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(native_normalized)
        if segments is not None:
            allowed = valid & ~saturation
            for segment_index, (segment, measured_width) in enumerate(zip(segments[:, 0], widths.ravel())):
                a, b = segment[:2].astype(float), segment[2:].astype(float)
                native_length = float(np.linalg.norm(b-a))
                length = native_length*native_to_canonical_scale
                if length < c.min_length:
                    continue
                native_width = max(1., float(measured_width))
                width = max(1., native_width*native_to_canonical_scale)
                endpoints = cv2.perspectiveTransform(np.float32([a+[x0,y0], b+[x0,y0]])[None], homography)[0]
                record = dict(candidate_id=f'LSD_{segment_index}', source='LSD_native_full_resolution',
                    bbox=[float(endpoints[:,0].min()), float(endpoints[:,1].min()),
                          float(np.ptp(endpoints[:,0])+1), float(np.ptp(endpoints[:,1])+1)],
                    estimated_length=length, width_px=width, length_width_ratio=length/width,
                    length_original_px=native_length, width_original_px=native_width,
                    accepted=False, reasons=[])
                if width > c.max_width or length/width < c.min_length_width_ratio:
                    record['reasons'] = ['too_wide_or_low_length_width_ratio']
                    candidates.append(record)
                    continue
                points = np.linspace(a, b, max(3, math.ceil(native_length)+1)).astype(np.float32)
                direction = (b-a)/native_length
                normal = np.array([-direction[1], direction[0]])
                best = None
                for offset in (-2., -1., 0., 1., 2.):
                    shifted = points+normal*offset*max(1., native_width/4)
                    canonical_points = cv2.perspectiveTransform((shifted+[x0,y0])[None].astype(np.float32), homography)[0]
                    inside = (canonical_points[:,0]>=0)&(canonical_points[:,0]<c.canvas)&(canonical_points[:,1]>=0)&(canonical_points[:,1]<c.canvas)
                    ix = np.clip(np.rint(canonical_points[:, 0]).astype(int), 0, c.canvas-1)
                    iy = np.clip(np.rint(canonical_points[:, 1]).astype(int), 0, c.canvas-1)
                    context_fraction = float(np.mean(allowed[iy, ix]&inside))
                    anomaly_fraction = float(np.mean(raw[iy, ix] > 0))
                    profile = ridge_profile(native_crop, shifted, native_width, c, native_noise)
                    score = (profile['two_sided_ridge_fraction'], anomaly_fraction)
                    if best is None or score > best[0]:
                        best = (score, shifted, canonical_points, context_fraction, anomaly_fraction, profile)
                _, shifted, canonical_points, context_fraction, anomaly_fraction, profile = best
                record.update(profile, allowed_surface_fraction=context_fraction,
                              observed_anomaly_fraction=anomaly_fraction)
                canonical_direction = canonical_points[-1]-canonical_points[0]
                canonical_direction /= max(float(np.linalg.norm(canonical_direction)), 1.)
                canonical_normal = np.array([-canonical_direction[1],canonical_direction[0]])
                normal_profile_fraction = max(ridge_profile(self.normal_template,
                    canonical_points+canonical_normal*offset, width, c, self.template_noise)['two_sided_ridge_fraction']
                    for offset in (-8., -4., 0., 4., 8.))
                record['normal_profile_fraction'] = normal_profile_fraction
                if context_fraction < .5:
                    record['reasons'].append('normal_circuit_text_saturation_context')
                # Low contrast may fragment a true ridge below a binary cutoff.
                # For LSD, novelty is checked against the CLEAN line profile,
                # not by requiring a dense thresholded foreground component.
                if normal_profile_fraction >= c.max_normal_profile_fraction:
                    record['reasons'].append('line_already_supported_by_clean_template')
                if profile['two_sided_ridge_fraction'] < c.min_two_sided_fraction:
                    record['reasons'].append('printed_edge_or_one_sided_response')
                if not record['reasons']:
                    native = shifted[[0, -1]]+[x0,y0]
                    record.update(accepted=True, polyline_canonical=canonical_points[[0,-1]].tolist(), polyline_original=native.tolist())
                candidates.append(record)
        # Merge evidence by spatial overlap, not by image identity or GT. A
        # scratch can yield two LSD borders and a morphology component.
        accepted = np.zeros_like(raw)
        proposals = sorted([r for r in candidates if r['accepted']],
                           key=lambda r: r['estimated_length'], reverse=True)
        for record in proposals:
            points = np.float32(record['polyline_canonical'])
            sample = []
            for a, b in zip(points[:-1], points[1:]):
                sample.extend(np.linspace(a, b, max(2, math.ceil(np.linalg.norm(b-a)/2))))
            if not sample:
                record.update(accepted=False, reasons=['no_connected_centerline'])
                continue
            sample = np.rint(sample).astype(int)
            sample[:, 0] = np.clip(sample[:, 0], 0, c.canvas-1)
            sample[:, 1] = np.clip(sample[:, 1], 0, c.canvas-1)
            existing = cv2.dilate(accepted, np.ones((9, 9), np.uint8))
            if float(np.mean(existing[sample[:, 1], sample[:, 0]] > 0)) > .65:
                record.update(accepted=False, reasons=['duplicate_line_evidence'])
            else:
                cv2.polylines(accepted, [np.rint(points).astype(np.int32)], False, 1,
                              max(1, min(10, round(record['width_px']))))
        return dict(status='INSPECTED', aligned=aligned, homography=homography,
            registration=registration, raw_mask=raw, line_supported_mask=supported,
            accepted_mask=accepted, rejected_mask=(raw > 0) & ~(accepted > 0),
            normalized=normalized,
            noise_sigma_original=raw_noise, noise_sigma_normalized=normalized_noise,
            candidates=candidates, detections=[r for r in candidates if r['accepted']])
