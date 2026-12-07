"""Independent, evidence-gated local structure-mask opening experiment.

The existing detector is called unchanged. Only small mask corridors are
temporarily opened; noise estimation remains tied to the ORIGINAL mask.
"""
from dataclasses import dataclass, asdict, replace
import math

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchDetector, normalize, ridge_profile
from pcb_scratch_clean_profile_experiment import compare_clean_profile, cross_sections, ridge_strength


@dataclass(frozen=True)
class LocalMaskConfig:
    anchor_evidence: str = 'native_ridge'
    minimum_crossing_energy_fraction: float = .50
    maximum_open_fraction_of_structure: float = .05
    tensor_sigma_canonical_px: float = 3.


class LocalMaskDetector(ScratchDetector):
    def freeze_original_mask(self):
        self.fixed_structure_mask = self.structure_mask.copy()

    def noise_sigma(self, image):
        fixed = getattr(self, 'fixed_structure_mask', None)
        if fixed is None:
            return super().noise_sigma(image)
        residual = image.astype(np.float32)-cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.)
        values = residual[(self.board_mask > 0) & ~fixed]
        return 1.4826*float(np.median(np.abs(values-np.median(values))))

    def local_opening(self, original, baseline_result, settings):
        c = self.config
        H = baseline_result['homography']
        original_mask = self.fixed_structure_mask
        aligned = baseline_result['aligned']
        saturation = cv2.dilate((aligned >= 250).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        safe = (self.board_mask > 0) & ~saturation
        raw = baseline_result['raw_mask']
        x0, y0, x1, y1 = baseline_result['registration']['feature_search_crop_original']
        crop = original[y0:y1, x0:x1]
        centers = np.float32([[(x0+x1)/2, (y0+y1)/2], [(x0+x1)/2+100, (y0+y1)/2]])
        mapped = cv2.perspectiveTransform(centers[None], H)[0]
        scale = float(np.linalg.norm(mapped[1]-mapped[0])/100)
        native = normalize(crop, replace(c, normalization_sigma=c.normalization_sigma/scale))
        residual = crop.astype(np.float32)-cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.)
        native_noise = 1.4826*float(np.median(np.abs(residual-np.median(residual))))
        gx = cv2.Sobel(self.normal_template, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(self.normal_template, cv2.CV_32F, 0, 1, ksize=3)
        sigma = settings.tensor_sigma_canonical_px
        jxx = cv2.GaussianBlur(gx*gx, (0, 0), sigma)
        jxy = cv2.GaussianBlur(gx*gy, (0, 0), sigma)
        jyy = cv2.GaussianBlur(gy*gy, (0, 0), sigma)
        segments, widths, _, _ = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(native)
        records, eligible = [], []
        if segments is not None:
            for index, (segment, measured_width) in enumerate(zip(segments[:, 0], widths.ravel())):
                a, b = segment[:2].astype(float), segment[2:].astype(float)
                length = float(np.linalg.norm(b-a))
                if length*scale < c.min_length:
                    continue
                native_width = max(1., float(measured_width))
                width = max(1., native_width*scale)
                item = dict(seed_id=f'LOCAL_{index}', length_canonical_px=length*scale,
                    width_canonical_px=width, accepted=False, reasons=[])
                if width > c.max_width or length*scale/width < c.min_length_width_ratio:
                    item['reasons'].append('existing_width_or_elongation_filter')
                    records.append(item)
                    continue
                points = np.linspace(a, b, max(3, math.ceil(length)+1)).astype(np.float32)
                normal = np.array([-(b-a)[1], (b-a)[0]])/length
                choices = []
                for offset in (-2., -1., 0., 1., 2.):
                    shifted = points+normal*offset*max(1., native_width/4)
                    profile = ridge_profile(crop, shifted, native_width, c, native_noise)
                    choices.append((profile['two_sided_ridge_fraction'], shifted, profile))
                score, shifted, profile = max(choices, key=lambda value: value[0])
                item.update(profile)
                if score < c.min_two_sided_fraction:
                    item['reasons'].append('existing_two_sided_profile_filter')
                    records.append(item)
                    continue
                canonical = cv2.perspectiveTransform((shifted+[x0,y0])[None].astype(np.float32), H)[0]
                ix = np.clip(np.rint(canonical[:,0]).astype(int), 0, c.canvas-1)
                iy = np.clip(np.rint(canonical[:,1]).astype(int), 0, c.canvas-1)
                inside = ((canonical[:,0] >= 0) & (canonical[:,0] < c.canvas) &
                          (canonical[:,1] >= 0) & (canonical[:,1] < c.canvas))
                if settings.anchor_evidence == 'raw_anomaly':
                    anchor_signal = raw[iy,ix] > 0
                elif settings.anchor_evidence == 'native_ridge':
                    # Independent of the old pixel anomaly mask, but uses the
                    # SAME original-image two-sided contrast/noise threshold.
                    normals = np.repeat(normal[None], len(shifted), axis=0)
                    sections, _ = cross_sections(crop, shifted, normals, native_width)
                    strength, _ = ridge_strength(sections)
                    anchor_signal = strength >= max(c.min_two_sided_contrast,
                        c.sensor_noise_sigma_multiplier*native_noise)
                else:
                    raise ValueError('Unknown anchor evidence mode')
                anchors = inside & safe[iy,ix] & anchor_signal & ~original_mask[iy,ix]
                anchor_length = float(anchors.mean()*length*scale)
                item['anchor_length_canonical_px'] = anchor_length
                item['anchor_evidence'] = settings.anchor_evidence
                if anchor_length < c.support_kernel:
                    item['reasons'].append('insufficient_original_unmasked_anomaly_anchors')
                    records.append(item)
                    continue
                where = np.flatnonzero(anchors)
                lo, hi = int(where[0]), int(where[-1])
                part = canonical[lo:hi+1]
                px, py = ix[lo:hi+1], iy[lo:hi+1]
                masked = original_mask[py,px] & safe[py,px] & inside[lo:hi+1]
                item['bracketed_masked_sample_fraction'] = float(masked.mean())
                if not masked.any():
                    item['reasons'].append('no_mask_between_strong_anchors')
                    records.append(item)
                    continue
                direction = part[-1]-part[0]
                direction /= max(float(np.linalg.norm(direction)), 1e-9)
                xx, xy, yy = jxx[py,px][masked], jxy[py,px][masked], jyy[py,px][masked]
                energy = xx+yy
                cross_energy = direction[0]**2*xx+2*direction[0]*direction[1]*xy+direction[1]**2*yy
                crossing = float(cross_energy.sum()/max(float(energy.sum()), 1e-9))
                item['crossing_energy_fraction'] = crossing
                if crossing < settings.minimum_crossing_energy_fraction:
                    item['reasons'].append('parallel_to_clean_structure_or_no_orientation_evidence')
                    records.append(item)
                    continue
                candidate = dict(polyline_canonical=canonical[[0,-1]].tolist(), width_px=width)
                evidence = compare_clean_profile(aligned, self.normal_template, candidate,
                    baseline_result['noise_sigma_original'], self.template_noise)
                item['clean_profile_match_fraction'] = evidence['best']['matched_fraction']
                if evidence['remove_as_clean_structure']:
                    item['reasons'].append('clean_profile_explains_line')
                    records.append(item)
                    continue
                item.update(polyline_canonical=part[[0,-1]].tolist(),
                    polyline_original=(shifted[[lo,hi]]+[x0,y0]).tolist(),
                    priority=float(score*anchor_length*crossing))
                records.append(item)
                eligible.append(item)
        opening = np.zeros(original_mask.shape, np.uint8)
        limit = math.floor(np.count_nonzero(original_mask)*settings.maximum_open_fraction_of_structure)
        for item in sorted(eligible, key=lambda value: value['priority'], reverse=True):
            corridor = np.zeros_like(opening)
            cv2.polylines(corridor,[np.rint(item['polyline_canonical']).astype(np.int32)],False,
                1,max(1,min(round(c.max_width),math.ceil(item['width_canonical_px']))))
            corridor = ((corridor > 0) & original_mask & safe).astype(np.uint8)
            proposal = opening | corridor
            if np.count_nonzero(proposal) > limit:
                item['reasons'].append('five_percent_structure_opening_budget_exceeded')
                continue
            new_pixels = int(np.count_nonzero(proposal)-np.count_nonzero(opening))
            item.update(accepted=True, additional_opened_pixels=new_pixels)
            opening = proposal
        return opening > 0, records

    def detect_local_mask(self, original, alignment=None, settings=None):
        settings = settings or LocalMaskConfig()
        if getattr(self, 'fixed_structure_mask', None) is None:
            self.freeze_original_mask()
        # Before/after share alignment and the frozen noise-estimation support.
        first = super().detect(original, alignment=alignment)
        opening, seeds = self.local_opening(original, first, settings)
        try:
            self.structure_mask = self.fixed_structure_mask & ~opening
            second = super().detect(original, alignment=(first['aligned'], first['homography'],first['registration'])) if opening.any() else first
        finally:
            self.structure_mask = self.fixed_structure_mask.copy()
        return first, second, dict(opening=opening, seeds=seeds, settings=asdict(settings),
            original_mask=self.fixed_structure_mask, modified_mask=self.fixed_structure_mask & ~opening)
