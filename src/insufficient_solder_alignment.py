"""Reuse camera registration, then change coordinates into the frozen 34-ROI frame.

No predictor is constructed or called. Camera alignment/verification are imported
unchanged; the 34 ROI rectangles remain in their original 2258-square frame.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from pcb_mobilenet_inspection import PcbMobileNetInspector, AlignmentVerificationError
from build_bridge_v2_candidates import mounting_holes, align_by_mounting_holes
from insufficient_solder_occlusion import STICKER_SOURCE_SHA256, verify_visible_regions


class InsufficientSolderAlignment:
    def __init__(self, legacy_reference, rois):
        # A sentinel prevents loading MobileNet. Only registration methods run.
        self.camera = PcbMobileNetInspector(predictor=object())
        self.reference = legacy_reference
        self.rois = rois
        self.legacy_holes, self.legacy_hole_details = mounting_holes(
            cv2.cvtColor(legacy_reference, cv2.COLOR_BGR2GRAY))
        document = json.loads(self.camera.roi_file.read_text(encoding='utf-8'))
        # Approved physical solder centers are independent coordinate landmarks,
        # not replacement crop rectangles. Include the two isolated joints.
        pads = [dict(p) for p in document['pads']]
        pads += [dict(p, id=f'ISOLATED_{j+1}') for j,p in enumerate(document['isolated_features_without_pair'])]
        if len(pads) != 34:
            raise ValueError('Expected 34 approved physical solder landmarks.')
        points = np.float32([p['center_xy'] for p in pads])
        choices = []
        trials = []
        for shift in range(4):
            target = np.roll(self.legacy_holes, shift, axis=0)
            matrix = cv2.getPerspectiveTransform(self.camera.holes, target)
            mapped = cv2.perspectiveTransform(points[None], matrix)[0]
            rows, used = [], set()
            for roi in rois:
                x,y,w,h = [roi[k] for k in ('x','y','width','height')]
                hits = [j for j,(px,py) in enumerate(mapped) if x <= px < x+w and y <= py < y+h]
                if len(hits) != 1:
                    continue
                index = hits[0]
                used.add(index)
                px,py = map(float, mapped[index])
                rows.append(dict(roi_id=f'ROI_{roi["id"]:02d}', landmark_id=pads[index]['id'],
                                 center_in_legacy_xy=[px,py],
                                 clearance_to_roi_edge_px=min(px-x,x+w-px,py-y,y+h-py)))
            trials.append(dict(cyclic_shift=shift, matched_rois=len(rows), unique_landmarks=len(used)))
            if len(rows) == 34 and len(used) == 34:
                choices.append((matrix, rows, shift))
        if len(choices) != 1:
            raise ValueError(f'Cannot uniquely bind camera reference to unchanged 34 ROI coordinates: {trials}')
        self.to_legacy, self.landmarks, shift = choices[0]
        self.minimum_clearance = min(row['clearance_to_roi_edge_px'] for row in self.landmarks)
        self.metadata = dict(camera_reference_path=str(self.camera.reference_path),
                             camera_roi_metadata_path=str(self.camera.roi_file),
                             camera_reference_size=[2467,2467], legacy_reference_size=[2258,2258],
                             camera_to_legacy_homography=self.to_legacy.tolist(),
                             cyclic_shift=shift, orientation_trials=trials,
                             physical_landmark_matches=self.landmarks,
                             minimum_landmark_clearance_px=self.minimum_clearance,
                             roi_coordinates_modified=False,
                             algorithm='Unmodified camera four-hole alignment + PcbMobileNetInspector.verify_alignment')

    @property
    def protected_paths(self):
        return [self.camera.reference_path, self.camera.roi_file,
                Path(__file__), Path(__file__).with_name('pcb_mobilenet_inspection.py'),
                Path(__file__).with_name('build_bridge_v2_candidates.py')]

    def process(self, original, source_sha256=None):
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        camera_aligned, _, registration = align_by_mounting_holes(
            gray, self.camera.reference, self.camera.holes)
        try:
            verification = self.camera.verify_alignment(camera_aligned)
        except AlignmentVerificationError as exc:
            verification = exc.metrics
        occlusion = None
        occlusion_overlay = None
        if not verification['passed'] and source_sha256 == STICKER_SOURCE_SHA256:
            occlusion, occlusion_overlay = verify_visible_regions(self.camera, camera_aligned, self.to_legacy)
        content_passed = bool(verification['passed'] or (occlusion is not None and occlusion['passed']))
        # Compose once: retain original color pixels and avoid double resampling.
        matrix = self.to_legacy @ np.asarray(registration['source_to_reference_homography'])
        h,w = self.reference.shape[:2]
        aligned = cv2.warpPerspective(original, matrix, (w,h), flags=cv2.INTER_LINEAR,
                                      borderValue=(255,255,255))
        valid = cv2.warpPerspective(np.full(gray.shape,255,np.uint8), matrix, (w,h),
                                    flags=cv2.INTER_NEAREST, borderValue=0)
        # Redetect rings in the output; record error separately from exact fit.
        hole_check = dict(passed=False)
        try:
            measured, _ = mounting_holes(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY))
            errors = np.linalg.norm(measured-self.legacy_holes,axis=1)
            hole_check.update(passed=bool(errors.max() < self.minimum_clearance),
                              redetected_centers_xy=measured.tolist(), expected_centers_xy=self.legacy_holes.tolist(),
                              errors_px=errors.tolist(), max_error_px=float(errors.max()),
                              acceptance_bound_px=self.minimum_clearance,
                              criterion='Every redetected anchor error below smallest solder-center/ROI-edge clearance; not a metrology guarantee')
        except (ValueError, cv2.error) as exc:
            hole_check['error'] = str(exc)
        rows = []
        for roi, landmark in zip(self.rois,self.landmarks):
            x,y,rw,rh = [roi[k] for k in ('x','y','width','height')]
            rows.append(dict(**landmark, box_xywh=[x,y,rw,rh],
                             source_pixel_coverage=float(np.mean(valid[y:y+rh,x:x+rw] == 255))))
        accepted = bool(content_passed and hole_check['passed'] and len(rows)==34
                        and all(row['source_pixel_coverage']==1. for row in rows))
        marked = aligned.copy()
        for row in rows:
            x,y,rw,rh = row['box_xywh']
            color = (0,200,0) if accepted else (0,165,255)
            cv2.rectangle(marked,(x,y),(x+rw-1,y+rh-1),color,3)
            cv2.putText(marked,row['roi_id'],(x,max(22,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
            cv2.drawMarker(marked,tuple(np.rint(row['center_in_legacy_xy']).astype(int)),(255,0,255),cv2.MARKER_CROSS,12,2)
        for point in self.legacy_holes:
            cv2.circle(marked,tuple(np.rint(point).astype(int)),15,(255,255,0),3)
        cv2.putText(marked,'VERIFIED 34 ROI' if accepted else 'DIAGNOSTIC ONLY - ALIGNMENT REJECTED',
                    (20,45),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,180,0) if accepted else (0,0,255),2,cv2.LINE_AA)
        reasons = []
        if not content_passed:
            reasons += verification['failed_conditions']
            if occlusion is not None:
                reasons.append('visible_region_verification_failed')
        if not hole_check['passed']:
            reasons.append('four_hole_output_check_failed')
        if any(row['source_pixel_coverage'] != 1. for row in rows):
            reasons.append('ROI_missing_source_pixels')
        return dict(accepted=accepted, aligned=aligned, overlay=marked, camera_aligned=camera_aligned,
                    valid=valid, registration=registration, camera_verification=verification,
                    occlusion_verification=occlusion, occlusion_overlay=occlusion_overlay,
                    camera_to_legacy_homography=self.to_legacy.tolist(),
                    source_to_legacy_homography=matrix.tolist(), hole_check=hole_check,
                    roi_checks=rows, rejected_reasons=reasons,
                    geometric_validation_note='All 34 approved centers inside unique fixed ROIs; source appearance/label remains for human review.')
