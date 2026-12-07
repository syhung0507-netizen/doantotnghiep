"""Experimental, independent OpenCV scratch detector. No camera/model imports.

Coordinates returned to callers are in the original camera frame. Calibration
uses only declared clean images, never scratch labels or hand-drawn geometry.
"""

from dataclasses import asdict, dataclass, replace
import heapq
import math

import cv2
import numpy as np

from build_bridge_v2_candidates import mounting_holes


@dataclass(frozen=True)
class ScratchConfig:
    canvas: int = 1536
    hole_margin: int = 120
    source_feature_width: int = 1400
    reference_feature_width: int = 1000
    min_registration_inliers: int = 20
    min_registration_ratio: float = .30
    min_registration_span: float = .45
    registration_ransac_px: float = 3.
    min_background_level: int = 20
    normalization_sigma: float = 25.
    ridge_kernel: int = 11
    min_ridge_response: float = 3.
    normal_ridge_margin: float = 3.
    normal_quantile: float = .90
    min_photo_difference: float = 3.
    edge_frequency: float = .40
    edge_exclusion_radius: int = 2
    gap_kernel: int = 9
    support_kernel: int = 17
    angle_step: int = 15
    min_length: float = 60.
    max_width: float = 10.
    min_length_width_ratio: float = 12.
    min_rotated_aspect: float = 4.
    min_linearity: float = 6.
    max_circularity: float = .35
    min_observed_support: float = .40
    max_component_area: int = 30000
    min_two_sided_contrast: float = 3.
    min_two_sided_fraction: float = .60
    sensor_noise_sigma_multiplier: float = 4.
    max_normal_profile_fraction: float = .50

    def dictionary(self):
        return asdict(self)


def normalize(image, config):
    gray = image.astype(np.float32)
    background = cv2.GaussianBlur(gray, (0, 0), config.normalization_sigma)
    flattened = np.clip(128*(gray+1)/np.maximum(background+1, 21), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(2., (16, 16)).apply(flattened)


def ridges(image, config):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.ridge_kernel, config.ridge_kernel))
    return np.maximum(cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel),
                      cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel))


def line_kernel(length, angle):
    kernel = np.zeros((length, length), np.uint8)
    center = (length-1)/2
    dx, dy = center*math.cos(math.radians(angle)), center*math.sin(math.radians(angle))
    a = (round(center-dx), round(center-dy))
    b = (round(center+dx), round(center+dy))
    cv2.line(kernel, a, b, 1, 1)
    return kernel


def directional_support(raw, config):
    supported = np.zeros_like(raw)
    for angle in range(0, 180, config.angle_step):
        joined = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, line_kernel(config.gap_kernel, angle))
        supported |= cv2.morphologyEx(joined, cv2.MORPH_OPEN, line_kernel(config.support_kernel, angle))
    return supported


def thin(binary):
    """Zhang-Suen thinning on a component crop (no contrib dependency)."""
    image = np.pad(binary.astype(bool), 1)
    for _ in range(100):
        changed = False
        for phase in (0, 1):
            p = [image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
                 image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2]]
            count = np.sum(p, axis=0)
            transitions = sum((~p[i] & p[(i+1)%8]).astype(np.uint8) for i in range(8))
            remove = image[1:-1, 1:-1] & (count >= 2) & (count <= 6) & (transitions == 1)
            if phase == 0:
                remove &= ~(p[0] & p[2] & p[4]) & ~(p[2] & p[4] & p[6])
            else:
                remove &= ~(p[0] & p[2] & p[6]) & ~(p[0] & p[4] & p[6])
            if np.any(remove):
                image[1:-1, 1:-1][remove] = False
                changed = True
        if not changed:
            break
    return image[1:-1, 1:-1].astype(np.uint8)


def longest_skeleton_path(binary):
    skeleton = thin(binary)
    yy, xx = np.nonzero(skeleton)
    if len(xx) < 2:
        return []
    nodes = set(zip(xx.tolist(), yy.tolist()))

    def farthest(start):
        distances, previous = {start: 0.}, {}
        queue = [(0., start)]
        while queue:
            distance, point = heapq.heappop(queue)
            if distance > distances[point]:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not dx and not dy:
                        continue
                    neighbor = (point[0]+dx, point[1]+dy)
                    candidate = distance+(math.sqrt(2) if dx and dy else 1.)
                    if neighbor in nodes and candidate < distances.get(neighbor, math.inf):
                        distances[neighbor], previous[neighbor] = candidate, point
                        heapq.heappush(queue, (candidate, neighbor))
        return max(distances, key=distances.get), previous

    start, _ = farthest((int(xx[0]), int(yy[0])))
    end, previous = farthest(start)
    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return path[::-1]


def ridge_profile(image, points, width, config, noise_sigma=0.):
    """Distinguish a narrow ridge/valley from a single copper-boundary step.

    A real thin ridge is brighter (or darker) than BOTH neighboring sides.
    A step edge is brighter on one side and darker on the other. Geometry is
    still required separately; this test alone can never classify a scratch.
    """
    points = np.asarray(points, np.float32)
    indices = np.arange(len(points))
    tangent = points[np.minimum(indices+4, len(points)-1)]-points[np.maximum(indices-4, 0)]
    norm = np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))/norm
    offset = max(4., 1.5*width+2.)

    def sample(distance):
        coordinates = points+normal*distance
        return cv2.remap(image, coordinates[:, 0:1].astype(np.float32),
                         coordinates[:, 1:2].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).ravel().astype(float)

    left = .5*(sample(-offset)+sample(-offset-2))
    right = .5*(sample(offset)+sample(offset+2))
    centers = np.stack([sample(-1), sample(0), sample(1)])
    contrast = np.maximum(centers.max(axis=0)-np.maximum(left, right),
                          np.minimum(left, right)-centers.min(axis=0))
    threshold = max(config.min_two_sided_contrast, config.sensor_noise_sigma_multiplier*noise_sigma)
    return dict(two_sided_ridge_fraction=float(np.mean(contrast >= threshold)),
                median_two_sided_contrast=float(np.median(contrast)), two_sided_contrast_threshold=threshold)


def component_geometry(binary, observed, config):
    """Reject spots/blocks using geometry; brightness alone cannot pass here."""
    y, x = np.nonzero(binary)
    area = len(x)
    if area < 3:
        return dict(area=area, accepted=False, reasons=['tiny_component'])
    coordinates = np.column_stack((x, y)).astype(np.float32)
    _, sides, _ = cv2.minAreaRect(coordinates)
    major, minor = max(sides), max(1., min(sides))
    distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 3)
    width = max(1., 2*float(np.percentile(distance[binary > 0], 80))-1.)
    length = area/width
    eigenvalues = np.linalg.eigvalsh(np.cov(coordinates.T))
    linearity = float(eigenvalues[-1]/max(eigenvalues[0], .01))
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    circularity = 4*math.pi*area/max(perimeter*perimeter, 1.)
    support = float(np.count_nonzero(observed & (binary > 0)))/area
    reasons = []
    for condition, reason in [
        (major < config.min_length or length < config.min_length, 'too_short'),
        (width > config.max_width, 'too_wide'),
        (length/width < config.min_length_width_ratio, 'low_length_width_ratio'),
        (major/minor < config.min_rotated_aspect, 'spot_or_bent_block'),
        (linearity < config.min_linearity, 'non_linear_or_branching_blob'),
        (circularity > config.max_circularity, 'compact_spot'),
        (support < config.min_observed_support, 'unsupported_gap_bridge'),
        (area > config.max_component_area, 'large_structure')]:
        if condition:
            reasons.append(reason)
    return dict(area=area, estimated_length=float(length), rotated_span=float(major),
        width_px=width, length_width_ratio=length/width, rotated_aspect=float(major/minor),
        linearity=linearity, circularity=circularity, observed_support=support,
        accepted=not reasons, reasons=reasons)


class RegistrationError(ValueError):
    pass


class ScratchDetector:
    def __init__(self, reference_image, reference_holes, config=None):
        self.config = config or ScratchConfig()
        c = self.config
        target = np.float32([[c.hole_margin, c.hole_margin], [c.canvas-c.hole_margin, c.hole_margin],
                             [c.canvas-c.hole_margin, c.canvas-c.hole_margin], [c.hole_margin, c.canvas-c.hole_margin]])
        self.reference_homography = cv2.getPerspectiveTransform(np.float32(reference_holes), target)
        self.reference = cv2.warpPerspective(reference_image, self.reference_homography, (c.canvas, c.canvas), borderValue=255)
        self.feature_scale = c.reference_feature_width/c.canvas
        self.sift = cv2.SIFT_create(nfeatures=6000)
        self.feature_mask = np.zeros((c.reference_feature_width, c.reference_feature_width), np.uint8)
        self.feature_mask[40:-40, 40:-40] = 255
        self.reference_keys, self.reference_desc = self.sift.detectAndCompute(self.feature_image(self.reference, c.reference_feature_width), self.feature_mask)
        if self.reference_desc is None:
            raise RegistrationError('Clean reference has no reliable PCB features')
        self.normal_template = None

    @staticmethod
    def feature_image(image, width):
        small = cv2.resize(image, (width, round(image.shape[0]*width/image.shape[1])), interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(2., (8, 8)).apply(small)

    def align(self, image):
        c = self.config
        try:
            holes, _ = mounting_holes(image)
        except ValueError as exc:
            raise RegistrationError('PCB search region not found; no scratch verdict: '+str(exc)) from exc
        lower = holes.min(axis=0)
        upper = holes.max(axis=0)
        margin = .15*(upper-lower)
        x0, y0 = np.maximum(0, np.floor(lower-margin)).astype(int)
        x1, y1 = np.minimum(np.array(image.shape[::-1]), np.ceil(upper+margin)).astype(int)
        crop = image[y0:y1, x0:x1]
        keys, descriptors = self.sift.detectAndCompute(self.feature_image(crop, c.source_feature_width), None)
        if descriptors is None:
            raise RegistrationError('Image has no feature descriptors; no scratch verdict')
        unique = {}
        for pair in cv2.BFMatcher().knnMatch(descriptors, self.reference_desc, k=2):
            if len(pair) == 2 and pair[0].distance < .75*pair[1].distance:
                match = pair[0]
                if match.trainIdx not in unique or match.distance < unique[match.trainIdx].distance:
                    unique[match.trainIdx] = match
        matches = list(unique.values())
        if len(matches) < c.min_registration_inliers:
            raise RegistrationError(f'Only {len(matches)} unique PCB matches; no scratch verdict')
        src = np.float32([keys[m.queryIdx].pt for m in matches])
        dst = np.float32([self.reference_keys[m.trainIdx].pt for m in matches])
        homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, c.registration_ransac_px)
        if homography is None:
            raise RegistrationError('PCB homography could not be estimated')
        selected = inliers.ravel() > 0
        supported = int(selected.sum())
        span = np.ptp(dst[selected], axis=0)/c.reference_feature_width if supported else [0, 0]
        if supported < c.min_registration_inliers or supported/len(matches) < c.min_registration_ratio or min(span) < c.min_registration_span:
            raise RegistrationError(f'Insufficient spatial PCB support: {supported}/{len(matches)}, span={list(span)}')
        source_scale = c.source_feature_width/crop.shape[1]
        source_to_crop_features = np.array([[source_scale, 0, -source_scale*x0],
                                           [0, source_scale, -source_scale*y0], [0, 0, 1.]])
        full = np.diag([1/self.feature_scale, 1/self.feature_scale, 1.]) @ homography @ source_to_crop_features
        if not np.isfinite(full).all() or abs(np.linalg.det(full)) < 1e-10:
            raise RegistrationError('Invalid PCB homography')
        aligned = cv2.warpPerspective(image, full, (c.canvas, c.canvas), borderValue=255)
        valid = cv2.warpPerspective(np.full(image.shape, 255, np.uint8), full, (c.canvas, c.canvas), flags=cv2.INTER_NEAREST)
        if np.mean(valid[60:-60, 60:-60] == 255) < .995:
            raise RegistrationError('PCB region is missing camera pixels')
        return aligned, full, dict(matches=len(matches), inliers=supported, inlier_fraction=supported/len(matches), feature_span=np.asarray(span).tolist(),
                                  feature_search_crop_original=[int(x0), int(y0), int(x1), int(y1)])

    def calibrate(self, aligned_clean_images):
        c = self.config
        stack = np.stack([normalize(image, c) for image in aligned_clean_images])
        response = np.stack([ridges(image, c) for image in stack])
        self.normal_template = np.median(stack, axis=0).astype(np.uint8)
        self.normal_ridge = np.quantile(response, c.normal_quantile, axis=0).astype(np.float32)
        edge_frequency = np.mean(np.stack([cv2.Canny(image, 60, 120) > 0 for image in stack]), axis=0)
        # Any strong edge observed in a clean calibration view is a possible
        # circuit/text boundary, even if illumination moves it between views.
        stable_edges = ((edge_frequency > 0) | (cv2.Canny(self.normal_template, 40, 80) > 0)).astype(np.uint8)
        # The accepted feature reprojection tolerance bounds a legitimate edge
        # offset. Suppress the corresponding canonical-pixel neighborhood.
        radius = max(c.edge_exclusion_radius, math.ceil(c.registration_ransac_px/self.feature_scale))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        self.structure_mask = cv2.dilate(stable_edges, kernel) > 0
        self.board_mask = np.zeros((c.canvas, c.canvas), np.uint8)
        self.board_mask[60:-60, 60:-60] = 255
        self.template_noise = self.noise_sigma(self.normal_template)

    def noise_sigma(self, image):
        residual = image.astype(np.float32)-cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.)
        flat = (self.board_mask > 0) & ~self.structure_mask
        values = residual[flat]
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
        valid = (self.board_mask > 0) & ~self.structure_mask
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
            structure_mask=self.structure_mask, normalized=normalized,
            noise_sigma_original=raw_noise, noise_sigma_normalized=normalized_noise,
            candidates=candidates, detections=[r for r in candidates if r['accepted']])
