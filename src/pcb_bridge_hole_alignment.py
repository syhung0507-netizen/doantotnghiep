"""OFFLINE EXPERIMENT: bridge-only hole verification; NOT deployed in camera.

Legacy/V2 registration is unchanged. This module is not wired into the GUI.

Hough proposes search regions only. An anchor needs either two supported ring
boundaries or a well-conditioned inner ellipse stable across intensity levels.
There is no unverified Hough-center fallback.
"""
import itertools
import cv2
import numpy as np

from build_bridge_v2_candidates import mounting_holes as legacy_holes


class HoleValidationError(ValueError):
    def __init__(self,message,diagnostics):
        super().__init__(message)
        self.diagnostics=diagnostics


def _sample(image, center, radius):
    angle=np.arange(72,dtype=np.float32)*np.float32(2*np.pi/72)
    x=center[0]+radius*np.cos(angle);y=center[1]+radius*np.sin(angle)
    return cv2.remap(image,x[:,None].astype(np.float32),y[:,None].astype(np.float32),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel().astype(float)


def _rings(image, box, corner, threshold_levels=None):
    # Whole board-relative corner, independent of radius/center of a bad Hough circle.
    unit=np.float32([[0,0],[1,0],[1,1],[0,1]])
    to_unit=cv2.getPerspectiveTransform(np.float32(box),unit)
    to_image=np.linalg.inv(to_unit)
    bounds=np.array([[0,0],[.30,.30]]) if corner==0 else (
        np.array([[.70,0],[1,.30]]) if corner==1 else (
        np.array([[.70,.70],[1,1]]) if corner==2 else np.array([[0,.70],[.30,1]])))
    a,b=bounds
    polygon=cv2.perspectiveTransform(np.float32([[a,[b[0],a[1]],b,[a[0],b[1]]]]),to_image)[0]
    # Include full rings that straddle the foreground-box edge. Candidate
    # CENTERS must still lie in the original corner; padding cannot admit jig anchors.
    x0,y0=np.maximum(0,np.floor(polygon.min(axis=0)).astype(int)-190)
    x1,y1=np.minimum(image.shape[::-1],np.ceil(polygon.max(axis=0)).astype(int)+190)
    patch=image[y0:y1,x0:x1]
    if not patch.size:
        return [],to_unit
    edges=cv2.Canny(cv2.GaussianBlur(patch,(5,5),1),25,75)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    # Soft focused rings can have no closed Canny boundary despite a clear
    # bright annulus. Local Otsu supplies additional contour proposals only;
    # they must pass the SAME ellipse/concentric/annulus evidence checks.
    _,binary=cv2.threshold(cv2.GaussianBlur(patch,(5,5),1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    binary_contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    tagged=[(c,'canny') for c in contours]+[(c,'local_otsu') for c in binary_contours]
    # Fixed 8-bit isophotes avoid dependence on one Otsu split in bright jig
    # corners. These are proposals, never confidence thresholds or SIFT gates.
    for level in (range(32,225,32) if threshold_levels is None else threshold_levels):
        _,isophote=cv2.threshold(cv2.GaussianBlur(patch,(5,5),1),level,255,cv2.THRESH_BINARY)
        level_contours,_=cv2.findContours(isophote,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        tagged.extend((c,f'isophote_{level}') for c in level_contours)
    fitted=[]
    for contour,proposal in tagged:
        if len(contour)<100:
            continue
        ellipse=cv2.fitEllipse(contour)
        center=np.array(ellipse[0])+[x0,y0];axes=np.array(ellipse[1])/2
        if (axes.min()<=50 or axes.max()>=190 or axes.min()/axes.max()<=.75
                or cv2.arcLength(contour,False)<=3*axes.mean()):
            continue
        position=cv2.perspectiveTransform(np.float32([[center]]),to_unit)[0,0]
        if not np.all((position>=a)&(position<=b)):
            continue
        theta=np.deg2rad(ellipse[2]);rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        normalized=((contour[:,0,:]-ellipse[0])@rotation)/axes
        radial=np.abs(np.linalg.norm(normalized,axis=1)-1)*axes.mean()
        bins=np.floor((np.arctan2(normalized[:,1],normalized[:,0])+np.pi)/(2*np.pi)*36).astype(int)%36
        coverage=len(np.unique(bins))/36
        residual=float(np.percentile(radial,90))
        # Canny edges on reflected/partly occluded rings are not perfect ellipses.
        # Bound radial residual to 6% of radius and require >=216 degrees of support.
        if coverage<.60 or residual>max(2.,.06*axes.mean()):
            continue
        fitted.append(dict(center_xy=center.tolist(),radius=float(axes.mean()),
                           radius_axes_px=axes.tolist(),angular_coverage=coverage,p90_radial_error_px=residual,
                           proposal=proposal,ellipse_angle_degrees=float(ellipse[2])))
    return fitted,to_unit


def _inner_transition(image, ring):
    """Check dark aperture -> brighter surrounding surface on the fitted ellipse.

    An outer edge has the opposite polarity. No second outer contour is needed.
    """
    angle=np.arange(72,dtype=np.float32)*np.float32(2*np.pi/72)
    axes=np.asarray(ring['radius_axes_px']);theta=np.deg2rad(ring['ellipse_angle_degrees'])
    rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    offsets=np.column_stack((np.cos(angle),np.sin(angle)))*axes
    offsets=offsets@rotation.T;center=np.asarray(ring['center_xy'])
    def sample(scale):
        p=center+scale*offsets
        return cv2.remap(image,p[:,0:1].astype(np.float32),p[:,1:2].astype(np.float32),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel().astype(float)
    contrast=sample(1.15)-sample(.85)
    return float(np.mean(contrast>=10)),float(np.median(contrast))


def _stable_inner_candidates(image,rings,to_unit,corner,diagnostics=None):
    """Certify one PHYSICAL boundary, not fictitious concentric isophote rings.

    Near-complete ellipses, tight residuals and center/radius stability over at
    least three distinct thresholds are required. Short arcs are not promoted.
    """
    corners=np.float32([[0,0],[1,0],[1,1],[0,1]])
    qualified=[]
    if diagnostics is not None:
        diagnostics.update(observations=[],qualified_observations=0,
                           policy=dict(min_levels=3,min_level_span=16,min_angular_coverage=.90,
                                       radial_p90_fraction=.03,max_radius_ratio=1.15,
                                       max_center_spread_fraction=.03,min_inner_transition_fraction=.60))
    for ring in rings:
        if not ring['proposal'].startswith('isophote_'):
            continue
        fraction,contrast=_inner_transition(image,ring)
        rejected=[]
        if ring['angular_coverage']<.90:rejected.append('incomplete_ellipse')
        if ring['p90_radial_error_px']>max(2.,.03*ring['radius']):rejected.append('radial_error')
        if fraction<.60 or contrast<10:rejected.append('not_inner_dark_to_bright_transition')
        if diagnostics is not None:
            diagnostics['observations'].append(dict(**ring,inner_transition_fraction=fraction,
                                                    inner_transition_median=contrast,rejected_reasons=rejected))
        if rejected:
            continue
        qualified.append(dict(**ring,threshold=int(ring['proposal'].split('_')[1]),
                              inner_transition_fraction=fraction,inner_transition_median=contrast))
    if diagnostics is not None:
        diagnostics['qualified_observations']=len(qualified)
    candidates=[]
    for seed in qualified:
        bound=max(2.,.03*seed['radius'])
        # Pick at most one observation per intensity level. Canny duplicates
        # and Otsu at the same level cannot inflate stability evidence.
        bylevel={}
        for ring in qualified:
            if (np.linalg.norm(np.array(ring['center_xy'])-seed['center_xy'])>bound or
                    max(ring['radius'],seed['radius'])/min(ring['radius'],seed['radius'])>1.15):
                continue
            level=ring['threshold']
            if level not in bylevel or ring['p90_radial_error_px']<bylevel[level]['p90_radial_error_px']:
                bylevel[level]=ring
        group=list(bylevel.values())
        levels=sorted(bylevel)
        # Three levels on the fixed 8-DN grid must span at least 16 DN.
        # Tight center, radial-error and polarity checks remain independent.
        if len(levels)<3 or levels[-1]-levels[0]<16:
            continue
        radii=[r['radius'] for r in group];radius=float(np.median(radii))
        if max(radii)/min(radii)>1.15:
            continue
        axes=np.array([r['radius_axes_px'] for r in group])
        axis_spans=axes.max(axis=0)/axes.min(axis=0)
        if axis_spans.max()>1.15:
            continue
        center=np.median([r['center_xy'] for r in group],axis=0)
        deviations=np.linalg.norm(np.array([r['center_xy'] for r in group])-center,axis=1)
        stability_bound=max(2.,.03*radius)
        if deviations.max()>stability_bound:
            continue
        representative=min(group,key=lambda r:r['p90_radial_error_px'])
        location=cv2.perspectiveTransform(np.float32([[center]]),to_unit)[0,0]
        candidate=dict(center_xy=center.tolist(),inner=representative,outer=None,
                       validation_method='stable_inner_ellipse',thresholds=levels,observations=group,
                       center_spread_max_px=float(deviations.max()),center_spread_bound_px=stability_bound,
                       axis_span_ratios=axis_spans.tolist(),
                       radius_range_px=[min(radii),max(radii)],aperture_radius_px=radius,
                       board_corner_distance=float(np.linalg.norm(location-corners[corner])))
        existing=next((c for c in candidates if np.linalg.norm(np.array(c['center_xy'])-center)<10),None)
        score=(-len(levels),float(deviations.max())/radius)
        if existing is None:
            candidate['_score']=score;candidates.append(candidate)
        elif score<existing['_score']:
            candidate['_score']=score;candidates[candidates.index(existing)]=candidate
    for c in candidates:c.pop('_score')
    return sorted(candidates,key=lambda c:c['board_corner_distance'])


def mounting_holes(image):
    if image is None or image.ndim!=2:
        raise HoleValidationError('Expected a grayscale PCB frame',dict(valid_holes=0))
    # Keep the known PCB/jig region selection and coarse proposal policy.
    _,old=legacy_holes(image)
    box=np.float32(old[0]['pcb_search_polygon_xy'])
    corners=np.float32([[0,0],[1,0],[1,1],[0,1]])
    diagnostics=dict(method='paired rings OR stable inner ellipse; no raw Hough fallback',
                     corners=[],valid_holes=0,pcb_search_polygon_xy=box.tolist())
    centers=[];details=[];radii=[]
    for corner in range(4):
        rings,to_unit=_rings(image,box,corner)
        pairs=[]
        for a,b in itertools.combinations(rings,2):
            inner,outer=sorted((a,b),key=lambda r:r['radius'])
            ri,ro=inner['radius'],outer['radius']
            distance=float(np.linalg.norm(np.array(inner['center_xy'])-outer['center_xy']))
            if not (.40<=ri/ro<=.88 and distance<=max(6.,.10*ro)):
                continue
            center=np.mean([inner['center_xy'],outer['center_xy']],axis=0)
            middle=_sample(image,center,(ri+ro)/2)
            inside=_sample(image,center,.75*ri);outside=_sample(image,center,1.15*ro)
            contrast=middle-np.maximum(inside,outside)
            fraction=float(np.mean(contrast>=10))
            if fraction<.60 or float(np.median(contrast))<10:
                continue
            location=cv2.perspectiveTransform(np.float32([[center]]),to_unit)[0,0]
            pairs.append(dict(center_xy=center.tolist(),inner=inner,outer=outer,
                              validation_method='paired_rings',aperture_radius_px=inner['radius'],
                              concentric_error_px=distance,annulus_fraction=fraction,
                              annulus_median_contrast=float(np.median(contrast)),
                              board_corner_distance=float(np.linalg.norm(location-corners[corner]))))
        candidates=[]
        for pair in sorted(pairs,key=lambda p:p['board_corner_distance']):
            if not any(np.linalg.norm(np.array(pair['center_xy'])-p['center_xy'])<10 for p in candidates):
                candidates.append(pair)
        paired_candidates=list(candidates)
        inner_candidates=[]
        inner_diagnostics=None
        if not candidates:
            # Extra uniformly spaced levels are for checking center stability,
            # never for relaxing SIFT or modifying successful paired anchors.
            inner_rings,_=_rings(image,box,corner,threshold_levels=tuple(range(8,249,8)))
            inner_diagnostics={}
            inner_candidates=_stable_inner_candidates(image,inner_rings,to_unit,corner,inner_diagnostics)
            candidates=inner_candidates
        entry=dict(corner=['TL','TR','BR','BL'][corner],ring_candidates=len(rings),
                   validated_pairs=paired_candidates,validated_inner_boundaries=inner_candidates,
                   inner_stability_diagnostics=inner_diagnostics,
                   hough=old[corner],passed=False)
        diagnostics['corners'].append(entry)
        if not candidates or (len(candidates)>1 and
                candidates[1]['board_corner_distance']-candidates[0]['board_corner_distance']<.05):
            raise HoleValidationError(f'Unverified/ambiguous {entry["corner"]} mounting ring; homography not computed',diagnostics)
        chosen=candidates[0];center=np.array(chosen['center_xy'])
        old_center=np.array(old[corner]['refined_center_xy'])
        # Preserve old proven anchors/pixels only AFTER independent ring validation.
        # A zero-fit coarse center can never take this path.
        preserved=bool(chosen['validation_method']=='paired_rings' and old[corner]['fitted_ring_contours']>0 and
                       np.linalg.norm(old_center-center)<=max(6.,.10*chosen['outer']['radius']))
        if preserved:
            center=old_center
        entry.update(passed=True,selected_center_xy=center.tolist(),preserved_verified_legacy_center=preserved,
                     validation_method=chosen['validation_method'],selected_evidence=chosen)
        diagnostics['valid_holes']+=1
        # Compare the aperture radius for ALL corners, not a mix of inner and
        # outer radii when one corner has no visible outer boundary.
        centers.append(center);radii.append(chosen['aperture_radius_px'])
        details.append({**old[corner],'refined_center_xy':center.tolist(),'confidence':entry,
                        'center_validated':True,'raw_hough_used':False})
    points=np.array(centers,np.float32)
    lengths=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)
    if (not cv2.isContourConvex(points) or lengths.min()<image.shape[1]*.25
            or lengths.max()/lengths.min()>1.3 or max(radii)/min(radii)>1.35):
        raise HoleValidationError('Four verified ring centers disagree in PCB geometry/radius',diagnostics)
    return points,details


def align_by_mounting_holes(image,reference,reference_holes):
    holes,details=mounting_holes(image)
    if (holes.shape!=(4,2) or not np.isfinite(holes).all() or len(details)!=4
            or not all(d.get('center_validated') for d in details)):
        raise HoleValidationError('Exactly four finite, verified centers are required',dict(valid_holes=len(holes)))
    # This call is unreachable until all FOUR anchors have been validated.
    H=cv2.getPerspectiveTransform(holes,np.float32(reference_holes))
    h,w=reference.shape
    aligned=cv2.warpPerspective(image,H,(w,h),flags=cv2.INTER_LINEAR,borderValue=255)
    valid=cv2.warpPerspective(np.full(image.shape,255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
    mapped=cv2.perspectiveTransform(holes[None],H)[0]
    return aligned,valid,dict(method='bridge-only four anchors verified by paired rings or stable inner ellipses',
        source_to_reference_homography=H.tolist(),source_hole_centers_xy=holes.tolist(),
        reference_hole_centers_xy=np.asarray(reference_holes).tolist(),
        corner_order=['top_left','top_right','bottom_right','bottom_left'],hole_detection=details,
        max_anchor_mapping_error_px=float(np.linalg.norm(mapped-reference_holes,axis=1).max()),
        anchor_error_note='Fit residual only; unchanged independent SIFT verification is still required',
        solder_geometry_used_for_fit=False,all_four_centers_verified=True,raw_hough_fallback=False)
