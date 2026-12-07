"""Object-level false-positive filters for frozen no-structure candidates.

No spatial exclusion map. Proximity to copper is never a rejection criterion.
Decisions require measured geometry and image/profile evidence on the object.
"""
from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig
from pcb_scratch_clean_profile_experiment import cross_sections, ridge_strength
from evaluate_pcb_scratch_opencv import sample_line


@dataclass(frozen=True)
class CandidateFilterConfig:
    ring_radius_min: float = 35.
    ring_radius_max: float = 140.
    ring_radial_relative_tolerance: float = .05
    ring_tangent_degrees: float = 15.
    ring_min_tangent_fraction: float = .85
    ring_min_angular_span_degrees: float = 15.
    ring_min_image_support: float = .60
    edge_min_shoulder_correlation: float = .90
    edge_min_explained_fraction: float = .80
    edge_min_affine_gain: float = .25
    edge_max_affine_gain: float = 4.


def runs(binary):
    binary=np.asarray(binary,bool)
    boundaries=np.flatnonzero(np.diff(np.r_[False,binary,False]))
    return [(int(a),int(b)) for a,b in zip(boundaries[::2],boundaries[1::2])]


def bridge_short_gaps(binary, maximum_gap):
    result=np.asarray(binary,bool).copy()
    for a,b in runs(~result):
        if a>0 and b<len(result) and b-a<=maximum_gap:result[a:b]=True
    return result


def normals_on(points):
    i=np.arange(len(points))
    tangent=points[np.minimum(i+4,len(points)-1)]-points[np.maximum(i-4,0)]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-9)
    return tangent,np.column_stack((-tangent[:,1],tangent[:,0]))


def sample_values(image, points, normals, distances):
    columns=[]
    for distance in distances:
        xy=points+normals*distance
        columns.append(cv2.remap(image,xy[:,:1].astype(np.float32),xy[:,1:].astype(np.float32),
            cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel().astype(float))
    return np.asarray(columns).T


def ring_evidence(image, points, tangents, holes, width, noise, config):
    centers=np.asarray(holes,float)
    center=centers[np.argmin(np.linalg.norm(centers-points.mean(axis=0),axis=1))]
    radial=points-center
    distances=np.linalg.norm(radial,axis=1)
    radius=float(np.median(distances))
    rms=float(np.sqrt(np.mean((distances-radius)**2)))
    unit=radial/np.maximum(distances[:,None],1e-9)
    tangent_fraction=float(np.mean(np.abs(np.sum(unit*tangents,axis=1))<=math.sin(math.radians(config.ring_tangent_degrees))))
    angles=np.unwrap(np.arctan2(radial[:,1],radial[:,0]))
    span=float(np.degrees(np.ptp(angles)))
    geometry=(config.ring_radius_min<=radius<=config.ring_radius_max and
        rms<=max(3.,radius*config.ring_radial_relative_tolerance) and
        tangent_fraction>=config.ring_min_tangent_fraction and span>=config.ring_min_angular_span_degrees)
    evidence=dict(center_canonical=center.tolist(),radius=radius,radial_rms=rms,
        tangent_fraction=tangent_fraction,angular_span_degrees=span,geometry_matches=bool(geometry),
        image_ring_support=0.,reject=False)
    if not geometry:return evidence
    # A real annular edge must exist around the hole, beyond the candidate arc.
    azimuth=np.linspace(0,2*np.pi,72,endpoint=False)
    radii=np.arange(config.ring_radius_min-4,config.ring_radius_max+5,dtype=np.float32)
    x=center[0]+np.cos(azimuth[:,None])*radii[None]
    y=center[1]+np.sin(azimuth[:,None])*radii[None]
    samples=cv2.remap(image,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE).astype(float)
    gradient=np.abs(np.gradient(samples,axis=1))
    near=np.abs(radii-radius)<=max(4.,1.5*width+2.)
    threshold=max(3.,4*noise)
    support=float(np.mean(gradient[:,near].max(axis=1)>=threshold))
    valid_rays=(x[:,near].min(axis=1)>=0)&(x[:,near].max(axis=1)<image.shape[1])&(
        y[:,near].min(axis=1)>=0)&(y[:,near].max(axis=1)<image.shape[0])
    support=float(np.mean(gradient[valid_rays][:,near].max(axis=1)>=threshold)) if valid_rays.any() else 0.
    evidence.update(image_ring_support=support,valid_ring_ray_fraction=float(valid_rays.mean()),
        reject=bool(valid_rays.mean()>=.8 and support>=config.ring_min_image_support))
    return evidence


def sustained_clean_edge(query, clean, points, normals, width, query_noise, clean_noise, config):
    far=max(12.,4*width)
    middle=max(1.,width/2)
    offsets=np.array([-far,-.75*far,-.5*far,-middle,0,middle,.5*far,.75*far,far])
    source=sample_values(query,points,normals,offsets)
    shoulder=[0,1,2,6,7,8]
    q=source[:,shoulder]
    qleft=q[:,:3].mean(axis=1);qright=q[:,3:].mean(axis=1)
    source_step=qright-qleft
    source_threshold=max(3.,4*query_noise)
    clean_threshold=max(3.,4*clean_noise)
    trials=[]
    for shift in (-8.,-4.,0.,4.,8.):
        target=sample_values(clean,points+normals*shift,normals,offsets)
        b=target[:,shoulder]
        bleft=b[:,:3].mean(axis=1);bright=b[:,3:].mean(axis=1)
        clean_step=bright-bleft
        bc=b-b.mean(axis=1,keepdims=True);qc=q-q.mean(axis=1,keepdims=True)
        benergy=np.sum(bc*bc,axis=1)
        gain=np.sum(bc*qc,axis=1)/np.maximum(benergy,1e-9)
        offset=q.mean(axis=1)-gain*b.mean(axis=1)
        corr=np.sum(bc*qc,axis=1)/np.maximum(np.linalg.norm(bc,axis=1)*np.linalg.norm(qc,axis=1),1e-9)
        central_error=np.max(np.abs(source[:,3:6]-(gain[:,None]*target[:,3:6]+offset[:,None])),axis=1)
        # Propagate measured query/clean noise through the local affine fit;
        # this is not an independently tuned brightness cutoff.
        residual_tolerance=np.maximum(3.,4*np.sqrt(query_noise**2+(gain*clean_noise)**2))
        explained=((np.abs(source_step)>=source_threshold)&(np.abs(clean_step)>=clean_threshold)&
            (np.sign(source_step)==np.sign(clean_step))&(corr>=config.edge_min_shoulder_correlation)&
            (gain>=config.edge_min_affine_gain)&(gain<=config.edge_max_affine_gain)&
            (central_error<=residual_tolerance))
        bridged=bridge_short_gaps(explained,ScratchConfig().gap_kernel)
        longest=max((b-a for a,b in runs(bridged)),default=0)
        trials.append(dict(shift=shift,explained_fraction=float(explained.mean()),
            longest_explained_run_canonical_px=float(longest),median_shoulder_correlation=float(np.median(corr)),
            median_central_residual=float(np.median(central_error)),
            median_central_residual_tolerance=float(np.median(residual_tolerance)),
            novel_center_fraction=float(np.mean(central_error>residual_tolerance)),
            reject=bool(explained.mean()>=config.edge_min_explained_fraction and longest>=ScratchConfig().min_length)))
    best=max(trials,key=lambda row:(row['explained_fraction'],row['longest_explained_run_canonical_px']))
    return dict(best=best,trials=trials,reject=any(t['reject'] for t in trials),
        source_contrast_threshold=source_threshold,clean_contrast_threshold=clean_threshold)


def filter_candidate(query, clean, holes_canonical, candidate, query_noise, clean_noise, config=None):
    config=config or CandidateFilterConfig();base=ScratchConfig()
    vertices=np.float32(candidate['polyline_canonical'])
    points=sample_line(vertices,1.)
    tangents,normals=normals_on(points)
    length=float(np.linalg.norm(np.diff(vertices,axis=0),axis=1).sum())
    width=float(candidate['width_px'])
    values,_=cross_sections(query,points,normals,width)
    strength,_=ridge_strength(values)
    supported=strength>=max(base.min_two_sided_contrast,base.sensor_noise_sigma_multiplier*query_noise)
    closed=bridge_short_gaps(supported,base.gap_kernel)
    longest=max((b-a for a,b in runs(closed)),default=0)
    record=dict(candidate_id=candidate['candidate_id'],actual_centerline_length_canonical_px=length,
        width_canonical_px=width,actual_length_width_ratio=length/max(width,1e-9),
        straightness=float(np.linalg.norm(vertices[-1]-vertices[0])/max(length,1e-9)),
        ridge_supported_fraction=float(supported.mean()),longest_ridge_run_canonical_px=longest,
        reasons=[],remove=False,config=asdict(config))
    if length<base.min_length or length/max(width,1e-9)<base.min_length_width_ratio:
        record['reasons'].append('insufficient_actual_centerline_geometry')
    if supported.mean()<base.min_observed_support and longest<base.support_kernel:
        record['reasons'].append('fragmented_spot_like_support')
    ring=ring_evidence(query,points,tangents,holes_canonical,width,query_noise,config)
    record['ring']=ring
    if ring['reject']:record['reasons'].append('concentric_arc_with_observed_annular_edge')
    edge=sustained_clean_edge(query,clean,points,normals,width,query_noise,clean_noise,config)
    record['clean_edge']=edge
    if edge['reject']:record['reasons'].append('sustained_clean_edge_without_novel_center')
    record['remove']=bool(record['reasons'])
    return record
