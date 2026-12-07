"""Independent experiment: local artwork/solder UNKNOWN and transverse grooves.

Uses the same Otsu/skeleton/tensor/distance-transform direction/width mechanism.
No original module, image, ROI, annotation, model or GUI is modified.
"""
from dataclasses import dataclass,asdict
import cv2
import numpy as np

from pcb_scratch_opencv import thin,normalize,ScratchConfig
from pcb_scratch_trace_continuity import remap
from pcb_scratch_trace_continuity_unknown import (
    ContinuityConfig as UnknownConfig,build_design_reference as old_design,
    continuity_events as old_events,visible_fragments)
from pcb_scratch_trace_reference_multitone import TraceReferenceConfig,detect_trace_anomaly_lines


@dataclass(frozen=True)
class ContinuityConfig(UnknownConfig):
    ink_minimum_level: float = 185.
    ink_local_contrast: float = 20.
    ink_margin: int = 3
    ink_bright_fraction: float = .65
    unknown_border_guard: int = 20
    solder_core_scale: float = 1.
    glare_extension_limit: int = 10
    glare_minimum_level: float = 185.
    glare_local_contrast: float = 20.
    local_probe_near: int = 4
    local_probe_far: int = 8


def rebuild_geometry(clean,design,unknown,c):
    """Same formulas as legacy geometry, with the new observation domain."""
    roi=design['roi'];via=design['via']
    smooth=cv2.GaussianBlur(clean,(0,0),2.)
    threshold,_=cv2.threshold(smooth[roi>0].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    material=((smooth>threshold)&(roi>0)&(~unknown)&(via==0)).astype(np.uint8)
    material=cv2.morphologyEx(material,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    material[unknown]=0;material[via>0]=0
    skeleton=thin(material);distance=cv2.distanceTransform(material,cv2.DIST_L2,3)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
    xx=cv2.GaussianBlur(gx*gx,(0,0),5.);yy=cv2.GaussianBlur(gy*gy,(0,0),5.);xy=cv2.GaussianBlur(gx*gy,(0,0),5.)
    coherence=np.sqrt((xx-yy)**2+4*xy**2)/np.maximum(xx+yy,1e-5)
    angle=.5*np.arctan2(2*xy,xx-yy)+np.pi/2
    good=(skeleton>0)&(distance*2>=c.minimum_track_width)&(distance*2<=c.maximum_track_width)&(coherence>=c.minimum_orientation_coherence)
    if good.sum()<100:raise ValueError('Insufficient visible track geometry; no verdict')
    _,nearest=cv2.distanceTransformWithLabels((~good).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    def lookup(values):
        bank=np.zeros(int(nearest.max())+1,np.float32);bank[nearest[good]]=values[good]
        return bank[nearest]
    tx=lookup(np.cos(angle));ty=lookup(np.sin(angle));width=lookup(2*distance)
    valid=(material>0)&(distance>=2)&(distance*2>=.20*width)&(~unknown)&(via==0)
    design.update(material=material,skeleton=skeleton,distance=distance,tx=tx,ty=ty,width=width,valid=valid)
    design.pop('_visible_flank_geometry_cache',None)


def build_local_reference(clean,query,pads,config=None):
    c=config or ContinuityConfig();design=old_design(clean,c)
    old_unknown=design['unknown'].copy();q=normalize(query,ScratchConfig())
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))
    search=np.zeros(clean.shape,np.uint8)
    for _,(x0,y0,x1,y1) in design['metadata']['explicit_artwork_boxes']:search[y0:y1,x0:x1]=1
    # Unverified automatic boxes also contain copper edges and mounting rings.
    # For this known board use verified artwork locations, never promote those
    # arbitrary bright structures into an ink mask.
    ink_seeds=[]
    for im in [clean,q]:
        ridge=cv2.morphologyEx(im,cv2.MORPH_TOPHAT,kernel)
        seed=((im>=c.ink_minimum_level)&(ridge>=c.ink_local_contrast)&(search>0)).astype(np.uint8)
        seed=cv2.morphologyEx(seed,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        ink_seeds.append(seed)
    near_reference_ink=cv2.dilate(ink_seeds[0],cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    ink=ink_seeds[0]|(ink_seeds[1]&near_reference_ink)
    # Raw-image levels retain bright centers of thick glyphs that flattening
    # can attenuate. Search only known artwork windows, not arbitrary bright PCB.
    for _,(x0,y0,x1,y1) in design['metadata']['explicit_artwork_boxes']:
        block=query[y0:y1,x0:x1]
        low,high=np.percentile(block,[20,99])
        if high-low<20:continue
        seed=(block>=low+c.ink_bright_fraction*(high-low)).astype(np.uint8)
        seed=cv2.morphologyEx(seed,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        ink[y0:y1,x0:x1]|=seed
    ink=cv2.dilate(ink,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*c.ink_margin+1,)*2))
    solder=np.zeros(clean.shape,np.uint8);envelope=np.zeros_like(solder)
    pad_records=[]
    for pad in pads:
        center=tuple(np.rint(pad['center']).astype(int));radius=max(3,round(pad['radius']*c.solder_core_scale))
        cv2.circle(solder,center,radius,1,-1)
        cv2.circle(envelope,center,radius+c.glare_extension_limit,1,-1)
        pad_records.append(dict(pad_id=pad['id'],center=list(map(int,center)),core_radius=radius,maximum_glare_radius=radius+c.glare_extension_limit))
    # Only wide bright lobes connected to known metal cores can extend UNKNOWN.
    # Thin bright scratch lines outside the core do not survive this opening.
    local=cv2.morphologyEx(q,cv2.MORPH_TOPHAT,kernel)
    glare=((q>=c.glare_minimum_level)&(local>=c.glare_local_contrast)&(envelope>0)).astype(np.uint8)
    glare=cv2.morphologyEx(glare,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    cc,labels,_,_=cv2.connectedComponentsWithStats(glare,8)
    attached=np.zeros_like(glare)
    touch=cv2.dilate(solder,np.ones((3,3),np.uint8))>0
    for k in range(1,cc):
        own=labels==k
        if np.any(own&touch):attached[own]=1
    unknown=(ink>0)|(solder>0)|(attached>0)
    observation_domain=np.zeros(clean.shape,bool);b=c.unknown_border_guard;observation_domain[b:-b,b:-b]=True
    unknown&=observation_domain
    # Pins may overlap the legacy cavity mask. Keep pin regions UNKNOWN; other
    # reference vias remain normal design exclusions, not scratch candidates.
    design['via']=design['via'].copy();design['via'][solder>0]=0
    rebuild_geometry(clean,design,unknown,c)
    design.update(unknown=unknown,artwork=ink,old_unknown=old_unknown,
        unknown_ink=ink>0,unknown_solder=solder>0,unknown_glare=attached>0)
    state=np.zeros(clean.shape,np.uint8);state[design['valid']]=1;state[design['via']>0]=3;state[unknown]=2
    design['observation_state']=state
    design['metadata'].update(config=asdict(c),pad_regions=pad_records,
        unknown_policy='localized ink strokes, projected solder cores, attached bounded glare; no hidden verdict',
        geometry_mechanism_unchanged=True,geometry_arrays_recomputed_for_new_visibility=True,
        old_unknown_pixels=int(old_unknown.sum()),unknown_pixels=int(unknown.sum()),
        unknown_ink_pixels=int(ink.sum()),unknown_solder_pixels=int(solder.sum()),unknown_glare_pixels=int(attached.sum()),
        no_pixel_perfect_segmentation_guarantee=True)
    return design


def continuity_events(query,design,config=None):
    c=config or ContinuityConfig();events=old_events(query,design,c)
    q=events['normalized'];y,x=np.indices(q.shape,dtype=np.float32)
    tx,ty=design['tx'],design['ty'];measure=[];visible=[]
    for delta in [-c.local_probe_far,-c.local_probe_near,c.local_probe_near,c.local_probe_far]:
        sx=x+delta*tx;sy=y+delta*ty
        measure.append(remap(q,sx,sy))
        visible.append((remap(design['material'],sx,sy)>.95)&
            (remap(design['unknown'].astype(np.uint8),sx,sy)<.01)&(remap(design['via'],sx,sy)<.01))
    # A small ridge/groove on an otherwise continuous conductor is sufficient;
    # no requirement that the conductor disappear or lose its complete width.
    before=(measure[0]+measure[1])/2;after=(measure[2]+measure[3])/2
    a=q-before;b=q-after
    response=np.minimum(np.abs(a),np.abs(b))
    local=design['valid']&(~design['unknown'])&np.logical_and.reduce(visible)
    local&=(a*b>0)&(response>=events['threshold'])
    local&=np.abs(before-after)<=2*events['threshold']
    events['legacy_event_mask']=events['event_mask'].copy()
    events['local_deformation_mask']=local
    events['local_deformation_response']=np.where(local,response,0)
    events['event_mask']|=local
    events['event_mask'][design['unknown']]=False
    return events


def _propose_deformations(query,H,design,config=None):
    c=config or ContinuityConfig();events=continuity_events(query,design,c)
    eligible=(design['roi']>0)&(design['artwork']==0)&(design['via']==0)
    generated=detect_trace_anomaly_lines(events['ridge'],events['noise'],H,eligible,
        TraceReferenceConfig(analysis_scale=1.))
    # A crossing can be visible as separated interruption anchors on several
    # tracks. Propose lines from those anchors, then require real ridge support
    # between them; never turn a joined design gap into invented scratch pixels.
    ridge_binary=(events['ridge']>=events['threshold'])&eligible
    anchors=(events['event_mask']&ridge_binary).astype(np.uint8)
    # The evidence occupies the center of each track, so its spacing can be
    # larger than the visible background gap. Bound anchor spacing by the
    # largest modeled conductor width; ridge evidence remains mandatory.
    lines=cv2.HoughLinesP(anchors,1,np.pi/180,threshold=20,minLineLength=60,maxLineGap=c.unknown_search_limit)
    ridge_width=cv2.distanceTransform(ridge_binary.astype(np.uint8),cv2.DIST_L2,3)*2
    inverse=np.linalg.inv(H)
    if lines is not None:
        for k,line in enumerate(lines[:,0]):
            a,b=line[:2].astype(float),line[2:].astype(float);length=float(np.linalg.norm(b-a))
            xy=np.rint(np.linspace(a,b,max(2,int(np.ceil(length))+1))).astype(int)
            support=ridge_binary[xy[:,1],xy[:,0]]
            visible=~design['unknown'][xy[:,1],xy[:,0]]
            observed_fraction=float(support[visible].mean()) if visible.any() else 0.
            width=max(1.,float(np.percentile(ridge_width[xy[support,1],xy[support,0]],80))) if support.any() else 100.
            gaps=np.flatnonzero(np.diff(np.r_[False,(~support)&visible,False].astype(np.int8)))
            maxgap=max((v-u for u,v in zip(gaps[::2],gaps[1::2])),default=0)
            item=dict(candidate_id=f'CONTINUITY_HOUGH_{k}',width_px=width,length_analysis_px=length,
                source='interruption_anchors',accepted=False,reasons=[],observed_support=observed_fraction,unknown_samples=int((~visible).sum()))
            if observed_fraction<.60 or int(visible.sum())<c.minimum_visible_proposal_length or maxgap>17 or width>10 or visible.sum()/width<12:
                item['reasons'].append('insufficient_observed_long_thin_ridge_between_anchors')
            else:
                vertices=np.float32([a,b]);item.update(accepted=True,polyline_canonical=vertices.tolist(),
                    polyline_original=cv2.perspectiveTransform(vertices[None],inverse)[0].tolist())
                generated['detections'].append(item)
            generated['candidates'].append(item)
    event_near=cv2.dilate(events['event_mask'].astype(np.uint8),np.ones((2*c.event_tolerance+1,)*2,np.uint8))
    decisions=[];kept=[];accepted=np.zeros(query.shape,np.uint8)
    for item in generated['detections']:
        points=np.float32(item['polyline_canonical']);samples=[];directions=[]
        for a,b in zip(points[:-1],points[1:]):
            length=float(np.linalg.norm(b-a));n=max(2,int(np.ceil(length))+1)
            samples.extend(np.linspace(a,b,n));directions.extend([(b-a)/max(length,1e-6)]*n)
        samples=np.float32(samples);directions=np.float32(directions)
        ix=np.clip(np.rint(samples[:,0]).astype(int),0,c.canvas-1);iy=np.clip(np.rint(samples[:,1]).astype(int),0,c.canvas-1)
        cosine=np.abs(directions[:,0]*design['tx'][iy,ix]+directions[:,1]*design['ty'][iy,ix])
        transverse=cosine<=np.cos(np.deg2rad(c.minimum_crossing_angle_deg))
        visible=~design['unknown'][iy,ix]
        support=(event_near[iy,ix]>0)&transverse&visible
        event_fraction=float(support.sum()/max(1,visible.sum()))
        reasons=[]
        if int(visible.sum())<c.minimum_visible_proposal_length:reasons.append('insufficient_visible_extent')
        if np.any(design['via'][iy,ix]):reasons.append('normal_reference_via_pad_or_hole')
        if int(support.sum())<c.minimum_event_samples or event_fraction<c.minimum_event_fraction:
            reasons.append('no_supported_transverse_track_interruption')
        if not reasons and visible.any() and np.mean(accepted[iy[visible],ix[visible]]>0)>.65:reasons.append('duplicate_interruption_line')
        record=dict(candidate_id=item['candidate_id'],reasons=reasons,removed=bool(reasons),
            event_samples=int(support.sum()),event_fraction=event_fraction,unknown_fraction=float((~visible).mean()),
            width_px=item['width_px'],polyline_original=item['polyline_original'])
        decisions.append(record)
        if not reasons:
            parts=visible_fragments(points,design['unknown'],c.minimum_visible_fragment_length)
            record['visible_fragments']=len(parts)
            if not parts:
                record.update(removed=True,reasons=['no_sufficient_visible_fragment'])
            for part_index,part in enumerate(parts,1):
                part=cv2.approxPolyDP(part,.5,False).reshape(-1,2)
                fragment=dict(item,candidate_id=f'{item["candidate_id"]}_VISIBLE_{part_index}',
                    parent_candidate_id=item['candidate_id'],polyline_canonical=part.tolist(),
                    polyline_original=cv2.perspectiveTransform(part[None],inverse)[0].tolist(),
                    unknown_fraction_of_parent=record['unknown_fraction'],status='VISIBLE_SCRATCH_CANDIDATE')
                kept.append(fragment)
                cv2.polylines(accepted,[np.rint(part).astype(np.int32)],False,1,max(1,min(10,round(item['width_px']))))
    accepted[design['unknown']]=0
    accepted[design['via']>0]=0
    return dict(homography=H,accepted_mask=accepted,detections=kept,decisions=decisions,
        generator_candidates=generated['candidates'],events=events,
        candidate_verdict='UNCONFIRMED_VISIBLE_ONLY',no_clean_board_verdict=True,unknown_mask=design['unknown'])


def confirm_transverse_ridge(normalized,design,item,noise,config):
    """Two-sided image evidence rejects ordinary step edges without dust rules."""
    vertices=np.float32(item['polyline_canonical']);samples=[]
    for a,b in zip(vertices[:-1],vertices[1:]):
        samples.extend(np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/2))+1)))
    points=np.float32(samples);index=np.arange(len(points))
    tangent=points[np.minimum(index+4,len(points)-1)]-points[np.maximum(index-4,0)]
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-6)
    normal=np.column_stack((-tangent[:,1],tangent[:,0]))
    offset=max(4.,1.5*float(item['width_px'])+2.)
    values=[];known=np.ones(len(points),bool)
    for distance in [-offset-2,-offset,-1,0,1,offset,offset+2]:
        xy=points+normal*distance
        values.append(cv2.remap(normalized,xy[:,0:1],xy[:,1:2],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel())
        unknown=cv2.remap(design['unknown'].astype(np.uint8),xy[:,0:1],xy[:,1:2],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel()
        known&=unknown==0
    values=np.asarray(values).T;left=values[:,:2].mean(axis=1);right=values[:,-2:].mean(axis=1)
    contrast=np.maximum(values[:,2:5].max(axis=1)-np.maximum(left,right),np.minimum(left,right)-values[:,2:5].min(axis=1))
    threshold=max(config.minimum_anomaly,config.noise_multiplier*noise)
    fraction=float(np.mean(contrast[known]>=threshold)) if known.any() else 0.
    xy=np.clip(np.rint(points).astype(int),0,1535)
    on_track=known&design['valid'][xy[:,1],xy[:,0]]
    cosine=np.clip(np.abs(tangent[:,0]*design['tx'][xy[:,1],xy[:,0]]+tangent[:,1]*design['ty'][xy[:,1],xy[:,0]]),0,1)
    angle=float(np.median(np.degrees(np.arccos(cosine[on_track])))) if on_track.any() else None
    reasons=[]
    if known.sum()<config.minimum_event_samples:reasons.append('insufficient_visible_cross_section_samples')
    if fraction<ScratchConfig().min_two_sided_fraction:reasons.append('ordinary_edge_or_insufficient_two_sided_ridge')
    if angle is None or angle<config.minimum_crossing_angle_deg:reasons.append('mostly_parallel_to_normal_track_structure')
    return dict(candidate_id=item['candidate_id'],stage='two_sided_transverse_confirmation',removed=bool(reasons),
        reasons=reasons,known_profile_samples=int(known.sum()),two_sided_ridge_fraction=fraction,
        median_two_sided_contrast=float(np.median(contrast[known])) if known.any() else None,
        profile_threshold=threshold,median_crossing_angle_deg=angle)


def detect_trace_interruptions(query,H,design,config=None):
    c=config or ContinuityConfig();result=_propose_deformations(query,H,design,c)
    accepted=np.zeros(query.shape,np.uint8);kept=[]
    for item in result['detections']:
        confirmation=confirm_transverse_ridge(result['events']['normalized'],design,item,result['events']['noise'],c)
        result['decisions'].append(confirmation)
        if confirmation['removed']:continue
        kept.append(dict(item,profile_confirmation=confirmation))
        cv2.polylines(accepted,[np.rint(item['polyline_canonical']).astype(np.int32)],False,1,max(1,min(10,round(item['width_px']))))
    accepted[design['unknown']]=0;accepted[design['via']>0]=0
    result.update(detections=kept,accepted_mask=accepted)
    return result
