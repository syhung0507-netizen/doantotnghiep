"""Continuity experiment with explicit UNKNOWN artwork and visible flank checks.

Direction/width/design geometry and legacy thresholds remain unchanged.
Compatible visible ends never prove continuity or defects behind printing.
"""
from dataclasses import dataclass,asdict
import cv2
import numpy as np
from pcb_scratch_trace_continuity import (
    ContinuityConfig as LegacyConfig,build_design_reference as legacy_design,remap)
from pcb_scratch_opencv import normalize,ScratchConfig
from pcb_scratch_trace_reference_multitone import TraceReferenceConfig,detect_trace_anomaly_lines


@dataclass(frozen=True)
class ContinuityConfig(LegacyConfig):
    unknown_search_limit: int = 320
    unknown_search_step: int = 8
    exit_geometry_guard: int = 60
    visible_orientation_tolerance_deg: float = 20.
    minimum_visible_proposal_length: int = 60
    minimum_visible_fragment_length: int = 17


def build_design_reference(clean,config=None):
    config=config or ContinuityConfig();design=legacy_design(clean,config)
    design['unknown']=design['artwork'].astype(bool)
    state=np.zeros(clean.shape,np.uint8)
    state[design['valid']]=1;state[design['via']>0]=3
    state[design['unknown']]=2
    design['observation_state']=state
    design['metadata'].update(unknown_policy='2=UNKNOWN; no hidden-track verdict',
        observation_states={'0':'OTHER_OR_UNMODELED','1':'VISIBLE_MODELED_TRACK','2':'UNKNOWN_ARTWORK','3':'NORMAL_VIA_PAD_HOLE'},
        config=asdict(config),geometry_unchanged_from_legacy=True)
    return design


def sample_points(image,x,y):
    # remap dimensions must fit OpenCV's short-coordinate implementation.
    n=len(x)
    if not n:return np.empty(0,np.float32)
    size=((n+1023)//1024)*1024
    mx=np.pad(np.float32(x),(0,size-n),mode='edge').reshape(-1,1024)
    my=np.pad(np.float32(y),(0,size-n),mode='edge').reshape(-1,1024)
    return cv2.remap(image.astype(np.float32),mx,my,cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE).ravel()[:n]


def visible_flank(query,design,x,y,tx,ty,width,delta,config,cache_key=None):
    """Skip UNKNOWN only; do not search across ordinary design gaps."""
    c=config
    cache=design.setdefault('_visible_flank_geometry_cache',{})
    key=(cache_key,c)
    if cache_key is not None and key in cache:
        sx,sy,geometry,moved=cache[key];nx,ny=-ty,tx
        center=remap(query,sx,sy)
        left=remap(query,sx+nx*.8*width,sy+ny*.8*width)
        right=remap(query,sx-nx*.8*width,sy-ny*.8*width)
        return center,center-(left+right)/2,geometry,moved
    sx=x+tx*delta;sy=y+ty*delta
    unknown=remap(design['unknown'].astype(np.uint8),sx,sy)>.01
    moved=np.zeros(query.shape,bool)
    source=(design['valid']|design['unknown'])&(design['roi']>0)
    iy,ix=np.nonzero(unknown&source)
    if len(ix):
        startx=sx[iy,ix].copy();starty=sy[iy,ix].copy()
        ux=tx[iy,ix]*np.sign(delta[iy,ix]);uy=ty[iy,ix]*np.sign(delta[iy,ix])
        target_width=width[iy,ix]
        active=np.ones(len(ix),bool);exit_distance=np.full(len(ix),-1,np.int32)
        for step in range(c.unknown_search_step,c.unknown_search_limit+1,c.unknown_search_step):
            index=np.flatnonzero(active)
            if not len(index):break
            px=startx[index]+ux[index]*step;py=starty[index]+uy[index]*step
            in_unknown=sample_points(design['unknown'],px,py)>.01
            exited=(~in_unknown)&(exit_distance[index]<0);exit_distance[index[exited]]=step
            inside_roi=sample_points(design['roi'],px,py)>.95
            geometry=(sample_points(design['material'],px,py)>.95)
            dist=sample_points(design['distance'],px,py)*2
            geometry&=np.abs(dist-target_width[index])<=c.maximum_reference_width_change*np.maximum(target_width[index],1)
            cosine=np.abs(sample_points(design['tx'],px,py)*tx[iy[index],ix[index]]+
                          sample_points(design['ty'],px,py)*ty[iy[index],ix[index]])
            geometry&=cosine>=np.cos(np.deg2rad(c.visible_orientation_tolerance_deg))
            found=(~in_unknown)&inside_roi&geometry
            hit=index[found]
            sx[iy[hit],ix[hit]]=px[found];sy[iy[hit],ix[hit]]=py[found];moved[iy[hit],ix[hit]]=True
            active[hit]=False
            expired=(exit_distance[index]>=0)&((step-exit_distance[index])>c.exit_geometry_guard)
            active[index[expired|(~inside_roi)]]=False
    nx,ny=-ty,tx
    center=remap(query,sx,sy)
    left=remap(query,sx+nx*.8*width,sy+ny*.8*width)
    right=remap(query,sx-nx*.8*width,sy-ny*.8*width)
    dist=remap(design['distance'],sx,sy)*2
    geometry=(remap(design['material'],sx,sy)>.95)&(remap(design['unknown'].astype(np.uint8),sx,sy)<.01)
    geometry&=np.abs(dist-width)<=c.maximum_reference_width_change*np.maximum(width,1)
    # Samples crossing an UNKNOWN boundary laterally are not known shoulders.
    geometry&=(remap(design['unknown'].astype(np.uint8),sx+nx*.8*width,sy+ny*.8*width)<.01)
    geometry&=(remap(design['unknown'].astype(np.uint8),sx-nx*.8*width,sy-ny*.8*width)<.01)
    if cache_key is not None:cache[key]=(sx,sy,geometry,moved)
    return center,center-(left+right)/2,geometry,moved


def continuity_events(query,design,config=None):
    c=config or ContinuityConfig();q=normalize(query,ScratchConfig()).astype(np.float32)
    y,x=np.indices(q.shape,dtype=np.float32);tx,ty=design['tx'],design['ty'];width=design['width']
    d1=np.maximum(12.,.75*width);d2=np.maximum(24.,1.5*width)
    hp=q-cv2.GaussianBlur(q,(0,0),1.);v=hp[design['roi']>0]
    noise=1.4826*float(np.median(np.abs(v-np.median(v))))
    threshold=max(c.minimum_anomaly,c.noise_multiplier*noise)
    flanks=[];contrasts=[];geometries=[];moved=[]
    for index,delta in enumerate([-d2,-d1,d1,d2]):
        a,b,g,m=visible_flank(q,design,x,y,tx,ty,width,delta,c,cache_key=index)
        flanks.append(a);contrasts.append(b);geometries.append(g);moved.append(m)
    before=(flanks[0]+flanks[1])/2;after=(flanks[2]+flanks[3])/2
    contrast=np.minimum(np.mean(contrasts[:2],axis=0),np.mean(contrasts[2:],axis=0))
    consistent=np.abs(before-after)<=np.maximum(2*threshold,.35*np.maximum(contrast,0))
    paired=np.logical_and.reduce(geometries)&consistent&(contrast>=max(c.minimum_track_contrast,threshold))
    delta_before=q-before;delta_after=q-after
    response=np.minimum(np.abs(delta_before),np.abs(delta_after))
    good=design['valid']&(~design['unknown'])&paired&(delta_before*delta_after>0)
    events=good&(response>=threshold)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    ridge=np.maximum(cv2.morphologyEx(q,cv2.MORPH_TOPHAT,kernel),cv2.morphologyEx(q,cv2.MORPH_BLACKHAT,kernel))
    ridge[design['unknown']]=0
    # Explicit observations under print are UNKNOWN in both cases. A paired
    # context is a visible-end hypothesis, never a hidden conductor verdict.
    unknown_context=np.zeros(query.shape,np.uint8)
    unknown_context[design['unknown']]=2
    unknown_context[design['unknown']&paired]=1
    return dict(normalized=q,event_mask=events,event_response=np.where(good,response,0),ridge=ridge,
        noise=noise,threshold=threshold,unknown_mask=design['unknown'],
        visible_flank_search=np.logical_or.reduce(moved),unknown_context=unknown_context,
        context_codes={'0':'NOT_UNKNOWN','1':'UNKNOWN_WITH_COMPATIBLE_VISIBLE_ENDS','2':'UNKNOWN_WITHOUT_CONFIRMED_VISIBLE_PAIR'})


def visible_fragments(points,unknown,minimum_length):
    samples=[]
    for a,b in zip(points[:-1],points[1:]):samples.extend(np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)))+1)))
    samples=np.float32(samples);xy=np.clip(np.rint(samples).astype(int),0,unknown.shape[0]-1)
    visible=~unknown[xy[:,1],xy[:,0]]
    edges=np.flatnonzero(np.diff(np.r_[False,visible,False].astype(np.int8)))
    return [samples[a:b] for a,b in zip(edges[::2],edges[1::2])
            if b-a>=2 and float(np.linalg.norm(np.diff(samples[a:b],axis=0),axis=1).sum())>=minimum_length]


def detect_trace_interruptions(query,H,design,config=None):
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
