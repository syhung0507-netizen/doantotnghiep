"""Experimental trace-interruption evidence. No changes to previous detectors.

Clean templates provide design geometry, not a query-minus-clean difference.
Candidates remain hypotheses, never automatic defect/clean-board verdicts.
"""
from dataclasses import dataclass, asdict
import cv2
import numpy as np

from pcb_scratch_opencv import thin, normalize, ScratchConfig
from pcb_scratch_trace_reference_multitone import TraceReferenceConfig, detect_trace_anomaly_lines


@dataclass(frozen=True)
class ContinuityConfig:
    canvas: int = 1536
    board_border: int = 60
    minimum_track_width: float = 6.
    maximum_track_width: float = 120.
    minimum_orientation_coherence: float = .40
    maximum_reference_width_change: float = .35
    minimum_track_contrast: float = 8.
    minimum_crossing_angle_deg: float = 30.
    minimum_event_fraction: float = .12
    minimum_event_samples: int = 12
    event_tolerance: int = 4
    print_margin: int = 8
    minimum_anomaly: float = 3.
    noise_multiplier: float = 4.


def remap(image,x,y):
    return cv2.remap(image.astype(np.float32),x.astype(np.float32),y.astype(np.float32),
        cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def build_design_reference(clean,config=None):
    c=config or ContinuityConfig()
    if clean.shape!=(c.canvas,c.canvas):raise ValueError('Design template must be 1536x1536')
    roi=np.zeros(clean.shape,np.uint8);b=c.board_border;roi[b:-b,b:-b]=1
    # Fixed board-artwork regions identified on the clean design, before any
    # scratch GT is accessed. Whole bounding boxes cover print occlusion too.
    artwork=np.zeros_like(roi)
    boxes=[('L298N',(460,685,1120,900)),('OUT_left',(0,815,105,1235)),
           ('OUT_right',(1430,805,1536,1235)),('supply_symbols',(775,1450,1330,1536))]
    for _,(x0,y0,x1,y1) in boxes:artwork[y0:y1,x0:x1]=1
    # Bright compact strokes on the template are conservatively treated as
    # possible additional printing/logo/symbols, not claimed as OCR identity.
    bright=(clean>=max(180.,float(np.percentile(clean[roi>0],97)))).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(bright,8)
    auto_print=[]
    for k in range(1,count):
        x,y,w,h,area=map(int,stats[k])
        if area>=20 and max(w,h)>=10 and max(w,h)<=260 and area/max(w*h,1)<.85:
            artwork[max(0,y-c.print_margin):min(c.canvas,y+h+c.print_margin),
                    max(0,x-c.print_margin):min(c.canvas,x+w+c.print_margin)]=1
            auto_print.append([x,y,w,h])
    artwork=cv2.dilate(artwork,np.ones((2*c.print_margin+1,)*2,np.uint8))
    # Stable round cavities in the clean design represent via/pad/hole zones.
    # This never classifies dark specks in a query as dust or modifies a query.
    blackhat=cv2.morphologyEx(clean,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    cavities=((blackhat>=20)&(roi>0)).astype(np.uint8)
    contours,_=cv2.findContours(cavities,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    via=np.zeros_like(roi);via_regions=[]
    for contour in contours:
        area=cv2.contourArea(contour);perimeter=cv2.arcLength(contour,True)
        x,y,w,h=cv2.boundingRect(contour)
        circularity=4*np.pi*area/max(perimeter**2,1)
        if 8<=area<=3000 and circularity>=.55 and max(w,h)/max(1,min(w,h))<=1.6:
            (cx,cy),radius=cv2.minEnclosingCircle(contour)
            cv2.circle(via,(round(cx),round(cy)),round(radius)+8,1,-1)
            via_regions.append(dict(center=[cx,cy],radius=radius,circularity=circularity))
    smooth=cv2.GaussianBlur(clean,(0,0),2.)
    threshold,_=cv2.threshold(smooth[roi>0].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    material=((smooth>threshold)&(roi>0)&(artwork==0)&(via==0)).astype(np.uint8)
    material=cv2.morphologyEx(material,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    skeleton=thin(material)
    distance=cv2.distanceTransform(material,cv2.DIST_L2,3)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
    xx=cv2.GaussianBlur(gx*gx,(0,0),5.);yy=cv2.GaussianBlur(gy*gy,(0,0),5.)
    xy=cv2.GaussianBlur(gx*gy,(0,0),5.)
    coherence=np.sqrt((xx-yy)**2+4*xy**2)/np.maximum(xx+yy,1e-5)
    angle=.5*np.arctan2(2*xy,xx-yy)+np.pi/2
    good=(skeleton>0)&(distance*2>=c.minimum_track_width)&(distance*2<=c.maximum_track_width)&(coherence>=c.minimum_orientation_coherence)
    if np.count_nonzero(good)<100:raise ValueError('No reliable track centerlines; no scratch verdict')
    _,nearest=cv2.distanceTransformWithLabels((~good).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    def nearest_value(values):
        lookup=np.zeros(int(nearest.max())+1,np.float32);lookup[nearest[good]]=values[good]
        return lookup[nearest]
    tx=nearest_value(np.cos(angle));ty=nearest_value(np.sin(angle));width=nearest_value(2*distance)
    # Avoid uncertain boundary halos; retain the center 80% of trace width.
    valid=(material>0)&(distance>=2)&(distance*2>=.20*width)&(artwork==0)&(via==0)
    return dict(material=material,skeleton=skeleton,valid=valid,tx=tx,ty=ty,width=width,
        distance=distance,artwork=artwork,via=via,roi=roi,
        metadata=dict(config=asdict(c),explicit_artwork_boxes=boxes,additional_possible_print_boxes=auto_print,
            via_regions=via_regions,reliable_skeleton_pixels=int(good.sum()),
            printing_semantics='board-specific boxes plus conservative bright-region hypotheses; not OCR',
            geometry_from_clean_template=True,no_image_subtraction=True,no_dust_classifier=True))


def continuity_events(query,design,config=None):
    c=config or ContinuityConfig();q=normalize(query,ScratchConfig()).astype(np.float32)
    y,x=np.indices(q.shape,dtype=np.float32);tx,ty=design['tx'],design['ty'];nx,ny=-ty,tx
    width=design['width'];d1=np.maximum(12.,.75*width);d2=np.maximum(24.,1.5*width)
    highpass=q-cv2.GaussianBlur(q,(0,0),1.)
    v=highpass[design['roi']>0];noise=1.4826*float(np.median(np.abs(v-np.median(v))))
    threshold=max(c.minimum_anomaly,c.noise_multiplier*noise)
    flanks=[];contrasts=[];geometries=[]
    for delta in [-d2,-d1,d1,d2]:
        sx=x+tx*delta;sy=y+ty*delta
        center=remap(q,sx,sy)
        left=remap(q,sx+nx*.8*width,sy+ny*.8*width)
        right=remap(q,sx-nx*.8*width,sy-ny*.8*width)
        flanks.append(center);contrasts.append(center-(left+right)/2)
        dist=remap(design['distance'],sx,sy)*2
        geometry=(remap(design['material'],sx,sy)>.95)&(np.abs(dist-width)<=c.maximum_reference_width_change*np.maximum(width,1))
        geometries.append(geometry)
    before=(flanks[0]+flanks[1])/2;after=(flanks[2]+flanks[3])/2
    delta_before=q-before;delta_after=q-after
    response=np.minimum(np.abs(delta_before),np.abs(delta_after))
    contrast=np.minimum(np.mean(contrasts[:2],axis=0),np.mean(contrasts[2:],axis=0))
    consistent=np.abs(before-after)<=np.maximum(2*threshold,.35*np.maximum(contrast,0))
    good=design['valid']&np.logical_and.reduce(geometries)&consistent
    good&=(contrast>=max(c.minimum_track_contrast,threshold))&(delta_before*delta_after>0)
    events=good&(response>=threshold)
    # Ridge field is from the query alone; design only provides evidence gates.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    ridge=np.maximum(cv2.morphologyEx(q,cv2.MORPH_TOPHAT,kernel),cv2.morphologyEx(q,cv2.MORPH_BLACKHAT,kernel))
    return dict(normalized=q,event_mask=events,event_response=np.where(good,response,0),ridge=ridge,noise=noise,threshold=threshold)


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
    lines=cv2.HoughLinesP(anchors,1,np.pi/180,threshold=20,minLineLength=60,maxLineGap=round(c.maximum_track_width))
    ridge_width=cv2.distanceTransform(ridge_binary.astype(np.uint8),cv2.DIST_L2,3)*2
    inverse=np.linalg.inv(H)
    if lines is not None:
        for k,line in enumerate(lines[:,0]):
            a,b=line[:2].astype(float),line[2:].astype(float);length=float(np.linalg.norm(b-a))
            xy=np.rint(np.linspace(a,b,max(2,int(np.ceil(length))+1))).astype(int)
            support=ridge_binary[xy[:,1],xy[:,0]]
            width=max(1.,float(np.percentile(ridge_width[xy[support,1],xy[support,0]],80))) if support.any() else 100.
            gaps=np.flatnonzero(np.diff(np.r_[False,~support,False].astype(np.int8)))
            maxgap=max((v-u for u,v in zip(gaps[::2],gaps[1::2])),default=0)
            item=dict(candidate_id=f'CONTINUITY_HOUGH_{k}',width_px=width,length_analysis_px=length,
                source='interruption_anchors',accepted=False,reasons=[],observed_support=float(support.mean()))
            if support.mean()<.60 or maxgap>17 or width>10 or length/width<12:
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
        support=(event_near[iy,ix]>0)&transverse
        reasons=[]
        if np.any(design['artwork'][iy,ix]):reasons.append('printing_or_print_occlusion')
        if np.any(design['via'][iy,ix]):reasons.append('normal_reference_via_pad_or_hole')
        if int(support.sum())<c.minimum_event_samples or float(support.mean())<c.minimum_event_fraction:
            reasons.append('no_supported_transverse_track_interruption')
        if not reasons and np.mean(accepted[iy,ix]>0)>.65:reasons.append('duplicate_interruption_line')
        record=dict(candidate_id=item['candidate_id'],reasons=reasons,removed=bool(reasons),
            event_samples=int(support.sum()),event_fraction=float(support.mean()),
            width_px=item['width_px'],polyline_original=item['polyline_original'])
        decisions.append(record)
        if not reasons:
            kept.append(item)
            cv2.polylines(accepted,[np.rint(points).astype(np.int32)],False,1,max(1,min(10,round(item['width_px']))))
    return dict(homography=H,accepted_mask=accepted,detections=kept,decisions=decisions,
        generator_candidates=generated['candidates'],events=events,
        candidate_verdict='UNCONFIRMED_ONLY',no_clean_board_verdict=True)
