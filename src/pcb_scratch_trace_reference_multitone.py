"""Single-image multitone trace reference. No clean-photo subtraction.

The structural regions are hypotheses, not verified semantic copper labels.
Every pixel on a trace stays eligible; references are statistical profiles.
"""
from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np

from pcb_scratch_opencv import ScratchConfig, directional_support, longest_skeleton_path


@dataclass(frozen=True)
class TraceReferenceConfig:
    analysis_scale: float = 1.5
    illumination_sigma_canonical: float = 90.
    coarse_factor: int = 6
    structure_sigma_canonical: float = 2.
    close_kernel_canonical: int = 5
    open_kernel_canonical: int = 13
    minimum_reference_area_canonical: float = 256.
    minimum_reference_span_canonical: float = 60.
    context_margin_canonical: float = 32.
    distance_limit_canonical: float = 24.
    distance_bin_canonical: float = 2.
    orientation_bins: int = 8
    minimum_profile_samples: int = 128
    profile_mad_multiplier: float = 3.
    minimum_material_contrast: float = 8.
    anomaly_floor: float = 3.
    anomaly_noise_multiplier: float = 4.
    lsd_support_fraction: float = .60


class TraceReferenceError(ValueError):
    pass


def odd(value):
    result=max(1,round(value))
    return result if result%2 else result+1


def profile_statistics(histogram,minimum_samples):
    grid=np.arange(histogram.shape[1])
    count=histogram.sum(axis=1)
    medians=np.zeros(len(count),float);mad=np.zeros(len(count),float)
    for index,hist in enumerate(histogram):
        if not count[index]:continue
        medians[index]=np.searchsorted(np.cumsum(hist),count[index]*.5)
        order=np.argsort(np.abs(grid-medians[index]))
        j=np.searchsorted(np.cumsum(hist[order]),count[index]*.5)
        mad[index]=abs(grid[order[min(j,len(order)-1)]]-medians[index])
    return medians,1.4826*mad,count>=minimum_samples,count


def analyze_trace_reference(image,config=None):
    config=config or TraceReferenceConfig();s=config.analysis_scale
    roi=np.zeros(image.shape,bool);border=round(60*s);roi[border:-border,border:-border]=True
    small=cv2.resize(image,(round(image.shape[1]/config.coarse_factor),round(image.shape[0]/config.coarse_factor)),interpolation=cv2.INTER_AREA).astype(np.float32)
    roi_small=cv2.resize(roi.astype(np.uint8), (small.shape[1],small.shape[0]), interpolation=cv2.INTER_NEAREST)>0
    fit_limit=float(np.percentile(small[roi_small],95))
    weights=(roi_small&(small<=fit_limit)).astype(np.float32)
    sigma=config.illumination_sigma_canonical*s/config.coarse_factor
    field=cv2.GaussianBlur(small*weights,(0,0),sigma)/np.maximum(cv2.GaussianBlur(weights,(0,0),sigma),1e-5)
    field=cv2.resize(field,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)
    normalized=np.clip(128*(image.astype(np.float32)+1)/np.maximum(field+1,21),0,255)
    smooth=cv2.GaussianBlur(normalized,(0,0),config.structure_sigma_canonical*s)
    low,high=np.percentile(smooth[roi],[5,90])
    if high-low<3:raise TraceReferenceError('Insufficient tonal structure to build a trace reference')
    tone=np.clip((smooth-low)*255/(high-low),0,255).astype(np.uint8)
    otsu,_=cv2.threshold(tone[roi].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    material=((tone>otsu)&roi).astype(np.uint8)
    material=cv2.morphologyEx(material,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(config.close_kernel_canonical*s),)*2))
    material=cv2.morphologyEx(material,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(config.open_kernel_canonical*s),)*2))
    count,labels,stats,_=cv2.connectedComponentsWithStats(material,8)
    trusted=np.zeros(image.shape,np.uint8)
    for index in range(1,count):
        x,y,w,h,area=stats[index]
        if area>=config.minimum_reference_area_canonical*s*s and max(w,h)>=config.minimum_reference_span_canonical*s:
            trusted[labels==index]=1
    # A broad white marking/solder surface can touch a copper region yet have
    # a different normal gray level. Keep it as its own reference material.
    high_units=np.zeros_like(trusted,dtype=np.int32)
    upper_values=np.clip(smooth[(material>0)&roi],0,255).astype(np.uint8)
    upper_threshold,_=cv2.threshold(upper_values.reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # The upper material must be brighter than the ordinary trace material;
    # Otsu alone can split the ordinary trace into two illumination bands.
    upper_threshold=max(float(upper_threshold),float(np.median(smooth[trusted>0]))+2*config.minimum_material_contrast)
    upper=(smooth>upper_threshold).astype(np.uint8)*roi.astype(np.uint8)
    upper=cv2.morphologyEx(upper,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(config.open_kernel_canonical*s),)*2))
    hc,hl,hs,_=cv2.connectedComponentsWithStats(upper,8)
    accepted_high=0
    for k in range(1,hc):
        x,y,w,h,area=map(int,hs[k])
        if area<config.minimum_reference_area_canonical*s*s or max(w,h)<config.minimum_reference_span_canonical*s:continue
        margin=round(config.context_margin_canonical*s)
        x0,y0=max(0,x-margin),max(0,y-margin);x1,y1=min(image.shape[1],x+w+margin),min(image.shape[0],y+h+margin)
        own=(hl[y0:y1,x0:x1]==k).astype(np.uint8)
        distance=cv2.distanceTransform(1-own,cv2.DIST_L2,3)
        around=normalized[y0:y1,x0:x1][(own==0)&(distance>3*s)&(distance<=margin)&roi[y0:y1,x0:x1]]
        if around.size<64:continue
        contrast=float(np.median(normalized[hl==k])-np.median(around))
        if contrast<2*config.minimum_material_contrast:continue
        accepted_high+=1;high_units[hl==k]=accepted_high
    # Separate labels even where the two materials touch. These are normal
    # reference regions, not excluded detection pixels.
    low_material=trusted.copy();low_material[high_units>0]=0
    count,labels,stats,_=cv2.connectedComponentsWithStats(low_material,8)
    if count<2 and not accepted_high:raise TraceReferenceError('No sufficiently broad structural references')
    unit_seed=labels.copy();unit_seed[high_units>0]=high_units[high_units>0]+count-1
    trusted=(unit_seed>0).astype(np.uint8)
    edge_counts=np.zeros(count,int)
    segments,_,_,_=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(np.clip(smooth,0,255).astype(np.uint8))
    if segments is not None:
        for segment in segments[:,0]:
            a,b=segment[:2],segment[2:]
            length=float(np.linalg.norm(b-a))
            if length<config.minimum_reference_span_canonical*s:continue
            normal=np.array([-(b-a)[1],(b-a)[0]])/length
            touched=set()
            for t in [.25,.5,.75]:
                for shift in [-4*s,0,4*s]:
                    point=a+(b-a)*t+normal*shift
                    x=int(np.clip(round(float(point[0])),0,image.shape[1]-1));y=int(np.clip(round(float(point[1])),0,image.shape[0]-1))
                    if labels[y,x]:touched.add(int(labels[y,x]))
            for index in touched:edge_counts[index]+=1
    traces=np.zeros_like(trusted);components=[]
    for index in range(1,count):
        x,y,w,h,area=map(int,stats[index]);aspect=max(w,h)/max(1,min(w,h))
        is_trace=bool(edge_counts[index]>=2 or (aspect>=2 and area>=500*s*s))
        if is_trace:traces[labels==index]=1
        components.append(dict(component_id=index,bbox=[x,y,w,h],area=area,long_edge_count=int(edge_counts[index]),
            trace_like_hypothesis=is_trace,semantic_identity_verified=False))
    if not traces.any():raise TraceReferenceError('No trace-like region confirmed by long edges/elongated geometry')
    distance_to_trace=cv2.distanceTransform(1-traces,cv2.DIST_L2,3)
    context=(distance_to_trace<=config.context_margin_canonical*s)&roi
    if np.any((traces>0)&roi&~context):raise RuntimeError('Trace surface incorrectly excluded from its own context')
    inside_low=cv2.distanceTransform(low_material,cv2.DIST_L2,3)
    inside_high=cv2.distanceTransform((high_units>0).astype(np.uint8),cv2.DIST_L2,3)
    inside=np.where(high_units>0,inside_high,inside_low)
    outside,pixel_labels=cv2.distanceTransformWithLabels(1-trusted,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(int(pixel_labels.max())+1,np.int32)
    lookup[pixel_labels[trusted>0]]=unit_seed[trusted>0]
    unit_map=lookup[pixel_labels]
    signed=(inside-outside)/s
    unit_count=int(unit_map.max())
    gain=np.zeros(unit_count+1,np.float32);offset=np.zeros_like(gain)
    units=[]
    # Material levels are estimated from the same image, independently of GT.
    for unit in range(1,unit_count+1):
        own_full=(unit_seed==unit)
        yy,xx=np.nonzero(own_full)
        if not len(xx):units.append(dict(unit_id=unit,reliable=False));continue
        margin=round(config.context_margin_canonical*s)
        x0,y0=max(0,int(xx.min())-margin),max(0,int(yy.min())-margin)
        x1,y1=min(image.shape[1],int(xx.max())+margin+1),min(image.shape[0],int(yy.max())+margin+1)
        own=own_full[y0:y1,x0:x1].astype(np.uint8)
        distance=cv2.distanceTransform(1-own,cv2.DIST_L2,3)
        interior=normalized[own_full&roi]
        surroundings=normalized[y0:y1,x0:x1][(own==0)&(distance>3*s)&(distance<=margin)&roi[y0:y1,x0:x1]]
        if interior.size<64 or surroundings.size<64:
            units.append(dict(unit_id=unit,reliable=False));continue
        a=float(np.median(interior));b=float(np.median(surroundings));contrast=a-b
        reliable=contrast>=config.minimum_material_contrast
        if reliable:gain[unit]=128/contrast;offset[unit]=64-gain[unit]*b
        units.append(dict(unit_id=unit,reliable=bool(reliable),surface_level=a,neighbor_level=b,contrast=contrast))
    local_gain=gain[unit_map];local_offset=offset[unit_map]
    valid=context&(local_gain>0)
    if np.count_nonzero(valid)<1024:raise TraceReferenceError('Too few reliable trace/neighbor reference pixels')
    standardized=np.clip(normalized*local_gain+local_offset,0,511)
    limit=config.distance_limit_canonical;step=config.distance_bin_canonical
    distance_bin=np.rint((np.clip(signed,-limit,limit)+limit)/step).astype(np.int32)
    distance_count=round(2*limit/step)+1
    gx=cv2.Sobel(signed,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(signed,cv2.CV_32F,0,1,ksize=3)
    orientation=(np.floor((np.arctan2(gy,gx)+np.pi)/(2*np.pi)*config.orientation_bins).astype(np.int32)%config.orientation_bins)
    orientation[np.abs(signed)>=limit]=config.orientation_bins
    orientation_count=config.orientation_bins+1
    key=distance_bin*orientation_count+orientation
    values=np.rint(standardized[valid]).astype(np.int32)
    histogram=np.bincount(key[valid]*512+values,minlength=distance_count*orientation_count*512).reshape(distance_count*orientation_count,512)
    medians,spread,reliable,samples=profile_statistics(histogram,config.minimum_profile_samples)
    pooled=histogram.reshape(distance_count,orientation_count,512).sum(axis=1)
    pooled_median,pooled_spread,pooled_reliable,_=profile_statistics(pooled,config.minimum_profile_samples)
    for index in range(len(medians)):
        if not reliable[index]:
            group=index//orientation_count
            medians[index]=pooled_median[group];spread[index]=pooled_spread[group];reliable[index]=pooled_reliable[group]
    expected=medians[key];uncertainty=config.profile_mad_multiplier*spread[key]
    excess=np.maximum(0,np.abs(standardized-expected)-uncertainty)
    score=np.zeros(image.shape,np.float32)
    usable=valid&reliable[key]
    score[usable]=(excess[usable]/local_gain[usable]).astype(np.float32)
    normal_model=normalized.copy()
    normal_model[usable]=np.clip((expected[usable]-local_offset[usable])/local_gain[usable],0,255)
    hp=normalized-cv2.GaussianBlur(normalized,(0,0),s)
    noise=1.4826*float(np.median(np.abs(hp[roi]-np.median(hp[roi]))))
    return dict(score=score,noise=noise,context=usable,context_geometry=context,trace_surfaces=traces>0,
        broad_structures=trusted>0,signed_distance_canonical=signed,normalized=normalized,
        normal_model=normal_model,reference_units=units,components=components,
        profile_median=medians.tolist(),profile_sigma=spread.tolist(),profile_sample_counts=samples.tolist(),
        reference_context_fraction=float(usable[roi].mean()),otsu_threshold=float(otsu),
        separated_high_material_regions=accepted_high,upper_material_threshold=float(upper_threshold),
        unmodeled_trace_fraction=float(np.mean(~usable[(traces>0)&roi])),
        no_clean_image_used=True,no_dust_classifier=True,config=asdict(config))


def detect_trace_anomaly_lines(anomaly,noise,H,roi,config):
    base=ScratchConfig();scale=config.analysis_scale
    minimum_length=base.min_length*scale;maximum_width=base.max_width*scale
    threshold=max(config.anomaly_floor,config.anomaly_noise_multiplier*noise)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(base.ridge_kernel*scale),)*2)
    thin=cv2.morphologyEx(anomaly.astype(np.float32),cv2.MORPH_TOPHAT,kernel)
    binary=((anomaly>=threshold)&(thin>=threshold)&roi).astype(np.uint8)
    # Only directional geometry selection; no dust, hole, copper or material labels.
    geom_config=type('DirectionalConfig',(),dict(angle_step=base.angle_step,
        gap_kernel=odd(base.gap_kernel*scale),support_kernel=odd(base.support_kernel*scale)))()
    connected=directional_support(binary,geom_config)
    count,labels,stats,_=cv2.connectedComponentsWithStats(connected,8)
    candidates=[];inverse=np.linalg.inv(H)
    for index in range(1,count):
        x,y,w,h,area=map(int,stats[index]);item=dict(candidate_id=f'CC_{index}',source='anomaly_component',accepted=False,reasons=[])
        if area>base.max_component_area*scale**2 or max(w,h)<minimum_length:
            item['reasons'].append('change_extent_not_a_long_narrow_region');candidates.append(item);continue
        component=(labels[y:y+h,x:x+w]==index).astype(np.uint8)
        _,sides,_=cv2.minAreaRect(np.column_stack(np.nonzero(component)[::-1]).astype(np.float32))
        major,minor=max(sides),max(1.,min(sides))
        distance=cv2.distanceTransform(np.pad(component,1),cv2.DIST_L2,3)[1:-1,1:-1]
        width=max(1.,2*float(np.percentile(distance[component>0],80))-1)
        support=float(np.mean(binary[y:y+h,x:x+w][component>0]>0))
        item.update(width_px=width,observed_support=support,bbox=[x,y,w,h])
        if width>maximum_width or major/minor<base.min_rotated_aspect or support<base.min_observed_support:
            item['reasons'].append('insufficient_line_geometry_or_observed_support');candidates.append(item);continue
        path=longest_skeleton_path(component)
        if len(path)<2:item['reasons'].append('no_connected_line');candidates.append(item);continue
        points=np.float32(path)+[x,y]
        length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
        item['length_analysis_px']=length
        if length<minimum_length or length/width<base.min_length_width_ratio:
            item['reasons'].append('insufficient_line_length_or_elongation')
        else:
            points=cv2.approxPolyDP(points.astype(np.float32),scale,False).reshape(-1,2)
            item.update(accepted=True,polyline_canonical=points.tolist(),polyline_original=cv2.perspectiveTransform(points[None],inverse)[0].tolist())
        candidates.append(item)
    # Extract long line evidence even when changes intersect other components.
    view=np.clip(thin*4,0,255).astype(np.uint8)
    segments,widths,_,_=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(view)
    if segments is not None:
        for index,(segment,measured_width) in enumerate(zip(segments[:,0],widths.ravel())):
            a,b=segment[:2].astype(float),segment[2:].astype(float);length=float(np.linalg.norm(b-a))
            if length<minimum_length:continue
            width=max(1.,float(measured_width));item=dict(candidate_id=f'TRACE_LSD_{index}',source='anomaly_LSD',
                length_analysis_px=length,width_px=width,accepted=False,reasons=[])
            if width>maximum_width or length/width<base.min_length_width_ratio:
                item['reasons'].append('insufficient_line_elongation');candidates.append(item);continue
            normal=np.array([-(b-a)[1],(b-a)[0]])/length
            points=np.linspace(a,b,max(3,math.ceil(length)+1)).astype(np.float32);choices=[]
            for shift in (-2.,-1.,0.,1.,2.):
                moved=points+normal*shift*max(1.,width/4)
                ix=np.clip(np.rint(moved[:,0]).astype(int),0,thin.shape[1]-1);iy=np.clip(np.rint(moved[:,1]).astype(int),0,thin.shape[0]-1)
                observed=binary[iy,ix]>0;valid=roi[iy,ix]
                choices.append((float(np.mean(observed)),float(np.median(thin[iy,ix])),float(valid.mean()),moved,observed))
            support,contrast,valid,moved,observed=max(choices,key=lambda row:(row[0],row[1]))
            item.update(observed_support=support,median_anomaly_response=contrast,valid_roi_fraction=valid)
            missing=np.r_[False,~observed,False]
            endpoints_missing=np.flatnonzero(np.diff(missing.astype(np.int8)))
            largest_gap=max((b-a for a,b in zip(endpoints_missing[::2],endpoints_missing[1::2])),default=0)
            item['largest_unsupported_gap_analysis_px']=int(largest_gap)
            if support<config.lsd_support_fraction or valid<.95 or largest_gap>base.support_kernel*scale:
                item['reasons'].append('insufficient_anomaly_line_support')
            else:
                endpoints=moved[[0,-1]]
                item.update(accepted=True,polyline_canonical=endpoints.tolist(),polyline_original=cv2.perspectiveTransform(endpoints[None],inverse)[0].tolist())
            candidates.append(item)
    accepted=np.zeros(anomaly.shape,np.uint8);occupied=np.zeros_like(accepted)
    for item in sorted([i for i in candidates if i['accepted']],key=lambda i:i['length_analysis_px'],reverse=True):
        vertices=np.float32(item['polyline_canonical']);samples=[]
        for a,b in zip(vertices[:-1],vertices[1:]):samples.extend(np.linspace(a,b,max(2,math.ceil(np.linalg.norm(b-a)/scale))))
        xy=np.rint(samples).astype(int);xy[:,0]=np.clip(xy[:,0],0,accepted.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,accepted.shape[0]-1)
        if np.mean(occupied[xy[:,1],xy[:,0]]>0)>.65:
            item.update(accepted=False,reasons=['duplicate_change_line']);continue
        thickness=max(1,min(round(maximum_width),round(item['width_px'])))
        cv2.polylines(accepted,[np.rint(vertices).astype(np.int32)],False,1,thickness)
        cv2.polylines(occupied,[np.rint(vertices).astype(np.int32)],False,1,thickness+2*round(4*scale))
    return dict(homography=H,accepted_mask=accepted,detections=[c for c in candidates if c['accepted']],
        candidates=candidates,binary=binary,thin_response=thin,threshold=threshold,noise_sigma=noise,
        coordinate_system=f'analysis_plane_{anomaly.shape[1]}px; polyline_original in camera pixels')
