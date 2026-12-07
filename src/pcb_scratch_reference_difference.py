"""Independent clean-reference image differencing, without object/dust classes."""
from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np

from pcb_scratch_opencv import (ScratchConfig, directional_support,
    longest_skeleton_path)


@dataclass(frozen=True)
class DifferenceConfig:
    analysis_scale: float = 1.5
    preblur_sigma_canonical: float = .8
    illumination_sigma_canonical: float = 25.
    illumination_fit_downsample: int = 4
    affine_gain_min: float = .5
    affine_gain_max: float = 2.
    affine_variance_floor: float = 16.
    ecc_width: int = 768
    ecc_min_correlation: float = .80
    ecc_iterations: int = 80
    tolerance_radius_canonical: float = 1.
    comparison_window_canonical: int = 3
    difference_floor: float = 3.
    difference_noise_multiplier: float = 4.
    lsd_support_fraction: float = .60


def odd(value):
    result=max(1,round(value))
    return result if result%2 else result+1


def spatial_roi(shape,scale):
    roi=np.zeros(shape,np.uint8);border=round(60*scale)
    roi[border:-border,border:-border]=1
    return roi>0


def mad_sigma(values):
    return 1.4826*float(np.median(np.abs(values-np.median(values))))


def refine_translation(reference,query,H,config):
    """Bounded global correction, never local deformation of a defect."""
    size=query.shape[1];factor=config.ecc_width/size
    def feature(image):
        small=cv2.resize(image,(config.ecc_width,config.ecc_width),interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(2.,(8,8)).apply(small)
    ref=feature(reference);src=feature(query)
    border=round(60*config.analysis_scale*factor)
    roi=np.zeros(ref.shape,np.uint8);roi[border:-border,border:-border]=255
    before=float(np.mean(np.abs(src.astype(float)-ref)[roi>0]))
    info=dict(accepted=False,method='ECC translation only',source_to_reference_before=H.tolist())
    try:
        score,warp=cv2.findTransformECC(ref,src,np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,config.ecc_iterations,1e-5),roi,5)
        corrected=cv2.warpAffine(src,warp,(config.ecc_width,config.ecc_width),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=255)
        after=float(np.mean(np.abs(corrected.astype(float)-ref)[roi>0]))
        shift=warp[:,2]/factor
        maximum=3./(1000/1536)*config.analysis_scale
        info.update(correlation=float(score),translation_analysis_px=shift.tolist(),
            maximum_shift_analysis_px=maximum,mean_feature_difference_before=before,mean_feature_difference_after=after)
        if score>=config.ecc_min_correlation and np.linalg.norm(shift)<=maximum and after<=before:
            forward=np.eye(3);forward[:2,2]=shift
            correctedH=np.linalg.inv(forward)@H
            info.update(accepted=True,source_to_reference_after=correctedH.tolist())
            return correctedH,info
        info['reason']='bounded correction did not satisfy correlation/shift/improvement conditions'
    except cv2.error as exc:
        info['reason']='ECC unavailable; retain successful SIFT alignment: '+str(exc).splitlines()[0]
    return H,info


def fit_illumination(reference,query,roi,config):
    """Coarse robust local gain/offset; no defect/particle classifier."""
    ratio=config.illumination_fit_downsample
    size=(round(query.shape[1]/ratio),round(query.shape[0]/ratio))
    x=cv2.resize(reference,size,interpolation=cv2.INTER_AREA).astype(np.float32)
    y=cv2.resize(query,size,interpolation=cv2.INTER_AREA).astype(np.float32)
    valid=cv2.resize(roi.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
    valid &= (x<250)&(y<250)
    if np.count_nonzero(valid)<100:raise ValueError('Insufficient pixels for illumination fit')
    weights=valid.astype(np.float32)
    sigma=config.illumination_sigma_canonical*config.analysis_scale/ratio
    def smooth(value):return cv2.GaussianBlur(value,(0,0),sigma)
    for iteration in range(2):
        denominator=np.maximum(smooth(weights),1e-5)
        mx=smooth(weights*x)/denominator;my=smooth(weights*y)/denominator
        variance=np.maximum(smooth(weights*x*x)/denominator-mx*mx,0)
        covariance=smooth(weights*x*y)/denominator-mx*my
        gain=np.clip(covariance/np.maximum(variance,config.affine_variance_floor),config.affine_gain_min,config.affine_gain_max)
        offset=my-gain*mx
        residual=y-(gain*x+offset)
        scale=max(config.difference_floor,3*mad_sigma(residual[valid]))
        weights=valid.astype(np.float32)*np.minimum(1.,scale/np.maximum(np.abs(residual),1e-5))
    gain_full=cv2.resize(gain,(query.shape[1],query.shape[0]),interpolation=cv2.INTER_LINEAR)
    offset_full=cv2.resize(offset,(query.shape[1],query.shape[0]),interpolation=cv2.INTER_LINEAR)
    matched=np.clip(gain_full*reference+offset_full,0,255).astype(np.float32)
    report=dict(gain_median=float(np.median(gain[valid])),offset_median=float(np.median(offset[valid])),
        gain_clipped_fraction=float(np.mean((gain[valid]<=config.affine_gain_min)|(gain[valid]>=config.affine_gain_max))),
        robust_iterations=2,fit_source='all spatial PCB ROI pixels excluding saturation only')
    return matched,report


def tolerant_difference(query,matched,config):
    radius=round(config.tolerance_radius_canonical*config.analysis_scale)
    window=odd(config.comparison_window_canonical*config.analysis_scale)
    best=np.full(query.shape,np.inf,np.float32)
    h,w=query.shape
    pad=cv2.copyMakeBorder(matched,radius,radius,radius,radius,cv2.BORDER_REPLICATE)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            shifted=pad[radius+dy:radius+dy+h,radius+dx:radius+dx+w]
            cost=cv2.boxFilter(np.abs(query-shifted),cv2.CV_32F,(window,window),normalize=True)
            best=np.minimum(best,cost)
    return best


def prepare_differences(reference,query,roi,config):
    sigma=config.preblur_sigma_canonical*config.analysis_scale
    r=cv2.GaussianBlur(reference.astype(np.float32),(0,0),sigma)
    q=cv2.GaussianBlur(query.astype(np.float32),(0,0),sigma)
    matched,photo=fit_illumination(r,q,roi,config)
    raw_signed=q-r;photo_signed=q-matched
    maps=dict(raw=np.abs(raw_signed),photometric=np.abs(photo_signed),robust=tolerant_difference(q,matched,config))
    residual_noise={}
    for name,signed in [('raw',raw_signed),('photometric',photo_signed)]:
        high=signed-cv2.GaussianBlur(signed,(0,0),config.analysis_scale)
        residual_noise[name]=mad_sigma(high[roi])
    residual_noise['robust']=residual_noise['photometric']
    return maps,matched,dict(illumination=photo,noise=residual_noise)


def detect_linear_changes(difference,noise,H,roi,config):
    base=ScratchConfig();scale=config.analysis_scale
    minimum_length=base.min_length*scale;maximum_width=base.max_width*scale
    threshold=max(config.difference_floor,config.difference_noise_multiplier*noise)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(base.ridge_kernel*scale),)*2)
    thin=cv2.morphologyEx(difference.astype(np.float32),cv2.MORPH_TOPHAT,kernel)
    binary=((difference>=threshold)&(thin>=threshold)&roi).astype(np.uint8)
    # Only directional geometry selection; no dust, hole, copper or material labels.
    geom_config=type('DirectionalConfig',(),dict(angle_step=base.angle_step,
        gap_kernel=odd(base.gap_kernel*scale),support_kernel=odd(base.support_kernel*scale)))()
    connected=directional_support(binary,geom_config)
    count,labels,stats,_=cv2.connectedComponentsWithStats(connected,8)
    candidates=[];inverse=np.linalg.inv(H)
    for index in range(1,count):
        x,y,w,h,area=map(int,stats[index]);item=dict(candidate_id=f'CC_{index}',source='difference_component',accepted=False,reasons=[])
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
            width=max(1.,float(measured_width));item=dict(candidate_id=f'DIFF_LSD_{index}',source='difference_LSD',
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
            item.update(observed_support=support,median_difference_response=contrast,valid_roi_fraction=valid)
            if support<config.lsd_support_fraction or valid<.95:
                item['reasons'].append('insufficient_difference_line_support')
            else:
                endpoints=moved[[0,-1]]
                item.update(accepted=True,polyline_canonical=endpoints.tolist(),polyline_original=cv2.perspectiveTransform(endpoints[None],inverse)[0].tolist())
            candidates.append(item)
    accepted=np.zeros(difference.shape,np.uint8);occupied=np.zeros_like(accepted)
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
        coordinate_system=f'analysis_plane_{difference.shape[1]}px; polyline_original in camera pixels')
