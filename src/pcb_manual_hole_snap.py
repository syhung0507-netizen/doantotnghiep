"""Local, click-guided mounting-ring fit for the OFFLINE manual editor only.

Never returns an unverified Hough center. Multiple isophote ellipse fits,
edge contrast and angular support are required; ambiguous centers are rejected.
"""
import cv2
import numpy as np

CONFIG=dict(window_half_size_px=290,max_click_distance_px=115.,min_radius_px=45.,max_radius_px=170.,
    min_axis_ratio=.75,min_angular_coverage=.90,max_radial_error_fraction=.03,
    min_threshold_count=3,min_threshold_span_dn=16,max_radius_variation=1.15,
    min_edge_contrast_dn=10.,min_contrast_angle_fraction=.60,
    max_center_spread_fraction=.03,threshold_levels=list(range(8,249,8)))


class HoleSnapError(ValueError):
    def __init__(self,message,diagnostics):super().__init__(message);self.diagnostics=diagnostics


def snap_hole(gray,click):
    if gray is None or gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('Expected original uint8 grayscale image')
    click=np.asarray(click,float);h,w=gray.shape
    if click.shape!=(2,) or not np.isfinite(click).all() or not (0<=click[0]<w and 0<=click[1]<h):raise ValueError('Invalid click')
    c=CONFIG;half=c['window_half_size_px'];lo=np.maximum(0,np.floor(click-half).astype(int));hi=np.minimum([w,h],np.ceil(click+half+1).astype(int))
    x,y=lo;xx,yy=hi;patch=cv2.GaussianBlur(gray[y:yy,x:xx],(5,5),1)
    candidates=[];angles=np.linspace(0,2*np.pi,72,endpoint=False);unit=np.column_stack([np.cos(angles),np.sin(angles)])
    for level in c['threshold_levels']:
        _,binary=cv2.threshold(patch,level,255,cv2.THRESH_BINARY)
        contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour)<80:continue
            pts=contour[:,0,:]
            if np.any(pts<=1) or np.any(pts>=np.array([patch.shape[1]-2,patch.shape[0]-2])):continue
            (cx,cy),axes,angle=cv2.fitEllipse(contour);radii=np.asarray(axes)/2;radius=float(np.mean(radii))
            center=np.array([cx+x,cy+y])
            if min(radii)<c['min_radius_px'] or max(radii)>c['max_radius_px'] or min(radii)/max(radii)<c['min_axis_ratio']:continue
            if np.linalg.norm(center-click)>c['max_click_distance_px']:continue
            theta=np.deg2rad(angle);R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            normalized=((pts-[cx,cy])@R)/radii
            radial=np.abs(np.linalg.norm(normalized,axis=1)-1)*radius
            bins=np.floor((np.arctan2(normalized[:,1],normalized[:,0])+np.pi)/(2*np.pi)*36).astype(int)%36
            coverage=len(np.unique(bins))/36;error=float(np.percentile(radial,90))
            if coverage<c['min_angular_coverage'] or error>max(2.,c['max_radial_error_fraction']*radius):continue
            area=cv2.contourArea(contour)/(np.pi*radii.prod())
            if not .85<area<1.15:continue
            def sample(factor):
                p=(unit*radii*factor)@R.T+[cx,cy]
                return cv2.remap(patch,p[:,0:1].astype(np.float32),p[:,1:2].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel().astype(float)
            contrast=sample(1.10)-sample(.90)
            # Either polarity is valid (a hole may show a bright jig beneath it).
            positive=float(np.mean(contrast>=c['min_edge_contrast_dn']))
            negative=float(np.mean(contrast<=-c['min_edge_contrast_dn']))
            support=max(positive,negative)
            if support<c['min_contrast_angle_fraction']:continue
            candidates.append(dict(center_xy=center.tolist(),radius_px=radius,radius_axes_xy=radii.tolist(),
                ellipse_angle_deg=float(angle),level=level,angular_coverage=coverage,
                radial_p90_error_px=error,edge_contrast_support=support,polarity='dark_to_bright' if positive>=negative else 'bright_to_dark'))
    groups=[]
    for item in candidates:
        group=next((g for g in groups if np.linalg.norm(np.asarray(item['center_xy'])-np.median([p['center_xy'] for p in g],axis=0))<=max(3.,.04*item['radius_px'])
                    and max(item['radius_px'],np.median([p['radius_px'] for p in g]))/min(item['radius_px'],np.median([p['radius_px'] for p in g]))<=1.12),None)
        if group is None:groups.append([item])
        else:group.append(item)
    stable=[]
    for group in groups:
        levels=sorted({p['level'] for p in group});radii=[p['radius_px'] for p in group]
        center=np.median([p['center_xy'] for p in group],axis=0)
        spread=float(np.max(np.linalg.norm(np.asarray([p['center_xy'] for p in group])-center,axis=1)))
        if len(levels)<c['min_threshold_count'] or levels[-1]-levels[0]<c['min_threshold_span_dn']:continue
        if max(radii)/min(radii)>c['max_radius_variation'] or spread>max(2.,c['max_center_spread_fraction']*np.median(radii)):continue
        best=min(group,key=lambda p:p['radial_p90_error_px'])
        stable.append(dict(center_xy=center.tolist(),radius_px=float(np.median(radii)),
            radius_axes_xy=np.median([p['radius_axes_xy'] for p in group],axis=0).tolist(),
            ellipse_angle_deg=best['ellipse_angle_deg'],thresholds=levels,threshold_count=len(levels),
            max_center_spread_px=spread,radial_p90_error_px=max(p['radial_p90_error_px'] for p in group),
            angular_coverage=min(p['angular_coverage'] for p in group),edge_contrast_support=min(p['edge_contrast_support'] for p in group),
            polarity=best['polarity']))
    diagnostics=dict(click_xy=click.tolist(),local_box_xyxy=[int(v) for v in [x,y,xx,yy]],
        candidate_count=len(candidates),stable_rings=stable,configuration=c)
    if not stable:raise HoleSnapError('Không tìm được biên lỗ ổn định qua nhiều ngưỡng. Hãy zoom và nhấp lại gần tâm lỗ.',diagnostics)
    # Inner/outer ring boundaries may share a center. They are corroboration,
    # not competing holes. A second distinct reliable center is ambiguous.
    winner=max(stable,key=lambda p:(p['threshold_count'],-p['max_center_spread_px']))
    if any(np.linalg.norm(np.asarray(p['center_xy'])-winner['center_xy'])>max(5.,.06*winner['radius_px']) for p in stable):
        raise HoleSnapError('Có nhiều tâm vòng tròn khác nhau trong vùng chọn; hãy nhấp gần lỗ mong muốn hơn.',diagnostics)
    result=dict(winner,click_xy=click.tolist(),local_box_xyxy=diagnostics['local_box_xyxy'],
        click_to_center_distance_px=float(np.linalg.norm(np.asarray(winner['center_xy'])-click)),
        compatible_ring_count=len(stable),method='click-guided multi-isophote ellipse with radial contrast verification',
        fitted_center_verified=True,operator_confirmed=False,raw_hough_fallback=False,configuration=c)
    return result
