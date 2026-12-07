"""PCB silhouette and edge-line fitting, without feature descriptors or RANSAC."""
import cv2
import numpy as np
from itertools import product

LIMITS=dict(min_area_fraction=.08,min_side_fraction=.25,max_aspect=1.35,min_fill=.70,
            search_band_fraction=.06,min_line_samples=40,min_line_span=.65,
            max_line_median_px=3.,max_line_p90_px=6.,min_edge_gradient=12.)


def cyclic(p):
    p=np.float64(p);c=p.mean(axis=0)
    p=p[np.argsort(np.arctan2(p[:,1]-c[1],p[:,0]-c[0]))]
    if cv2.contourArea(p.astype(np.float32),oriented=True)<0:p=p[::-1]
    return np.roll(p,-int(np.argmin(p.sum(axis=1))),axis=0)


def intersection(a,b):
    p=np.cross(a,b)
    if abs(p[2])<1e-9:raise ValueError('Parallel boundary lines')
    return p[:2]/p[2]


def detect(gray):
    h,w=gray.shape;scale=min(1.,1400/max(h,w))
    small=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    S=np.array([w/small.shape[1],h/small.shape[0]])
    _,binary=cv2.threshold(cv2.GaussianBlur(small,(5,5),0),0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    choices=[]
    for contour in contours:
        area=cv2.contourArea(contour);box=cv2.minAreaRect(contour);bw,bh=box[1]
        if (min(bw,bh)>=small.shape[1]*.25 and max(bw,bh)/max(1,min(bw,bh))<=1.35
                and area>=small.size*.08 and area/max(1,bw*bh)>=.7):
            choices.append(cv2.boxPoints(box)*S)
    result=dict(passed=False,reason='',region_candidates=len(choices),corners=None,lines=[],thresholds=LIMITS)
    if len(choices)!=1:
        result['reason']='PCB silhouette missing or ambiguous';return result
    coarse=cyclic(choices[0]);result['coarse_corners']=coarse.tolist()
    smoothed=cv2.GaussianBlur(gray,(5,5),1.2)
    gx=cv2.Sobel(smoothed,cv2.CV_32F,1,0);gy=cv2.Sobel(smoothed,cv2.CV_32F,0,1)
    fitted=[]
    for i,(p,q) in enumerate(zip(coarse,np.roll(coarse,-1,axis=0))):
        direction=q-p;length=np.linalg.norm(direction);u=direction/length;n=np.array([-u[1],u[0]])
        band=max(24.,length*.06)
        along=np.linspace(.10,.90,160)
        offsets=np.arange(-int(band),int(band)+1)
        sample=p+along[:,None]*direction
        xy=sample[:,None,:]+offsets[None,:,None]*n
        valid=((xy[:,:,0]>=2)&(xy[:,:,0]<w-2)&(xy[:,:,1]>=2)&(xy[:,:,1]<h-2))
        xx=xy[:,:,0].astype(np.float32);yy=xy[:,:,1].astype(np.float32)
        grad=np.abs(cv2.remap(gx,xx,yy,cv2.INTER_LINEAR)*n[0]+cv2.remap(gy,xx,yy,cv2.INTER_LINEAR)*n[1])
        # Prefer a single coherent edge offset rather than unrelated inner traces.
        grad[~valid]=0
        response=np.median(grad,axis=0)
        j=int(response.argmax());offset=float(offsets[j])
        near=(abs(offsets-offset)<=8)
        local=grad.copy();local[:,~near]=0
        selected=local.argmax(axis=1);strength=local[np.arange(len(along)),selected]
        good=strength>=12
        pts=xy[np.arange(len(along)),selected][good]
        line_record=dict(side=i,sample_count=int(good.sum()),span_fraction=float(np.ptp(along[good])) if good.any() else 0.,
                         coarse_offset_px=offset,median_edge_gradient=float(np.median(strength)))
        if len(pts)<40 or line_record['span_fraction']<.65:
            result['lines'].append(line_record);result['reason']='Insufficient continuous boundary edge';return result
        center=pts.mean(axis=0);_,_,v=np.linalg.svd(pts-center,full_matrices=False)
        normal=v[-1];line=np.r_[normal,-normal@center]
        errors=np.abs(np.c_[pts,np.ones(len(pts))]@line)
        line_record.update(median_fit_px=float(np.median(errors)),p90_fit_px=float(np.percentile(errors,90)),
                           line_abc=line.tolist(),samples=pts.tolist())
        result['lines'].append(line_record)
        if np.median(errors)>3 or np.percentile(errors,90)>6:
            result['reason']='Boundary line residual too large';return result
        fitted.append(line)
    corners=np.array([intersection(fitted[(i-1)%4],fitted[i]) for i in range(4)])
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):
        result['reason']='Boundary intersections form invalid quadrilateral';return result
    if corners.min()<0 or np.any(corners>=np.array([w,h])):
        result['reason']='Full PCB corners not inside source image';return result
    lengths=np.linalg.norm(np.roll(corners,-1,axis=0)-corners,axis=1)
    cosine=np.abs(np.sum((np.roll(corners,-1,axis=0)-corners)/lengths[:,None]*
                        (np.roll(corners,-2,axis=0)-np.roll(corners,-1,axis=0))/np.roll(lengths,-1)[:,None],axis=1))
    if lengths.max()/lengths.min()>1.5 or cosine.max()>.30:
        result['reason']='Boundary side proportions or angles implausible';return result
    result.update(passed=True,corners=corners.tolist(),reason='',rotation_axis_deg=float(np.degrees(np.arctan2(*(corners[1]-corners[0])[::-1]))))
    return result


def candidates(gray,hint=None):
    """Keep separate board/jig edge hypotheses; never equate the silhouette to PCB."""
    preliminary=detect(gray) if hint is None else {}
    coarse=np.array(hint if hint is not None else preliminary.get('coarse_corners',[]),np.float64)
    if coarse.shape!=(4,2):return [],dict(reason='No unique coarse silhouette',preliminary=preliminary)
    h,w=gray.shape;coarse=cyclic(coarse)
    sm=cv2.GaussianBlur(gray,(5,5),1.2)
    gx=cv2.Sobel(sm,cv2.CV_32F,1,0);gy=cv2.Sobel(sm,cv2.CV_32F,0,1)
    options=[]
    for i,(p,q) in enumerate(zip(coarse,np.roll(coarse,-1,axis=0))):
        v=q-p;length=np.linalg.norm(v);u=v/length;n=np.array([-u[1],u[0]])
        offsets=np.arange(-100,101) if hint is not None else np.arange(-round(.03*length),round(.14*length)+1)
        ts=np.linspace(.10,.90,160);xy=p+ts[:,None,None]*v+offsets[None,:,None]*n
        valid=(xy[:,:,0]>=2)&(xy[:,:,0]<w-2)&(xy[:,:,1]>=2)&(xy[:,:,1]<h-2)
        xx=xy[:,:,0].astype(np.float32);yy=xy[:,:,1].astype(np.float32)
        g=np.abs(cv2.remap(gx,xx,yy,cv2.INTER_LINEAR)*n[0]+cv2.remap(gy,xx,yy,cv2.INTER_LINEAR)*n[1]);g[~valid]=0
        response=np.median(g,axis=0);working=response.copy();peaks=[]
        for _ in range(6):
            j=int(working.argmax())
            if working[j]<12:break
            peaks.append(j);working[abs(offsets-offsets[j])<18]=0
        if hint is not None:
            peaks=[j for j in peaks if response[j]>=max(12.,response.max()*.25)]
            peaks=sorted(peaks,key=lambda j:abs(offsets[j]))[:3]
        else:peaks=peaks[:3]
        lines=[]
        for j in peaks:
            local=g.copy();local[:,abs(offsets-offsets[j])>7]=0
            idx=local.argmax(axis=1);strength=local[np.arange(len(ts)),idx];good=strength>=12
            if good.sum()<40 or np.ptp(ts[good])<.65:continue
            pts=xy[np.arange(len(ts)),idx][good];center=pts.mean(axis=0)
            _,_,v=np.linalg.svd(pts-center,full_matrices=False);normal=v[-1]
            line=np.r_[normal,-normal@center];err=np.abs(np.c_[pts,np.ones(len(pts))]@line)
            if np.median(err)>3 or np.percentile(err,90)>6:continue
            lines.append(dict(side=i,line_abc=line.tolist(),samples=pts.tolist(),sample_count=len(pts),
                median_fit_px=float(np.median(err)),p90_fit_px=float(np.percentile(err,90)),
                coarse_offset_px=float(offsets[j]),gradient=float(response[j])))
        options.append(lines)
    proposals=[]
    if all(options):
        for combo in product(*options):
            lines=[np.array(c['line_abc']) for c in combo]
            try:p=np.array([intersection(lines[(i-1)%4],lines[i]) for i in range(4)])
            except ValueError:continue
            if (not np.isfinite(p).all() or not cv2.isContourConvex(p.astype(np.float32)) or p.min()<0
                    or np.any(p>=np.array([w,h]))):continue
            v=np.roll(p,-1,axis=0)-p;l=np.linalg.norm(v,axis=1)
            if l.min()<w*.25 or l.max()/l.min()>1.5:continue
            cosine=np.abs(np.sum(v/l[:,None]*np.roll(v/l[:,None],-1,axis=0),axis=1))
            if cosine.max()>.30:continue
            proposals.append(dict(corners=p.tolist(),lines=list(combo)))
    return proposals,dict(coarse_corners=coarse.tolist(),line_options=options,candidate_count=len(proposals),
        reason='' if proposals else 'No four supported PCB boundary lines',
        policy='multiple coherent edges; interior PCB content must distinguish PCB from jig')
