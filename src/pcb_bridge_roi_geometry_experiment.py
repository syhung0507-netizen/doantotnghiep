"""OFFLINE experiment: verified holes + 43 local geometry gates, no SIFT veto.

No GUI imports, no ROI edits and no learned prediction until ALL gates pass.
Local matching uses PCB context, excluding solder domes and the inspected gap.
"""
from dataclasses import asdict,dataclass
import json
import hashlib
import cv2
import numpy as np
from pcb_mobilenet_inspection import PcbMobileNetInspector,AlignmentVerificationError
from pcb_bridge_hole_alignment import align_by_mounting_holes,HoleValidationError
from build_ok_v2_aligned_crops import crop_with_roi,gradient,THRESHOLDS


@dataclass(frozen=True)
class GeometryConfig:
    search_px:int=20
    context_px:int=64
    pad_exclusion_margin_px:int=8
    min_mask_pixels:int=256
    min_reference_gradient_std:float=1.
    min_correlation:float=THRESHOLDS['local_gradient_correlation']
    max_shift_px:float=THRESHOLDS['local_shift_px']
    min_pad_clearance_px:float=THRESHOLDS['min_projected_pad_envelope_clearance_px']
    min_valid_fraction:float=THRESHOLDS['coverage']
    max_anchor_disagreement_px:float=3.
    max_cycle_error_px:float=2.


def masked_zncc(search,template,mask):
    mask=mask.astype(np.float32)
    count=float(mask.sum())
    if count<1:return None
    mu=float(np.sum(template*mask)/count)
    centered=(template-mu)*mask
    variance=float(np.sum(centered*centered))
    if variance<1e-6:return None
    search=search.astype(np.float32)
    dot=cv2.matchTemplate(search,centered,cv2.TM_CCORR)
    sums=cv2.matchTemplate(search,mask,cv2.TM_CCORR)
    sums2=cv2.matchTemplate(search*search,mask,cv2.TM_CCORR)
    denominator=np.sqrt(np.maximum(sums2-sums*sums/count,0)*variance)
    scores=np.full(dot.shape,-1.,np.float32)
    np.divide(dot,denominator,out=scores,where=denominator>1e-5)
    scores[~np.isfinite(scores)]=-1
    return np.clip(scores,-1,1)


class ROIGeometryExperiment:
    def __init__(self,config=None):
        self.config=config or GeometryConfig()
        self.base=PcbMobileNetInspector(predictor=object())
        self.rois=self.base.rois
        self.document=json.loads(self.base.roi_file.read_text(encoding='utf-8'))
        self.reference=self.base.reference
        self.ref_gradient=gradient(self.reference)
        self.context_mask=np.full(self.reference.shape,255,np.uint8)
        self.context_mask[:50]=self.context_mask[-50:]=0
        self.context_mask[:,:50]=self.context_mask[:,-50:]=0
        for pad in self.document['pads']:
            cv2.circle(self.context_mask,tuple(np.rint(pad['center_xy']).astype(int)),
                       pad['radius_px']+self.config.pad_exclusion_margin_px,0,-1)
        for hole in self.base.holes:
            cv2.circle(self.context_mask,tuple(np.rint(hole).astype(int)),180,0,-1)

    def _anchor(self,query_gradient,valid,roi,endpoint,box,mask):
        c=self.config;x0,y0,x1,y1=box;s=c.search_px
        template=self.ref_gradient[y0:y1,x0:x1]
        count=int(np.count_nonzero(mask))
        result=dict(endpoint=endpoint,mask_pixels=count,passed=False)
        if count<c.min_mask_pixels or float(template[mask>0].std())<c.min_reference_gradient_std:
            result['reason']='insufficient_reference_context';return result
        search=query_gradient[y0-s:y1+s,x0-s:x1+s]
        scores=masked_zncc(search,template,mask)
        if scores is None:
            result['reason']='undefined_correlation';return result
        _,score,_,position=cv2.minMaxLoc(scores)
        dx,dy=position[0]-s,position[1]-s
        query_template=query_gradient[y0+dy:y1+dy,x0+dx:x1+dx]
        backsearch=self.ref_gradient[y0-s:y1+s,x0-s:x1+s]
        reverse=masked_zncc(backsearch,query_template,mask)
        cycle=None;reverse_score=None
        if reverse is not None:
            _,reverse_score,_,p=cv2.minMaxLoc(reverse)
            cycle=float(np.hypot(p[0]-s,p[1]-s))
        coverage=float(np.mean(valid[y0+dy:y1+dy,x0+dx:x1+dx][mask>0]==255))
        reasons=[]
        if score<c.min_correlation:reasons.append('weak_local_correlation')
        if cycle is None or cycle>c.max_cycle_error_px:reasons.append('inconsistent_reverse_match')
        if reverse_score is None or reverse_score<c.min_correlation:reasons.append('weak_reverse_correlation')
        if abs(dx)==s or abs(dy)==s:reasons.append('search_boundary_peak')
        if coverage<c.min_valid_fraction:reasons.append('context_missing_pixels')
        result.update(dx_px=dx,dy_px=dy,shift_px=float(np.hypot(dx,dy)),correlation=float(score),
                      reverse_correlation=reverse_score,cycle_error_px=cycle,context_valid_fraction=coverage,
                      passed=not reasons,reasons=reasons)
        return result

    def check_roi(self,aligned,valid,query_gradient,roi):
        c=self.config;s=c.search_px;h,w=aligned.shape
        polygon=np.array(roi['polygon_xy'])
        x0,y0=np.maximum(s,np.floor(polygon.min(axis=0)).astype(int)-c.context_px)
        x1,y1=np.minimum([w-s,h-s],np.ceil(polygon.max(axis=0)).astype(int)+c.context_px+1)
        mask=self.context_mask[y0:y1,x0:x1].copy()
        # The entire inspected pair/gap is excluded, so bridge/quantity changes
        # are not themselves alignment landmarks.
        cv2.fillPoly(mask,[np.rint(polygon-[x0,y0]).astype(np.int32)],0)
        yy,xx=np.mgrid[y0:y1,x0:x1]
        a,b=np.array(roi['pad_centers_xy']);axis=(b-a)/np.linalg.norm(b-a)
        midpoint=(a+b)/2
        projection=(xx-midpoint[0])*axis[0]+(yy-midpoint[1])*axis[1]
        halves=[((mask>0)&(projection<=0)).astype(np.uint8),((mask>0)&(projection>0)).astype(np.uint8)]
        anchors=[self._anchor(query_gradient,valid,roi,k,[int(x0),int(y0),int(x1),int(y1)],m) for k,m in enumerate(halves)]
        reasons=[]
        for k,check in enumerate(anchors):
            if not check['passed']:reasons.append(f'endpoint_{k+1}_unverified')
        displacement=None;clearances=[];shift=None
        if all('dx_px' in p for p in anchors):
            shifts=np.array([[p['dx_px'],p['dy_px']] for p in anchors])
            displacement=float(np.linalg.norm(shifts[0]-shifts[1]))
            shift=float(max(p['shift_px'] for p in anchors))
            affine=np.array(roi['source_to_crop_affine']);size=roi['crop_size']
            for point,radius,delta in zip(roi['pad_centers_xy'],roi['pad_envelope_radii_px'],shifts):
                px,py=affine@np.r_[np.array(point)+delta,1.]
                clearances.append(float(min(px,py,size['width']-1-px,size['height']-1-py)-radius))
            if shift>c.max_shift_px:reasons.append('local_shift_above_limit')
            if displacement>c.max_anchor_disagreement_px:reasons.append('endpoint_displacement_disagrees')
            if min(clearances)<c.min_pad_clearance_px-1e-6:reasons.append('pad_envelope_leaves_fixed_crop')
        else:reasons.append('local_displacement_unknown')
        valid_fraction=float(np.mean(crop_with_roi(valid,roi,nearest=True)==255))
        if valid_fraction<c.min_valid_fraction:reasons.append('roi_missing_source_pixels')
        return dict(roi_id=roi['id'],passed=not reasons,reasons=reasons,anchors=anchors,
                    max_shift_px=shift,endpoint_disagreement_px=displacement,
                    minimum_pad_clearance_px=min(clearances) if clearances else None,
                    valid_fraction=valid_fraction,context_bbox_xyxy=[int(x0),int(y0),int(x1),int(y1)],
                    status='GEOMETRY_VERIFIED' if not reasons else 'UNVERIFIED')

    def inspect_geometry(self,image):
        report=dict(geometry_passed=False,mobilenet_allowed=False,expected_roi_count=43,roi_results=[],
                    verified_roi_count=0,config=asdict(self.config),sift_is_diagnostic_only=True)
        try:
            aligned,valid,registration=align_by_mounting_holes(image,self.reference,self.base.holes)
            report['registration']=registration
        except (ValueError,cv2.error) as e:
            report.update(stage='holes',error=str(e))
            if isinstance(e,HoleValidationError):report['hole_diagnostics']=e.diagnostics
            return report,None
        try:report['diagnostic_sift']=self.base.verify_alignment(aligned)
        except AlignmentVerificationError as e:report['diagnostic_sift']=e.metrics
        qgradient=gradient(aligned)
        report['aligned_pixel_sha256']=hashlib.sha256(aligned.tobytes()).hexdigest()
        report['roi_results']=[self.check_roi(aligned,valid,qgradient,r) for r in self.rois]
        count=sum(r['passed'] for r in report['roi_results'])
        report.update(verified_roi_count=count,stage='roi_geometry',aligned_shape=list(aligned.shape))
        report['geometry_passed']=bool(registration.get('all_four_centers_verified') and
            len(report['roi_results'])==43 and len({r['roi_id'] for r in report['roi_results']})==43 and count==43)
        report['mobilenet_allowed']=report['geometry_passed']
        return report,aligned

    def predict_if_verified(self,report,aligned,predictor):
        expected={r['id'] for r in self.rois}
        rows=report.get('roi_results',[])
        if (not report.get('mobilenet_allowed') or not report.get('geometry_passed') or
                not report.get('registration',{}).get('all_four_centers_verified') or
                len(rows)!=43 or {r['roi_id'] for r in rows}!=expected or not all(r['passed'] for r in rows)):
            raise ValueError('MobileNet blocked: four verified anchors and all 43 verified ROIs are required')
        if (aligned is None or aligned.shape!=self.reference.shape or aligned.dtype!=np.uint8 or
                hashlib.sha256(aligned.tobytes()).hexdigest()!=report.get('aligned_pixel_sha256')):
            raise ValueError('MobileNet blocked: image differs from the frame whose geometry was verified')
        crops=[crop_with_roi(aligned,r) for r in self.rois]
        return predictor.predict(crops)

    def overlay(self,aligned,report):
        preview=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
        checks={r['roi_id']:r for r in report['roi_results']}
        for roi in self.rois:
            row=checks[roi['id']];color=(0,190,0) if row['passed'] else (0,0,230)
            cv2.polylines(preview,[np.rint(roi['polygon_xy']).astype(np.int32)],True,color,2)
            x,y=np.rint(roi['center_xy']).astype(int)
            cv2.putText(preview,str(roi['number']),(x-12,y-10),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
        cv2.putText(preview,f'ROI geometry: {report["verified_roi_count"]}/43 | NOT A DEFECT VERDICT',
                    (20,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,160,255),2)
        return preview
