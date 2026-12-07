"""Export detailed comparisons and measured track directions from a completed run."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from pcb_scratch_trace_continuity_unknown import build_design_reference
from evaluate_pcb_scratch_trace_continuity_unknown import V2,PREVIOUS as TRACE
from evaluate_pcb_scratch_opencv import read_csv,save_image,save_json


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    cv2.setNumThreads(4)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('result',type=Path)
    out=parser.parse_args().result.resolve();summary=load(out/'summary.json')
    rows=read_csv(out/'per_image.csv');byid={r['image_id']:r for r in rows};lines=read_csv(out/'polyline_coverage.csv')
    folder=out/'illustrations';folder.mkdir(exist_ok=False);manifest=[]
    def detail(ident,points,title,name):
        pred=load(out/'predictions'/f'{ident}.json');H=np.asarray(pred['homography'])
        xy=cv2.perspectiveTransform(np.float32(points)[None],H)[0]
        x0,y0=np.maximum(0,np.floor(xy.min(axis=0)-45)).astype(int)
        x1,y1=np.minimum(1536,np.ceil(xy.max(axis=0)+45)).astype(int)
        image=cv2.imread(str(out/'frames'/f'{ident}_aligned.png'))
        images=[image.copy() for _ in range(4)]
        if name.startswith(('true','miss')):cv2.polylines(images[0],[np.rint(xy).astype(np.int32)],False,(0,220,0),2)
        groups=[load(V2/'predictions'/f'{ident}.json')['filtered'],load(TRACE/'predictions'/f'{ident}.json')['detections'],pred['detections']]
        for panel,items in zip(images[1:],groups):
            for d in items:
                p=cv2.perspectiveTransform(np.float32(d['polyline_original'])[None],H)[0]
                cv2.polylines(panel,[np.rint(p).astype(np.int32)],False,(0,0,255),2)
        tiles=[]
        for label,panel in zip(['QUERY / MANUAL GT','V2','PREVIOUS CONTINUITY','CONTINUITY UNKNOWN'],images):
            crop=panel[y0:y1,x0:x1];h,w=crop.shape[:2];scale=min(480/w,380/h)
            crop=cv2.resize(crop,(max(1,round(w*scale)),max(1,round(h*scale))))
            tile=np.full((460,500,3),240,np.uint8);tile[70:70+crop.shape[0],10:10+crop.shape[1]]=crop
            cv2.putText(tile,label,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),1)
            cv2.putText(tile,ident+' '+title,(10,45),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,0,0),1)
            tiles.append(tile)
        save_image(folder/f'{name}.png',np.hstack(tiles))
        manifest.append(dict(case=name,image_id=ident,filename=byid[ident]['filename'],source_path=byid[ident]['source_path'],
            original_points=points,canonical_bbox=[int(x0),int(y0),int(x1),int(y1)],description=title))
    for i,r in enumerate(sorted([r for r in lines if float(r['continuity_coverage'])>0],key=lambda r:-float(r['continuity_coverage']))[:5],1):
        detail(r['image_id'],json.loads(r['original_gt_points']),f'GT#{r["polyline_index"]} cover={float(r["continuity_coverage"]):.0%}',f'true_partial_{i}')
    false=sorted([r for r in rows if r['label']=='NO_SCRATCH' and int(r['candidates'])>0],key=lambda r:-int(r['candidates']))[:5]
    for i,r in enumerate(false,1):
        d=load(out/'predictions'/f'{r["image_id"]}.json')['detections'][0]
        detail(r['image_id'],d['polyline_original'],'FALSE '+d['candidate_id'],f'false_{i}')
    for ident,index in [('IMAGE_0075',6),('IMAGE_0076',4),('IMAGE_0077',10)]:
        r=next(r for r in lines if r['image_id']==ident and int(r['polyline_index'])==index)
        detail(ident,json.loads(r['original_gt_points']),f'GT#{index} cover={float(r["continuity_coverage"]):.0%}',f'miss_or_partial_{ident}_{index}')
    # Show trace direction and numerical width samples; reconstruction uses the
    # same immutable template and code, not GT or inferred query labels.
    for p in (out/'models').glob('*.json'):
        m=load(p);design=build_design_reference(cv2.imread(m['template'],0))
        image=cv2.cvtColor(cv2.imread(m['template'],0),cv2.COLOR_GRAY2BGR);samples=[]
        for y in range(90,1450,45):
            for x in range(90,1450,45):
                if not design['valid'][y,x]:continue
                tx,ty=float(design['tx'][y,x]),float(design['ty'][y,x]);width=float(design['width'][y,x])
                a=(round(x-tx*13),round(y-ty*13));b=(round(x+tx*13),round(y+ty*13))
                cv2.arrowedLine(image,a,b,(0,220,0),1,tipLength=.25)
                cv2.putText(image,str(round(width)),(x+3,y),cv2.FONT_HERSHEY_SIMPLEX,.25,(0,0,255),1)
                samples.append(dict(x=x,y=y,tangent_x=tx,tangent_y=ty,width_canonical_px=width))
        save_image(folder/f'{p.stem}_directions_widths.png',image)
        save_json(folder/f'{p.stem}_directions_widths.json',samples)
    with (folder/'cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[0]));writer.writeheader();writer.writerows(manifest)
    with (out/'BAO_CAO_CONTINUITY_UNKNOWN.md').open('a',encoding='utf-8') as f:
        f.write('\n## Ảnh chi tiết bổ sung\n\n`illustrations/` có so sánh4panel ảnh gốc/GT, V2, tham chiếu đường mạch và continuity; `cases.csv` ghi file và vị trí. `*_directions_widths.png` vẽ hướng xanh và chiều rộng đỏ (canonicalpixel), kèm JSON các mẫu đo.\n\n')
        f.write(f'Ảnh ví dụ falsepositive: {[r["filename"] for r in false]}. Nét đạt50% của bản mới: {summary["gt_lines_covered"]}/71. File tạo thêm: `src/illustrate_pcb_scratch_trace_continuity_unknown.py`; tài liệu: `docs/pcb_scratch_trace_continuity_unknown.md`.\n')
    print(json.dumps(dict(illustrations=str(folder),cases=len(manifest)),indent=2))


if __name__=='__main__':main()
