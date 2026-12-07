"""Illustrate actual visible flank locations around an UNKNOWN artwork pixel."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from pcb_scratch_trace_continuity_unknown import ContinuityConfig,build_design_reference,continuity_events
from evaluate_pcb_scratch_opencv import save_json,save_image


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('result',type=Path)
    out=parser.parse_args().result.resolve();cv2.setNumThreads(4)
    model=json.loads((out/'models/IMAGE_0001.json').read_text(encoding='utf-8'))
    design=build_design_reference(cv2.imread(model['template'],0))
    image=cv2.imread(str(out/'frames/IMAGE_0001_aligned.png'),0)
    events=continuity_events(image,design)
    preferred=np.zeros(image.shape,bool);preferred[685:900,460:1120]=True
    choose=(events['unknown_context']==1)&preferred
    if not choose.any():choose=events['unknown_context']==1
    if not choose.any():
        save_json(out/'unknown_context_pair.json',dict(status='NO_COMPATIBLE_PAIR_FOUND',hidden_verdict=None))
        return
    yy,xx=np.nonzero(choose);index=np.argmin((xx-790.)**2+(yy-790.)**2);x,y=int(xx[index]),int(yy[index])
    view=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    unknown=design['unknown'];view[unknown]=(view[unknown]*.75+np.array([0,120,255])*.25).astype(np.uint8)
    visible=[];config=ContinuityConfig()
    for k in range(4):
        sx,sy,geometry,moved=design['_visible_flank_geometry_cache'][(k,config)]
        p=(int(round(float(sx[y,x]))),int(round(float(sy[y,x]))))
        cv2.circle(view,p,6,(255,255,0),-1)
        cv2.putText(view,f'V{k+1}',(p[0]+9,p[1]),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,0),2)
        visible.append(dict(sample=k+1,xy=list(p),unknown=bool(design['unknown'][p[1],p[0]]),
            geometry_compatible=bool(geometry[y,x]),flank_relocated=bool(moved[y,x])))
    cv2.drawMarker(view,(x,y),(255,0,255),cv2.MARKER_TILTED_CROSS,18,3)
    cv2.putText(view,'UNKNOWN - NO HIDDEN TRACK VERDICT',(max(10,x-250),y-20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,0,255),2)
    canvas=cv2.copyMakeBorder(view,80,0,0,0,cv2.BORDER_CONSTANT,value=(240,240,240))
    cv2.putText(canvas,'ORANGE: UNKNOWN | CYAN: MEASURED VISIBLE FLANKS',(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1)
    cv2.putText(canvas,'Compatible visible context does not classify the conductor behind printing.',(15,58),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
    save_image(out/'unknown_context_pair.png',canvas)
    save_json(out/'unknown_context_pair.json',dict(image_id='IMAGE_0001',coordinate_system='PCB1536',unknown_xy=[x,y],
        observation_state=int(design['observation_state'][y,x]),context='UNKNOWN_WITH_COMPATIBLE_VISIBLE_ENDS',
        visible_flanks=visible,hidden_verdict=None,scratch_event_at_hidden_pixel=bool(events['event_mask'][y,x])))
    with (out/'BAO_CAO_CONTINUITY_UNKNOWN.md').open('a',encoding='utf-8') as f:
        f.write('\n## Vị trí lấy mẫu thực tế quanh UNKNOWN\n\n`unknown_context_pair.png` minh họa một pixel UNKNOWN trên IMAGE_0001: dấu tím là vị trí bị che, các điểm cyan là flank thật được đo ở phần nhìn thấy. Tọa độ canonical và trạng thái ở `unknown_context_pair.json`. Không vẽ nối như đường mạch đã được xác nhận, không tạo event tại tâmUNKNOWN và không suy ra kết luận phần mạch ẩn. File tạo mới: `src/illustrate_pcb_scratch_unknown_context.py`.\n')
    print(out/'unknown_context_pair.png')


if __name__=='__main__':main()
