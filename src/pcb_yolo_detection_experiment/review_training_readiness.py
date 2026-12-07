"""Render confirmed annotations and check physical-board split readiness offline."""
from collections import Counter
from datetime import datetime
import importlib.util
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from prepare import BRANCH, ROOT, load, output, read_bmp, sha, table
from label_boxes import check_image, draft_path, read_draft


def save_image(path, pixels):
    with path.open('xb') as stream:
        stream.write(cv2.imencode(path.suffix, pixels)[1].tobytes())


def render(image, boxes, pins):
    overlay=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    for i,pin in enumerate(pins,1):
        x,y,w,h=boxes[pin['pin_id']]
        cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(30,230,60),4,cv2.LINE_AA)
        label=f'{i:02d} {pin["pin_id"]}'
        position=(max(2,x),max(32,y-7))
        cv2.putText(overlay,label,position,0,.95,(10,10,10),6,cv2.LINE_AA)
        cv2.putText(overlay,label,position,0,.95,(30,230,60),2,cv2.LINE_AA)
    return overlay


def main():
    pins=load(BRANCH/'pin_mapping.json')['pins']
    ids=[r['pin_id'] for r in pins]
    mapping=load(BRANCH/'pin_mapping.json')
    if len(set(ids))!=34 or len(mapping['pairs'])!=25:
        raise ValueError('Cần đúng 34 chân và 25 cặp trong cấu hình.')
    records=load(BRANCH/'camera_inventory.json')['images']
    selected=[]
    for record in records:
        label=draft_path(BRANCH,record)
        boxes,confirmed=read_draft(label,record,ids)
        if confirmed:
            selected.append((record,label,boxes))
    if not selected:
        raise ValueError('Chưa có ảnh được duyệt.')
    out=BRANCH/'reviews'/f'readiness_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    out.mkdir(parents=True)
    (out/'overlays').mkdir()
    inventory=[]
    groups=[]
    seen={}
    problems=[]
    tile_w,tile_h=1400,1010
    board_w,board_h=1100,1160
    sheet=np.full((((len(selected)+1)//2)*tile_h,tile_w*2,3),235,np.uint8)
    boards=np.full((((len(selected)+1)//2)*board_h,board_w*2,3),235,np.uint8)
    for index,(record,label,boxes) in enumerate(selected):
        source=check_image(record)
        raw,image=read_bmp(source)
        label_digest=sha(label.read_bytes())
        pixel_digest=sha(image.tobytes())
        if pixel_digest in seen:
            problems.append(dict(image_id=record['image_id'],reason='duplicate_pixels',other=seen[pixel_digest]))
        seen[pixel_digest]=record['image_id']
        report=load(Path(record['metadata']))
        report=report.get('alignment',report)
        snapshot=report['snapshot']
        if Path(report['source_path']).resolve()!=source.resolve() or snapshot['pixel_bytes_sha256']!=pixel_digest:
            raise ValueError('Metadata BMP không khớp '+source.name)
        # Use physical identity only if explicitly present in source metadata.
        known={str(v).strip() for v in (record.get('physical_pcb_id'),report.get('physical_pcb_id'),
                                      snapshot.get('physical_pcb_id')) if v and str(v).strip().upper()!='UNKNOWN'}
        if len(known)>1:
            raise ValueError('Metadata danh tính PCB mâu thuẫn: '+source.name)
        group=next(iter(known)) if known else 'UNKNOWN'
        group_evidence='metadata physical_pcb_id' if known else 'Chưa có metadata xác nhận PCB vật lý'
        groups.append(dict(image_id=record['image_id'],filename=source.name,physical_pcb_id=group,
                           identity_status='CONFIRMED_METADATA' if known else 'NEEDS_USER_CONFIRMATION',
                           evidence=group_evidence,split=''))
        overlay=render(image,boxes,pins)
        overlay_path=out/'overlays'/f'{record["image_id"]}.jpg'
        save_image(overlay_path,overlay)
        origin_x=(index%2)*tile_w
        origin_y=(index//2)*tile_h
        cv2.putText(sheet,source.name,(origin_x+15,origin_y+28),0,.72,(20,20,20),2,cv2.LINE_AA)
        cv2.putText(sheet,f'34 boxes | Physical PCB: {group}',(origin_x+15,origin_y+58),0,.65,(20,20,20),1,cv2.LINE_AA)
        target=cv2.resize(overlay,(1380,920),interpolation=cv2.INTER_AREA)
        sheet[origin_y+74:origin_y+994,origin_x+10:origin_x+1390]=target
        all_boxes=np.array(list(boxes.values()))
        lo=np.maximum(0,all_boxes[:,:2].min(0)-100)
        hi=np.minimum(np.array(image.shape[::-1]),(all_boxes[:,:2]+all_boxes[:,2:]).max(0)+100)
        x,y=map(int,lo)
        xx,yy=map(int,hi)
        crop=overlay[y:yy,x:xx]
        scale=min(1080/crop.shape[1],1070/crop.shape[0])
        view=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        bx,by=(index%2)*board_w,(index//2)*board_h
        cv2.putText(boards,source.name,(bx+10,by+28),0,.64,(20,20,20),1,cv2.LINE_AA)
        boards[by+65:by+65+view.shape[0],bx+10:bx+10+view.shape[1]]=view
        orientation=(report.get('bridge',{}).get('auto_rotation') or {}).get('detected_clockwise')
        if orientation is None:
            orientation=(report.get('bridge',{}).get('sift') or {}).get('orientation')
        inventory.append(dict(image_id=record['image_id'],filename=source.name,source=str(source),
             label=str(label),label_sha256=label_digest,file_sha256=sha(raw),pixel_sha256=pixel_digest,
             width=image.shape[1],height=image.shape[0],box_count=len(boxes),orientation_metadata=orientation,
             overlay=str(overlay_path.relative_to(out))))
        assert sha(label.read_bytes())==label_digest and sha(source.read_bytes())==record['file_sha256']
    save_image(out/'contact_sheet_originals.jpg',sheet)
    save_image(out/'contact_sheet_board_details.jpg',boards)
    table(out/'verified_images.csv',inventory)
    table(out/'physical_pcb_groups.csv',groups)
    status='BLOCKED_UNKNOWN_PHYSICAL_PCB' if any(r['physical_pcb_id']=='UNKNOWN' for r in groups) else 'REQUIRES_GROUP_SPLIT'
    counts=Counter(r['physical_pcb_id'] for r in groups)
    output(out/'readiness.json',dict(status=status,images=len(selected),boxes=sum(r['box_count'] for r in inventory),
        groups=dict(counts),duplicate_issues=problems,training_started=False,
        ultralytics_installed=importlib.util.find_spec('ultralytics') is not None,
        sources_protected=True))
    links=[f'- [{r["filename"]}]({r["overlay"]})' for r in inventory]
    text=[
        '# Chuẩn bị pipeline YOLO và kiểm tra điều kiện huấn luyện','',
        f'Đã kiểm tra {len(selected)} ảnh đã duyệt, {sum(r["box_count"] for r in inventory)} box một lớp solder_pin. '
        'Mỗi ảnh có đủ 34 ID riêng, box nằm trong ảnh và BMP khớp checksum camera. '
        f'Số ảnh trùng pixel trong tập đã duyệt là {len(problems)}.',
        '', '[Contact sheet toàn ảnh](contact_sheet_originals.jpg) · '
        '[Contact sheet vùng PCB](contact_sheet_board_details.jpg) · [Từng ảnh và checksum](verified_images.csv)',
        '', '## Nhóm PCB và chia dữ liệu','',
        f'Tất cả {counts.get("UNKNOWN",0)} ảnh hiện có danh tính vật lý UNKNOWN. Metadata và nhãn box '
        'không có bằng chứng xác nhận các PCB vật lý. Thời điểm chụp, ánh sáng, hướng xoay và hình dạng '
        'PCB giống nhau chưa đủ để xác nhận hai ảnh cùng một bo.',
        '', '[Bảng nhóm cần người dùng xác nhận](physical_pcb_groups.csv). Điền cùng physical_pcb_id '
        'cho các ảnh cùng bo, kể cả khác hướng hoặc ánh sáng. Cần tối thiểu ba PCB độc lập để có '
        'Train, Validation và Test theo nhóm. Ba PCB là mức tối thiểu tổ chức tập thử, cần thêm bo '
        'để đánh giá độ tổng quát tin cậy. Nếu thực tế chỉ có một hoặc hai PCB, chụp thêm PCB độc lập.',
        '', f'Trạng thái {status}. Chưa tạo bản chia tập hoặc chạy huấn luyện. '
        'Cột split để trống. Sau khi xác nhận danh tính, ưu tiên các nhóm lớn vào Train, '
        'giữ ít nhất một nhóm riêng cho Validation và Test. Tỷ lệ chia phụ thuộc số nhóm thực tế.',
        '', '## Cách tiếp tục','',
        'Công cụ label_boxes.py --export SPLIT_CSV xuất BMP và TXT YOLO đã duyệt sang thư mục phiên bản riêng. '
        'Nhãn YOLO chỉ có class 0; pin ID lưu trong JSON và label_row_order.json để kiểm tra. '
        'Thứ tự output detection không xác định pin ID.',
        '', '## Đánh giá sau huấn luyện','',
        '- Đo precision, recall, mAP và tỷ lệ ảnh có đủ 34 chân ghép một-một với box thật.',
        '- Từ tâm detection, đánh giá cả bốn giả thuyết hướng bằng bố cục 34 tâm chuẩn. '
        'Gán ID toàn cục với ràng buộc khoảng cách và thứ tự hàng. Dùng đặc trưng cấu trúc PCB độc lập '
        'để kiểm chứng hướng. Nghiệm mơ hồ giữ UNKNOWN.',
        '- Đối chiếu ID dự đoán với ID thủ công. Báo cáo tỷ lệ đủ 34 ID đúng, thiếu ID và gán nhầm ID. '
        'Tra 25 cặp theo pin_mapping.json và đo số cặp đủ hai đầu mút đúng.',
        '- Đánh giá theo từng hướng 0°, 90°, 180°, 270° trên Test. Các biến thể xoay từ một ảnh '
        'nằm cùng split và báo cáo riêng với ảnh chụp xoay thật.',
        '- YOLO chưa có checkpoint trong thí nghiệm này nên chưa có detection, crop YOLO hoặc kết quả '
        'thực nghiệm về tương thích MobileNet. Crop cầu hàn cần đủ hai pad và khoảng trống. '
        'Giữ kích thước, hướng và biên ngữ cảnh theo 25 ROI để so sánh với crop hiện tại. '
        'Checkpoint vòng 3 dùng RGB letterbox 224×224 và chuẩn hóa ImageNet.',
        '- Nhánh thiếu thiếc đang dùng 32 ROI và 18 đặc trưng OpenCV. Crop sát theo box '
        'làm đổi đặc trưng độ sáng toàn ROI. Cần đối chiếu trên cùng ảnh có nhãn, dùng '
        'đúng scaler và thứ tự đặc trưng. Hai vị trí A1/A2 cần kiểm chứng trước khi mở rộng lên 34.',
        '', '## Overlay từng ảnh','',*links,'',
        'Kiến trúc thử nghiệm đề xuất Camera → YOLO → Ghép 34 ID và xác minh hướng → '
        'Tạo crop đúng phạm vi → MobileNet. Các checkpoint và pipeline chính không tham gia tạo nhãn mới.',
    ]
    (out/'BAO_CAO_SAN_SANG_HUAN_LUYEN.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(out)
    print(status,dict(counts))


if __name__=='__main__':
    main()
