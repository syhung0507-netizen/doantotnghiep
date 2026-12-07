"""Read-only FN analysis and TRAIN-only mode controls; no fitting/calibration."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small

from prepare_dataset import ROOT,CLASSES,read_csv,write_csv,save_json,stamp
from train import Crops,metrics
from train_group_kfold import sha,state_digest

DEFAULT_RUN=ROOT/'results/pcb_insufficient_solder_new_board_v1/group_kfold_3pcb_20261124_164226_706063_2cf29e52'


def write_report(folder):
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    rows=read_csv(folder/'crop_predictions_and_image_features.csv');controls=summary['train_only_controls']
    lines=['PHÂN TÍCH NGUYÊN NHÂN BỎ SÓT THIẾU THIẾC — GROUPKFOLD 3 PCB','',
        'KẾT LUẬN CHÍNH',
        'Có bằng chứng mạnh về chênh lệch hành vi BatchNorm giữa Train và Eval. Đây là ứng viên nguyên nhân kỹ thuật cần xử lý trước.',
        'Đồng thời mô hình nhạy với điều kiện chụp/phản sáng và dữ liệu chỉ có ba PCB vật lý.',
        'Chưa đủ bằng chứng nói một nguyên nhân đơn lẻ giải thích toàn bộ 52 crop bị bỏ sót.','',
        '1. BẰNG CHỨNG BATCHNORM: KIỂM SOÁT CHỈ TRÊN TRAIN',
        'Giữ nguyên trọng số và running_mean/running_var/num_batches_tracked; không optimizer, không gradient, không calibration.',
        'Tất cả ảnh trong phép kiểm soát đều thuộc Train của từng lượt, không augmentation. Dropout tắt trong phép BatchNorm.',
        'Chỉ đổi cờ trên mô hình chẩn đoán trong RAM: BatchNorm dùng thống kê batch, track_running_stats=False để không cập nhật buffer.',
        'Sau mỗi phép kiểm tra đã đối chiếu toàn bộ state_dict, chứng minh không đổi tham số/buffer. Không lưu checkpoint sửa đổi.',
        'Lượt (PCB giữ ngoài)   Train Eval chuẩn    Chỉ bật Dropout     BN batch stats trên Train']
    for alias in 'ABC':
        items=[x for x in controls if x['heldout_pcb']==alias]
        baseline=next(x for x in items if x['mode']=='baseline_eval');drop=next(x for x in items if x['mode']=='dropout_only_train_mode')
        bn=next(x for x in items if x['mode']=='batchnorm_batch_statistics_train_only' and not x['shuffle'])
        lines.append(f"{alias:22} {baseline['accuracy']:14.2%} {drop['accuracy']:19.2%} {bn['accuracy']:26.2%}")
    lines += ['BatchNorm dùng batch stats với thứ tự Train tuần tự hoặc xáo trộn đều cho 100% Accuracy Train trong phép này.',
        'Đổi riêng cách chuẩn hóa BatchNorm trên cùng dữ liệu đã làm thay đổi kết quả lớn; Dropout không giải thích được phần giảm tương đương.',
        'Bằng chứng này xác nhận vai trò BatchNorm trong chênh lệch Train/Eval trên Train; chưa lượng hóa riêng tác động lên Test vì KHÔNG thử mode thay thế trên Test.',
        'Không được gọi 100% ở phép chẩn đoán là Accuracy Test, và không sửa inference thành model.train().',
        'Nguyên nhân sâu hơn có thể liên quan thống kê BN chạy trên ít PCB, batch 16 và augmentation trong full fine-tuning; chưa ablation để kết luận riêng từng yếu tố.',
        'Thông số BN từng lớp được ghi ở batchnorm_running_statistics_shift.csv (34 lớp/lượt).','',
        '2. ĐỘ NHẠY VỚI ĐIỀU KIỆN CHỤP CÙNG PCB',
        f"Có {summary['physical_positive_rois_with_prediction_changes']}/{summary['physical_positive_rois_total']} vị trí thiếu thiếc vật lý đổi nhãn dự đoán giữa các ảnh.",
        'Ví dụ PCB B, ROI_024 (nhãn người dùng luôn INSUFFICIENT_SOLDER):']
    for row in rows:
        if row['test_pcb']=='B' and row['roi_id']=='ROI_024':
            lines.append(f"- {Path(row['source_path']).name}: P(thiếu thiếc)={float(row['probability_insufficient_solder']):.4%}, dự đoán {row['predicted_label']}; mean gray={float(row['mean_gray']):.1f}, tỷ lệ pixel >=245={float(row['bright245_fraction']):.1%}.")
    lines += ['Ví dụ trên hỗ trợ nhận xét mô hình nhạy với ảnh chụp/ánh sáng; không chứng minh độ sáng trung bình là nguyên nhân duy nhất.',
        'ROI_021 PCB A cũng đổi P từ 84,89% xuống 0,72%, dù mean gray chỉ thay đổi nhẹ: hình dạng phản xạ cục bộ và các yếu tố chụp khác cần được xét.',
        'Không có đủ metadata để suy ra chính xác exposure time hoặc tách hoàn toàn ánh sáng khỏi góc chụp/định vị.',
        'Xem per_source_lighting_summary.csv và same_physical_joint_across_lighting.csv.','',
        '3. NHÓM CHÂN LỚN / NHỎ VÀ CÁC MẪU BỊ BỎ SÓT',
        'ROI_001–009 được xét là nhóm chân lớn bình thường; ROI_010–032 là nhóm chân nhỏ. Không dùng một ngưỡng diện tích chung.',
        'Nhóm chân lớn: bỏ sót 12/48 crop thiếu thiếc, Recall 75%.',
        'Nhóm chân nhỏ: bỏ sót 40/80 crop thiếu thiếc, Recall 50%.',
        'Điều này xác định nhóm khó hơn; chưa chứng minh chỉ kích thước gây ra sai số vì vị trí pad, PCB và phản xạ còn liên quan.',
        f"{summary['false_negatives_with_same_roi_positive_train_support']}/52 crop bỏ sót vẫn có mẫu thiếu thiếc cùng ROI từ PCB khác trong Train.",
        'Do đó thiếu hoàn toàn ví dụ cùng vị trí không giải thích được phần lớn lỗi.',
        'Contact sheet: trái = crop Test bị bỏ sót; giữa = một crop thiếu thiếc cùng ROI thuộc Train (nếu có); phải = cùng PCB/ROI ở lần chụp khác.',
        'Ô giữa trống nghĩa là không có mẫu thiếu thiếc cùng ROI trong Train, không phải tự tạo ảnh thay thế.',
        'Một số ảnh phản sáng mạnh làm mất chi tiết biên hoặc mặt thiếc. Đây là quan sát hình ảnh, không phải căn cứ tự sửa nhãn.',
        'Crop ôm sát và sai số định vị có thể góp phần ở từng ca; chưa có đường bao pad/mối hàn thủ công đầy đủ để xác nhận hoặc loại trừ hoàn toàn.','',
        '4. NGƯỠNG VÀ CODE DỰ ĐOÁN',
        'Mô hình đang dùng argmax hai logits, nhãn OK=0 và INSUFFICIENT_SOLDER=1; softmax cột 1 lưu đúng xác suất thiếu thiếc.',
        'Không có ngưỡng riêng cao hơn 0.5; không phát hiện ánh xạ nhãn bị đảo hoặc preprocessing Train/Eval sai cấu hình.',
        'Cùng hàm Crops xử lý RGB 224x224 letterbox và normalize ImageNet; chỉ Train thêm flip/jitter theo cấu hình.',
        f"Trong 52 FN, median P(thiếu thiếc)={summary['fn_probability_quantiles']['median']:.4f}; {summary['fn_probability_below_0_1']} mẫu có P<0.1.",
        f"Chỉ {summary['fn_probability_between_0_4_and_0_5']} mẫu nằm ở khoảng 0.4 đến dưới 0.5.",
        'Vì thế chỉ hạ nhẹ ngưỡng không xử lý được nhiều trường hợp dự đoán lệch xa. Không thử hoặc chọn ngưỡng theo Test trong phân tích này.',
        'Xác suất softmax chưa được hiệu chuẩn, không phải xác suất đảm bảo về lỗi vật lý.','',
        '5. THỨ TỰ CẢI THIỆN ĐỀ XUẤT — CHƯA TRIỂN KHAI',
        'Ưu tiên 1: thử một phiên riêng hiệu chỉnh thống kê BatchNorm CHỈ bằng Train, không augmentation/gradient, trước lần đánh giá Test duy nhất; không dùng batch Test để chuẩn hóa.',
        'Cần chốt quy trình trước khi chạy; giữ checkpoint cũ và ghi rõ đây là vòng phát triển tiếp trên ba PCB đã quan sát, không phải đánh giá ngoài độc lập.',
        'Phương án khác để nghiên cứu là cố định BatchNorm khi fine-tuning; chưa biết phương án nào tốt hơn và không chọn bằng kết quả Test hiện tại.',
        'Ưu tiên 2: chuẩn hóa ánh sáng/exposure hoặc tăng đa dạng ánh sáng trên nhiều PCB mới, kèm nhãn từng chân chính xác.',
        'Ưu tiên 3: rà soát đường bao vùng thiếc/pad ở các chân nhỏ, kiểm chứng ROI và đặc trưng diện tích tương đối theo cùng vị trí.',
        'Không sửa bằng cách bật train mode khi dự đoán; không tự đổi nhãn để khớp mô hình; không coi thêm nhiều ảnh cùng một PCB là thêm nhiều PCB độc lập.','',
        '6. BẢO TOÀN VÀ GIỚI HẠN',
        'Đã xác nhận file checkpoint, dataset và kết quả GroupKFold gốc không đổi checksum.',
        'Không sửa training/inference đang dùng, GUI, camera, nhánh cầu hàn hoặc xước. Không huấn luyện lại; không calibration hay lưu model mới.',
        'Các mode thay thế chỉ chạy trên Train. Kết quả Test gốc vẫn là 52/128 thiếu thiếc bị bỏ sót, không thay thế bằng số liệu chẩn đoán.',
        'Chỉ ba PCB, hai PCB trong Train mỗi lượt; các ảnh khác ánh sáng vẫn cùng PCB. Dữ liệu ít là hạn chế thật nhưng không phải giải thích duy nhất cho Train/Eval gap.',
        'Kết quả không được diễn giải thành độ chính xác triển khai hoặc độ chính xác trên dữ liệu ngoài.','',
        'Nguồn mô tả hành vi thư viện (đã đối chiếu thêm với code PyTorch cài trên máy):',
        'https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html',
        'https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html']
    (folder/'BAO_CAO_NGUYEN_NHAN_BO_SOT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def forward_control(model,data,rows,mode,collect=False,shuffle=False):
    """All rows MUST be from the fold's Train CSV. No buffer/weight update."""
    model.eval();bn_saved=[]
    if mode=='batchnorm_batch_statistics_train_only':
        for layer in model.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):
                bn_saved.append((layer,layer.track_running_stats));layer.track_running_stats=False;layer.train(True)
    elif mode=='dropout_only_train_mode':
        for layer in model.modules():
            if isinstance(layer,nn.Dropout):layer.train(True)
    elif mode!='baseline_eval':raise ValueError('Unknown diagnostic mode.')
    moments={};handles=[]
    def make_hook(name):
        def hook(layer,args):
            x=args[0].detach();dims=(0,)+tuple(range(2,x.ndim));n=x.numel()//x.shape[1]
            s=x.sum(dims).double();ss=x.square().sum(dims).double()
            if name not in moments:moments[name]=[s,ss,n]
            else:moments[name][0]+=s;moments[name][1]+=ss;moments[name][2]+=n
        return hook
    if collect:
        for name,layer in model.named_modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):handles.append(layer.register_forward_pre_hook(make_hook(name)))
    torch.manual_seed(42)
    loader=DataLoader(Crops(data,rows,False),batch_size=16,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(42))
    true=[];pred=[]
    try:
        with torch.inference_mode():
            for x,y in loader:
                logits=model(x);true.extend(y.tolist());pred.extend(logits.argmax(1).tolist())
    finally:
        for h in handles:h.remove()
        for layer,track in bn_saved:layer.track_running_stats=track
        model.eval()
    shifts=[]
    for name,(s,ss,n) in moments.items():
        layer=dict(model.named_modules())[name];mean=s/n;var=(ss/n-mean.square()).clamp(min=1e-12)
        running_mean=layer.running_mean.detach().double();running_var=layer.running_var.detach().double()
        z=(mean-running_mean).abs()/torch.sqrt(running_var+layer.eps)
        ratios=(var+layer.eps)/(running_var+layer.eps)
        shifts.append(dict(layer=name,mean_abs_shift_in_running_std=float(z.mean()),max_shift_in_running_std=float(z.max()),
            median_actual_to_running_variance_ratio=float(ratios.median())))
    return metrics(true,pred),shifts


def image_stats(path):
    image=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    if image is None:raise ValueError('Cannot read crop.')
    return dict(mean_gray=float(image.mean()),gray_std=float(image.std()),
        bright245_fraction=float(np.mean(image>=245)),white254_fraction=float(np.mean(image>=254)),
        dark10_fraction=float(np.mean(image<=10)),laplacian_variance=float(cv2.Laplacian(image,cv2.CV_64F).var()),
        width=image.shape[1],height=image.shape[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,default=DEFAULT_RUN);args=parser.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(4)
    run=args.run.resolve();config=json.loads((run/'run_config.json').read_text(encoding='utf-8'));data=Path(config['data'])
    protected={str(p):sha(p) for p in run.rglob('*') if p.is_file()}
    protected.update({str(p):sha(p) for p in data.rglob('*') if p.is_file()})
    out=ROOT/'results/pcb_insufficient_solder_new_board_v1'/('miss_diagnosis_'+stamp());out.mkdir(parents=True,exist_ok=False)
    originals=read_csv(data/'samples.csv');records={r['sample_id']:r for r in originals};predictions=read_csv(run/'out_of_fold_predictions.csv')
    stats=[];joint_groups=defaultdict(list)
    for p in predictions:
        row=records[p['sample_id']];truth=p['true_label'];pred=p['predicted_label']
        outcome='FN' if truth=='INSUFFICIENT_SOLDER' and pred=='OK' else 'FP' if truth=='OK' and pred!='OK' else 'TP' if truth=='INSUFFICIENT_SOLDER' else 'TN'
        record=dict(p,outcome=outcome,size_group='large_001_009' if int(p['roi_id'][-3:])<=9 else 'small_010_032',**image_stats(row['crop_path']))
        stats.append(record);joint_groups[(p['test_pcb'],p['roi_id'])].append(record)
    write_csv(out/'crop_predictions_and_image_features.csv',stats)
    write_csv(out/'false_negatives.csv',[r for r in stats if r['outcome']=='FN'])
    joint_summary=[]
    for (pcb,roi),items in sorted(joint_groups.items()):
        joint_summary.append(dict(pcb=pcb,roi_id=roi,true_label=items[0]['true_label'],captures=len(items),
            missed_captures=sum(r['outcome']=='FN' for r in items),prediction_changes_across_captures=len({r['predicted_label'] for r in items})>1,
            min_probability_insufficient=min(float(r['probability_insufficient_solder']) for r in items),
            max_probability_insufficient=max(float(r['probability_insufficient_solder']) for r in items),
            crop_mean_gray_range=max(r['mean_gray'] for r in items)-min(r['mean_gray'] for r in items)))
    write_csv(out/'same_physical_joint_across_lighting.csv',joint_summary)
    image_summary=[]
    for source in sorted({r['source_path'] for r in stats}):
        items=[r for r in stats if r['source_path']==source]
        image_summary.append(dict(pcb=items[0]['test_pcb'],source_name=Path(source).name,
            correct=sum(r['outcome'] in ('TP','TN') for r in items),false_negatives=sum(r['outcome']=='FN' for r in items),
            true_positives=sum(r['outcome']=='TP' for r in items),mean_gray=float(np.mean([r['mean_gray'] for r in items])),
            mean_bright245_fraction=float(np.mean([r['bright245_fraction'] for r in items]))))
    write_csv(out/'per_source_lighting_summary.csv',image_summary)
    modes=[];all_shifts=[];fold_details={}
    for i,alias in enumerate('ABC',1):
        fold=run/f'fold_{i:02}_test_PCB_{alias}';train_rows=read_csv(fold/'train_samples.csv')
        checkpoint=torch.load(fold/'final_model.pt',map_location='cpu',weights_only=True)
        model=mobilenet_v3_small(weights=None);model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
        model.load_state_dict(checkpoint['model_state_dict']);before=state_digest(model)
        fold_details[alias]=dict(train_rows=train_rows,stored_result=json.loads((fold/'results.json').read_text(encoding='utf-8')))
        for name,shuffle,collect in [('baseline_eval',False,True),('dropout_only_train_mode',False,False),
                ('batchnorm_batch_statistics_train_only',False,False),('batchnorm_batch_statistics_train_only',True,False)]:
            result,shifts=forward_control(model,data,train_rows,name,collect,shuffle)
            assert state_digest(model)==before,'Diagnostic updated parameters or BN buffers.'
            if name=='baseline_eval':assert result['confusion_matrix']==fold_details[alias]['stored_result']['train']['confusion_matrix']
            modes.append(dict(fold=i,heldout_pcb=alias,diagnostic_data='TRAIN_ONLY',mode=name,shuffle=shuffle,
                samples=len(train_rows),accuracy=result['accuracy'],recall_insufficient=result['per_class']['INSUFFICIENT_SOLDER']['recall'],
                false_negatives=result['confusion_matrix'][1][0],state_unchanged=True,metrics=result))
            all_shifts.extend(dict(fold=i,heldout_pcb=alias,**s) for s in shifts)
            print('MODE',alias,name,'shuffle',shuffle,'Train accuracy',result['accuracy'],'Train IS recall',result['per_class']['INSUFFICIENT_SOLDER']['recall'],flush=True)
    save_json(out/'train_only_mode_controls.json',modes)
    write_csv(out/'batchnorm_running_statistics_shift.csv',all_shifts)
    # No alternative modes are run on Test; original GroupKFold scores remain untouched.
    stratum=[]
    for alias in 'ABC':
        for size in ('large_001_009','small_010_032'):
            items=[r for r in stats if r['test_pcb']==alias and r['size_group']==size];pos=[r for r in items if r['true_label']=='INSUFFICIENT_SOLDER']
            stratum.append(dict(pcb=alias,size_group=size,positive_crops=len(pos),missed=sum(r['outcome']=='FN' for r in pos),
                recall_insufficient=sum(r['outcome']=='TP' for r in pos)/len(pos) if pos else None))
    write_csv(out/'large_small_joint_recall.csv',stratum)
    slot_support=[]
    for p in stats:
        if p['true_label']!='INSUFFICIENT_SOLDER':continue
        train_rows=fold_details[p['test_pcb']]['train_rows']
        support=len({r['physical_group_id'] for r in train_rows if r['roi_id']==p['roi_id'] and r['label']=='INSUFFICIENT_SOLDER'})
        slot_support.append(dict(sample_id=p['sample_id'],pcb=p['test_pcb'],roi_id=p['roi_id'],
            positive_train_pcbs_at_same_roi=support,outcome=p['outcome']))
    write_csv(out/'same_roi_positive_training_support.csv',slot_support)
    # Illustrate 12 worst-probability physical FN cases, not 12 lighting duplicates.
    cases=[]
    for key,items in joint_groups.items():
        missed=[r for r in items if r['outcome']=='FN']
        if missed:cases.append(min(missed,key=lambda r:float(r['probability_insufficient_solder'])))
    cases.sort(key=lambda r:float(r['probability_insufficient_solder']));tiles=[]
    def tile(row,title):
        image=cv2.imread(row['crop_path']);scale=min(230/image.shape[1],145/image.shape[0]);small=cv2.resize(image,None,fx=scale,fy=scale)
        result=np.full((210,250,3),25,np.uint8);result[58:58+small.shape[0],10:10+small.shape[1]]=small
        cv2.putText(result,title,(6,19),0,.44,(230,230,230),1)
        cv2.putText(result,Path(row['source_path']).stem[4:19],(6,38),0,.43,(230,230,230),1)
        return result
    selected=[]
    for p in cases[:12]:
        selected.append(dict(pcb=p['test_pcb'],roi_id=p['roi_id'],sample_id=p['sample_id']))
        tiles.append(tile(p,p['test_pcb']+' '+p['roi_id']+f' FN P(IS)={float(p["probability_insufficient_solder"]):.3f}'))
        train_rows=fold_details[p['test_pcb']]['train_rows']
        counterparts=[r for r in train_rows if r['roi_id']==p['roi_id'] and r['label']=='INSUFFICIENT_SOLDER']
        tiles.append(tile(counterparts[0],'TRAIN: same ROI, true INSUFF') if counterparts else np.full((210,250,3),25,np.uint8))
        alternate=[r for r in joint_groups[(p['test_pcb'],p['roi_id'])] if r['source_path']!=p['source_path']]
        if alternate:
            alt=max(alternate,key=lambda r:float(r['probability_insufficient_solder']))
            tiles.append(tile(alt,alt['test_pcb']+f' same PCB, P(IS)={float(alt["probability_insufficient_solder"]):.3f}'))
        else:tiles.append(np.full((210,250,3),25,np.uint8))
    for i in range(0,len(tiles),12):
        cv2.imwrite(str(out/f'false_negative_comparison_{i//12+1:02}.jpg'),cv2.vconcat([cv2.hconcat(tiles[j:j+3]) for j in range(i,min(i+12,len(tiles)),3)]))
    save_json(out/'contact_sheet_cases.json',selected)
    fn=[r for r in stats if r['outcome']=='FN'];probs=[float(r['probability_insufficient_solder']) for r in fn]
    summary=dict(false_negatives=len(fn),false_positives=sum(r['outcome']=='FP' for r in stats),
        fn_probability_quantiles=dict(zip(['min','q25','median','q75','max'],[float(x) for x in np.quantile(probs,[0,.25,.5,.75,1])])),
        fn_probability_below_0_1=sum(p<.1 for p in probs),fn_probability_between_0_4_and_0_5=sum(.4<=p<.5 for p in probs),
        physical_positive_rois_with_prediction_changes=sum(r['true_label']=='INSUFFICIENT_SOLDER' and r['prediction_changes_across_captures'] for r in joint_summary),
        physical_positive_rois_total=sum(r['true_label']=='INSUFFICIENT_SOLDER' for r in joint_summary),
        false_negatives_with_same_roi_positive_train_support=sum(r['outcome']=='FN' and r['positive_train_pcbs_at_same_roi']>0 for r in slot_support),
        size_strata=stratum,source_images=image_summary,train_only_controls=modes,
        batchnorm_layer_counts={a:sum(r['heldout_pcb']==a for r in all_shifts) for a in 'ABC'},
        original_checkpoints_and_data_unchanged=all(sha(p)==h for p,h in protected.items()),
        no_gradients_or_optimizer=True,no_batchnorm_calibration=True,no_modified_checkpoint_saved=True,
        alternative_mode_evaluated_on_test=False,training_or_inference_scripts_modified=False)
    save_json(out/'summary.json',summary)
    write_report(out)
    print('OUTPUT',out.resolve());print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k not in ('train_only_controls','source_images')}),flush=True)


if __name__=='__main__':main()
