"""Exploratory ImageNet transfer learning on 96 crops from two physical PCB."""
import argparse
import csv
import hashlib
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights

from prepare_dataset import ROOT,CLASSES,read_csv,save_json,stamp
from prepare_96_dataset import prepare
from train import Crops,epoch


def plots(out,history,validation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for split in ('train','validation'):
        axes[0].plot([r['epoch'] for r in history],[r[split]['loss'] for r in history],label=split)
        axes[1].plot([r['epoch'] for r in history],[r[split]['accuracy'] for r in history],label=split)
    for axis in axes:axis.set_xlabel('Epoch');axis.legend();axis.grid(alpha=.25)
    axes[0].set_ylabel('Weighted loss');axes[1].set_ylabel('Accuracy');fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    matrix=np.array(validation['confusion_matrix']);fig,ax=plt.subplots(figsize=(7,5));ax.imshow(matrix,cmap='Blues')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=18)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=list(CLASSES),yticklabels=list(CLASSES),
        xlabel='Predicted',ylabel='True',title='Validation ONLY - used for checkpoint selection')
    fig.tight_layout();fig.savefig(out/'validation_confusion_matrix.png',dpi=150);plt.close(fig)


def report(out,result,config):
    lines=['HUẤN LUYỆN THỬ NGHIỆM RIÊNG 96 CROP THIẾU THIẾC','',
        'KHÔNG CÓ TEST ĐỘC LẬP. Validation được dùng chọn checkpoint, không phải kết quả Test cuối cùng.',
        'Không tuyên bố độ chính xác tổng quát trên các PCB khác.',
        f"Dataset: {config['dataset']}",f"Checkpoint: {result['checkpoint']}",
        f"Best epoch: {result['best_epoch']}; epochs đã chạy: {result['epochs_completed']}",'',
        'Dữ liệu: chỉ 96 crop mới, không dùng 224 mẫu cũ hoặc checkpoint cầu hàn.',
        'Train: PCB nhóm B, 64 mẫu = 28 OK + 36 INSUFFICIENT_SOLDER, từ hai ảnh cùng PCB.',
        'Validation: PCB nhóm A, 32 mẫu = 14 OK + 18 INSUFFICIENT_SOLDER, từ một ảnh.',
        'Ảnh PCB_20261123_152225_418322.bmp bị bỏ qua, không có crop trong dataset này.','',
        'Cấu hình:',
        'MobileNetV3-Small ImageNet IMAGENET1K_V1; OK=0, INSUFFICIENT_SOLDER=1; full fine-tuning.',
        'RGB 224x224 giữ tỷ lệ, bilinear + letterbox (127,127,127), normalize ImageNet.',
        'Chỉ Train augmentation: HorizontalFlip 0.5, ColorJitter brightness/contrast 0.15.',
        'AdamW: feature LR 1e-5, classifier LR 1e-3, weight decay 1e-3; batch 16; seed 42; CPU 4 threads.',
        'Weighted cross entropy tính weights chỉ từ Train: '+str(config['class_weights']),
        'Tối đa 30 epoch, early stopping patience 8; chọn theo Validation macro F1, hòa thì chọn weighted loss thấp hơn.','',
        'Kết quả tại checkpoint được chọn:']
    for split in ('train','validation'):
        m=result[split];lines += [f"{split}: Accuracy {m['accuracy']:.2%}; loss {m['loss']:.6f}",
            'Lớp                       Precision       Recall           F1      Support']
        for label,c in m['per_class'].items():lines.append(f"{label:25} {c['precision']:10.2%} {c['recall']:12.2%} {c['f1']:12.2%} {c['support']:10}")
    lines += ['', 'Confusion matrix Validation (hàng thật, cột dự đoán; OK, INSUFFICIENT_SOLDER):',
        str(result['validation']['confusion_matrix']),
        f"Bỏ sót thiếu thiếc trên Validation: {result['validation_missed_insufficient']}/18.",
        f"Báo nhầm thiếu thiếc trên Validation: {result['validation_false_alarm_on_ok']}/14.",'',
        'Theo dõi overfitting:',*result['overfitting_notes'],
        'Train báo cáo cuối là đánh giá không augmentation của checkpoint tốt nhất; history là accuracy trên batch augmentation trong quá trình học.','',
        'Hạn chế:',
        'Chỉ hai PCB vật lý: Train một PCB, Validation một PCB. Crop trên cùng PCB không phải các PCB độc lập.',
        'Validation đã được dùng để chọn epoch, nên kết quả mang thiên lệch lựa chọn. Không được gọi là Test hay độ chính xác triển khai.',
        'Cần thêm PCB độc lập trước khi đánh giá tổng quát. Không chỉnh threshold hoặc thay nhãn theo kết quả.',
        'Giữ nguyên ảnh/nhãn gốc, dữ liệu/checkpoint cũ, nhánh cầu hàn và GUI. Chưa tích hợp mô hình.']
    (out/'BAO_CAO_KET_QUA.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path)
    args=parser.parse_args();data=(args.data if args.data else prepare()).resolve()
    import json
    dataset=json.loads((data/'dataset_config.json').read_text(encoding='utf-8'))
    if dataset.get('experiment')!='only96_two_physical_pcbs_no_test' or dataset['class_to_idx']!=CLASSES:raise ValueError('Unexpected dataset experiment/mapping.')
    if set(dataset['manifests'])!={'train','validation'}:raise ValueError('This experiment must not contain a Test split.')
    records={s:read_csv(data/path) for s,path in dataset['manifests'].items()}
    expected={'train':Counter(OK=28,INSUFFICIENT_SOLDER=36),'validation':Counter(OK=14,INSUFFICIENT_SOLDER=18)}
    for s,items in records.items():
        if Counter(r['label'] for r in items)!=expected[s]:raise ValueError('Unexpected count in '+s)
    for key in ('physical_group_id','source_path','sample_id'):
        if {r[key] for r in records['train']}&{r[key] for r in records['validation']}:raise ValueError('Leakage: '+key)
    if not all(r['physical_group_id'].endswith('__GROUP_B') for r in records['train']):raise ValueError('Train must be GROUP_B.')
    if not all(r['physical_group_id'].endswith('__GROUP_A') for r in records['validation']):raise ValueError('Validation must be GROUP_A.')
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out=ROOT/'results/pcb_insufficient_solder_new_board_v1'/('mobilenet_v3_small_only96_'+stamp());out.mkdir(parents=True,exist_ok=False)
    official=MobileNet_V3_Small_Weights.IMAGENET1K_V1;name=Path(official.url).name
    cache=ROOT/'results/pretrained_weights/checkpoints'/name;local=out/name
    if cache.exists():shutil.copyfile(cache,local)
    else:torch.hub.download_url_to_file(official.url,str(local),hash_prefix='047dcff4')
    digest=hashlib.sha256(local.read_bytes()).hexdigest()
    if not digest.startswith('047dcff4'):raise ValueError('Official ImageNet weight SHA mismatch.')
    model=mobilenet_v3_small(weights=None);model.load_state_dict(torch.load(local,map_location='cpu',weights_only=True))
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    weights=torch.tensor([64/(2*expected['train'][label]) for label in CLASSES],dtype=torch.float32)
    optimizer=torch.optim.AdamW([dict(params=model.features.parameters(),lr=1e-5),dict(params=model.classifier.parameters(),lr=1e-3)],weight_decay=1e-3)
    loaders={s:DataLoader(Crops(data,items,s=='train'),batch_size=16,shuffle=s=='train',num_workers=0,
        generator=torch.Generator().manual_seed(42)) for s,items in records.items()}
    config=dict(experiment='only96_two_physical_pcbs_no_test',dataset=str(data),dataset_config=dataset,
        class_to_idx=CLASSES,model='mobilenet_v3_small',pretrained_weights=official.name,pretrained_sha256=digest,
        pretrained_url=official.url,seed=42,device='cpu',epochs_limit=30,early_stopping_patience=8,batch_size=16,
        optimizer='AdamW',feature_lr=1e-5,classifier_lr=1e-3,weight_decay=1e-3,class_weights=weights.tolist(),
        preprocessing=dataset['input'],augmentation_train_only=['HorizontalFlip(p=.5)','ColorJitter(brightness=.15,contrast=.15)'],
        validation_augmentation=[],checkpoint_selection='Maximize Validation macro F1; break ties with lower weighted loss.',
        independent_test_available=False,test_evaluated=False,old_224_samples_used=False,
        torch=str(torch.__version__),torchvision=str(torchvision.__version__),python=sys.version,
        source_code_sha256={str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    save_json(out/'run_config.json',config);print('RESULTS',out.resolve(),flush=True)
    history=[];best=(-1.,-float('inf'));best_epoch=0;stale=0;start=time.perf_counter()
    with (out/'history.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['epoch','train_loss','train_accuracy','train_macro_f1','validation_loss','validation_accuracy','validation_macro_f1','seconds'])
        for i in range(1,31):
            began=time.perf_counter();tm,_=epoch(model,loaders['train'],weights,optimizer);vm,vpred=epoch(model,loaders['validation'],weights)
            history.append(dict(epoch=i,train=tm,validation=vm,seconds=time.perf_counter()-began))
            writer.writerow([i,tm['loss'],tm['accuracy'],tm['macro_f1'],vm['loss'],vm['accuracy'],vm['macro_f1'],time.perf_counter()-began]);f.flush()
            score=(vm['macro_f1'],-vm['loss'])
            if score>best:
                best=score;best_epoch=i;stale=0
                torch.save(dict(epoch=i,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                    class_to_idx=CLASSES,validation_metrics=vm,validation_predictions=vpred,run_config=config),out/'best_model.tmp')
                os.replace(out/'best_model.tmp',out/'best_model.pt')
            else:stale+=1
            print(f'Epoch {i:02}: Train acc={tm["accuracy"]:.3f} loss={tm["loss"]:.4f}; Validation acc={vm["accuracy"]:.3f} F1={vm["macro_f1"]:.3f}; best={best_epoch}',flush=True)
            if stale>=8:print('EARLY STOPPING',flush=True);break
    save_json(out/'history.json',history)
    best_ckpt=torch.load(out/'best_model.pt',map_location='cpu',weights_only=True);model.load_state_dict(best_ckpt['model_state_dict'])
    clean_train,_=epoch(model,DataLoader(Crops(data,records['train'],False),batch_size=16),weights)
    validation=best_ckpt['validation_metrics'];predictions=best_ckpt['validation_predictions'];notes=[]
    gap=clean_train['accuracy']-validation['accuracy']
    divergence=sum(r['train']['accuracy']-r['validation']['accuracy']>.10 for r in history)
    if gap>.10:notes.append(f'Train sạch cao hơn Validation {gap:.2%} tại checkpoint tốt nhất: dấu hiệu overfitting/domain shift.')
    if divergence>=3:notes.append(f'Có {divergence} epoch accuracy Train augmentation cao hơn Validation trên 10 điểm phần trăm: dấu hiệu overfitting.')
    if not notes:notes.append('Chưa thấy khoảng cách accuracy lớn theo tiêu chí theo dõi trong phiên này; không đủ để loại trừ overfitting vì chỉ một PCB Validation.')
    result=dict(best_epoch=best_epoch,epochs_completed=len(history),elapsed_seconds=time.perf_counter()-start,
        train=clean_train,validation=validation,test=None,independent_test_available=False,
        validation_used_for_checkpoint_selection=True,claim_of_generalization=False,
        validation_missed_insufficient=validation['confusion_matrix'][1][0],validation_false_alarm_on_ok=validation['confusion_matrix'][0][1],
        train_validation_accuracy_gap=gap,overfitting_notes=notes,
        checkpoint=str((out/'best_model.pt').resolve()),checkpoint_sha256=hashlib.sha256((out/'best_model.pt').read_bytes()).hexdigest())
    save_json(out/'results.json',result);save_json(out/'validation_classification_report.json',validation)
    with (out/'validation_confusion_matrix.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['true / predicted',*CLASSES]);writer.writerows([[label,*row] for label,row in zip(CLASSES,validation['confusion_matrix'])])
    with (out/'validation_predictions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['sample_id','physical_group_id','true_label','predicted_label','probability_insufficient_solder'])
        for r,p,prob in zip(records['validation'],predictions['predictions'],predictions['probability_insufficient_solder']):
            writer.writerow([r['sample_id'],r['physical_group_id'],r['label'],list(CLASSES)[p],prob])
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in dataset['source_csv_sha256'].items())
    save_json(out/'preservation_check.json',dict(original_source_metadata_unchanged=True,source_files=dataset['source_csv_sha256'],test_evaluated=False))
    plots(out,history,validation);report(out,result,config)
    print('FINAL',json.dumps(result,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
