"""Three physical-PCB GroupKFold experiments; fixed epochs, no Test selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import sklearn
from sklearn.model_selection import GroupKFold
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights

from prepare_dataset import ROOT,DATA,CLASSES,read_csv,save_json,stamp,write_csv
from train import Crops,epoch,metrics

DEFAULT_DATA=DATA/'merged_datasets/merged_nov23_nov24_224_20261124_163420_513442_d55ad492'
EXPECTED={'A':Counter(OK=28,INSUFFICIENT_SOLDER=36),'B':Counter(OK=42,INSUFFICIENT_SOLDER=54),
          'C':Counter(OK=26,INSUFFICIENT_SOLDER=38)}
NOTICE='Đánh giá GroupKFold trên ba PCB hiện có; không phải kiểm thử độc lập trên dữ liệu bên ngoài.'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata_check(rows):
    if len(rows)!=224 or len({r['sample_id'] for r in rows})!=224:raise ValueError('Expected exactly 224 unique samples.')
    aliases=defaultdict(set);source_groups=defaultdict(set);capture_groups=defaultdict(set);source_hash_groups=defaultdict(set);joint_labels=defaultdict(set)
    for r in rows:
        if r['label'] not in CLASSES or int(r['class_index'])!=CLASSES[r['label']]:raise ValueError('Invalid label/class index.')
        group=r['physical_group_id'];alias=r['physical_group_alias']
        if not group or alias not in EXPECTED:raise ValueError('Missing or unknown physical group.')
        aliases[alias].add(group);source_groups[r['source_path']].add(group);capture_groups[r['capture_id']].add(group)
        source_hash_groups[r['source_sha256']].add(group);joint_labels[(group,r['roi_id'])].add(r['label'])
    if any(len(v)!=1 for d in (aliases,source_groups,capture_groups,source_hash_groups,joint_labels) for v in d.values()):
        raise ValueError('Physical group ambiguity or same-PCB/ROI label disagreement; stop without relabeling.')
    if set(aliases)!=set(EXPECTED) or len(set.union(*aliases.values()))!=3:raise ValueError('Need exactly three different physical PCB.')
    for alias,count in EXPECTED.items():
        if Counter(r['label'] for r in rows if r['physical_group_alias']==alias)!=count:raise ValueError('Unexpected class/group counts: '+alias)
    if len(source_groups)!=7:raise ValueError('Expected seven source images.')
    per_source=Counter(r['source_path'] for r in rows)
    if set(per_source.values())!={32}:raise ValueError('Expected 32 crops per source.')
    return {a:next(iter(ids)) for a,ids in aliases.items()}


def preflight(data):
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    if manifest['class_to_idx']!=CLASSES or manifest['sample_count']!=224:raise ValueError('Dataset manifest/class mapping mismatch.')
    rows=read_csv(data/'samples.csv');groups=metadata_check(rows)
    crop_paths=set();pixel_groups=defaultdict(set);pixel_ids=defaultdict(list)
    for r in rows:
        p=(data/r['relative_crop_path']).resolve()
        if not p.is_relative_to(data) or p!=Path(r['crop_path']).resolve():raise ValueError('Crop path outside dataset or path mismatch.')
        if p in crop_paths:raise ValueError('Duplicate crop file path.')
        crop_paths.add(p)
        if not p.is_file() or sha(p)!=r['crop_sha256']:raise ValueError('Missing/modified crop: '+str(p))
        with Image.open(p) as im:
            im.load()
            if min(im.size)<1 or im.mode not in ('L','RGB','RGBA'):raise ValueError('Unsupported image dimensions/mode.')
            a=np.asarray(im.convert('RGB'))
            pixel_hash=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
        pixel_groups[pixel_hash].add(r['physical_group_id']);pixel_ids[pixel_hash].append(r['sample_id'])
    if any(len(v)>1 for v in pixel_groups.values()):raise ValueError('Exact crop pixel duplicate across different physical PCB; stop for review.')
    # Genuine GroupKFold generates all splits. Reorder its outputs only for A/B/C presentation.
    raw=list(GroupKFold(n_splits=3,shuffle=False).split(np.arange(len(rows)),[r['label'] for r in rows],
                                                      [r['physical_group_id'] for r in rows]))
    splits={}
    for train_idx,test_idx in raw:
        train_alias={rows[i]['physical_group_alias'] for i in train_idx};test_alias={rows[i]['physical_group_alias'] for i in test_idx}
        if len(test_alias)!=1 or train_alias&test_alias:raise ValueError('Invalid GroupKFold split.')
        alias=next(iter(test_alias))
        for key in ('physical_group_id','source_path','capture_id','source_sha256','sample_id'):
            if {rows[i][key] for i in train_idx}&{rows[i][key] for i in test_idx}:raise ValueError('Fold leakage by '+key)
        splits[alias]=(train_idx,test_idx)
    if set(splits)!=set('ABC'):raise ValueError('Missing held-out PCB fold.')
    protected={str(p.resolve()):sha(p) for p in data.rglob('*') if p.is_file()}
    return rows,splits,dict(status='VALID',samples=224,class_counts=dict(Counter(r['label'] for r in rows)),
        physical_groups=groups,source_images=7,readable_crops=224,crop_checksums_match=224,
        exact_pixel_duplicate_sets_within_same_pcb=sum(len(v)>1 for v in pixel_ids.values()),
        exact_pixel_duplicates_across_pcbs=0,same_pcb_roi_label_conflicts=0,
        splitter='sklearn.model_selection.GroupKFold(n_splits=3, shuffle=False)',
        fold_presentation_order=['A','B','C'],data_integrity_hashes=protected)


def reset_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def state_digest(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():h.update(name.encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def matrix_files(out,name,m):
    with (out/(name+'_confusion_matrix.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['true / predicted',*CLASSES]);w.writerows([[k,*r] for k,r in zip(CLASSES,m['confusion_matrix'])])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=np.array(m['confusion_matrix']);fig,ax=plt.subplots(figsize=(7,5));ax.imshow(a,cmap='Blues')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(a[i,j]),ha='center',va='center',fontsize=18)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=list(CLASSES),yticklabels=list(CLASSES),xlabel='Predicted',ylabel='True',title=name+' - three-PCB GroupKFold')
    fig.tight_layout();fig.savefig(out/(name+'_confusion_matrix.png'),dpi=150);plt.close(fig)


def history_plot(out,history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['epoch'] for r in history],[r['train']['loss'] for r in history]);axes[0].set_ylabel('Train weighted loss')
    axes[1].plot([r['epoch'] for r in history],[r['train']['accuracy'] for r in history]);axes[1].set_ylabel('Train accuracy (augmentation)')
    for a in axes:a.set_xlabel('Epoch');a.grid(alpha=.25)
    fig.suptitle('Train only: held-out PCB not evaluated during fitting');fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=150);plt.close(fig)


def fit_fold(number,alias,indices,rows,data,out,weights_path,config):
    train_idx,test_idx=indices;train_rows=[rows[i] for i in train_idx];test_rows=[rows[i] for i in test_idx]
    folder=out/f'fold_{number:02}_test_PCB_{alias}';folder.mkdir()
    write_csv(folder/'train_samples.csv',train_rows);write_csv(folder/'test_samples.csv',test_rows)
    reset_seed(config['seed'])
    # Independent ImageNet initialization, including fresh optimizer and BatchNorm state.
    model=mobilenet_v3_small(weights=None);model.load_state_dict(torch.load(weights_path,map_location='cpu',weights_only=True))
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    initial_digest=state_digest(model)
    counts=Counter(r['label'] for r in train_rows)
    class_weights=torch.tensor([len(train_rows)/(2*counts[k]) for k in CLASSES],dtype=torch.float32)
    optimizer=torch.optim.AdamW([dict(params=model.features.parameters(),lr=1e-5),dict(params=model.classifier.parameters(),lr=1e-3)],weight_decay=1e-3)
    train_loader=DataLoader(Crops(data,train_rows,True),batch_size=config['batch_size'],shuffle=True,
        generator=torch.Generator().manual_seed(config['seed']),num_workers=0)
    fold_config=dict(fold=number,test_pcb=alias,train_pcbs=sorted({r['physical_group_alias'] for r in train_rows}),
        train_count=len(train_rows),test_count=len(test_rows),train_class_counts=dict(counts),
        test_class_counts=dict(Counter(r['label'] for r in test_rows)),class_weights=class_weights.tolist(),
        initial_model_state_sha256=initial_digest,checkpoint_policy='Only final fixed epoch; no early stopping or Test-based selection.',run_config=config)
    save_json(folder/'fold_config.json',fold_config)
    print(f'FOLD {number}: Train {fold_config["train_pcbs"]} ({len(train_rows)}), Test {alias} ({len(test_rows)})',flush=True)
    history=[];began=time.perf_counter()
    with (folder/'history.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['epoch','train_loss','train_accuracy','train_macro_f1','seconds'])
        for i in range(1,config['epochs']+1):
            t=time.perf_counter();tm,_=epoch(model,train_loader,class_weights,optimizer)
            history.append(dict(epoch=i,train=tm,seconds=time.perf_counter()-t));w.writerow([i,tm['loss'],tm['accuracy'],tm['macro_f1'],time.perf_counter()-t]);f.flush()
            print(f'Fold {number} epoch {i:02}/{config["epochs"]}: Train loss={tm["loss"]:.4f}, acc={tm["accuracy"]:.3f}; Test not evaluated',flush=True)
    save_json(folder/'history.json',history)
    checkpoint=folder/'final_model.pt'
    torch.save(dict(epoch=config['epochs'],model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
        class_to_idx=CLASSES,fold_config=fold_config),checkpoint)
    # Final checkpoint is saved before the held-out Test loader is instantiated.
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(saved['model_state_dict'])
    clean_train,_=epoch(model,DataLoader(Crops(data,train_rows,False),batch_size=config['batch_size'],shuffle=False),class_weights)
    test,predictions=epoch(model,DataLoader(Crops(data,test_rows,False),batch_size=config['batch_size'],shuffle=False),class_weights)
    prediction_rows=[]
    for row,p,prob in zip(test_rows,predictions['predictions'],predictions['probability_insufficient_solder']):
        prediction_rows.append(dict(fold=number,test_pcb=alias,sample_id=row['sample_id'],physical_group_id=row['physical_group_id'],
            source_path=row['source_path'],roi_id=row['roi_id'],true_label=row['label'],predicted_label=list(CLASSES)[p],
            probability_ok=1-prob,probability_insufficient_solder=prob,crop_path=row['crop_path']))
    write_csv(folder/'test_predictions.csv',prediction_rows)
    result=dict(fold=number,test_pcb=alias,train_pcbs=fold_config['train_pcbs'],train_samples=len(train_rows),test_samples=len(test_rows),
        train=clean_train,test=test,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),
        epochs_completed=len(history),test_evaluation_count=1,test_used_for_model_selection=False,
        initial_model_state_sha256=initial_digest,elapsed_seconds=time.perf_counter()-began,
        train_test_accuracy_gap=clean_train['accuracy']-test['accuracy'],
        missed_insufficient=test['confusion_matrix'][1][0],false_alarm_on_ok=test['confusion_matrix'][0][1])
    save_json(folder/'results.json',result);save_json(folder/'classification_report.json',test)
    matrix_files(folder,'test',test);history_plot(folder,history)
    print(f'FOLD {number} FINISHED: held-out PCB {alias}, acc={test["accuracy"]:.4f}, insufficient recall={test["per_class"]["INSUFFICIENT_SOLDER"]["recall"]:.4f}',flush=True)
    return result,prediction_rows


def vietnamese_report(out,config,results,pooled,averages):
    lines=['ĐÁNH GIÁ MOBILENETV3-SMALL — GROUPKFOLD TRÊN 3 PCB','',NOTICE,
        'Mỗi PCB xuất hiện trong Test đúng một lượt. Các ảnh khác ánh sáng của cùng PCB luôn giữ chung nhóm.',
        'Kết quả tổng hợp là dự đoán ngoài tập huấn luyện theo nhóm (out-of-fold), không phải dữ liệu ngoài độc lập.',
        f"Dataset: {config['data']}",f"Seed mỗi lượt: {config['seed']}; số epoch cố định: {config['epochs']}.",
        'GroupKFold(n_splits=3, shuffle=False) sinh các tập; chỉ sắp thứ tự trình bày thành Test A, B, C.',
        'ImageNet IMAGENET1K_V1, lớp cuối 2 nhãn OK=0/INSUFFICIENT_SOLDER=1. Mỗi lượt khởi tạo lại cùng trọng số ImageNet, seed và optimizer mới.',
        'RGB 224×224 giữ tỷ lệ, bilinear + letterbox 127; normalize ImageNet. Chỉ Train có HorizontalFlip 0.5 và ColorJitter brightness/contrast 0.15.',
        'AdamW, feature LR 1e-5, classifier LR 1e-3, weight decay 1e-3; weighted cross entropy chỉ tính class weights từ Train.',
        f"Batch {config['batch_size']}, CPU {config['threads']} threads. Không early stopping; không chọn checkpoint theo Test.",
        'Không chạy mô hình trên Test trong quá trình fit; chỉ đánh giá một lần sau khi lưu checkpoint epoch cuối.',
        'Không thay đổi số epoch/tham số giữa các lượt theo kết quả Test. Không chọn một lượt có Test tốt nhất làm mô hình triển khai.','']
    for r in results:
        t=r['test'];lines += [f"LƯỢT {r['fold']}: Train PCB {'+'.join(r['train_pcbs'])} ({r['train_samples']} mẫu), Test PCB {r['test_pcb']} ({r['test_samples']} mẫu)",
            f"Accuracy Train sạch: {r['train']['accuracy']:.2%}; Accuracy Test lượt này: {t['accuracy']:.2%}.",
            'Lớp                         Precision       Recall           F1     Support']
        for label,c in t['per_class'].items():lines.append(f"{label:26} {c['precision']:10.2%} {c['recall']:12.2%} {c['f1']:12.2%} {c['support']:9}")
        lines += [f"Confusion matrix (hàng thật, cột dự đoán; thứ tự OK, INSUFFICIENT_SOLDER): {t['confusion_matrix']}",
            f"Bỏ sót thiếu thiếc: {r['missed_insufficient']}; báo nhầm trên OK: {r['false_alarm_on_ok']}.",f"Checkpoint: {r['checkpoint']}",'']
    lines += ['TỔNG HỢP OUT-OF-FOLD: 224 CROP, MỖI CROP ĐƯỢC DỰ ĐOÁN ĐÚNG MỘT LẦN KHI PCB ĐƯỢC GIỮ NGOÀI TRAIN',
        f"Accuracy gộp theo crop: {pooled['accuracy']:.2%}; macro F1: {pooled['macro_f1']:.2%}.",
        'Lớp                         Precision       Recall           F1     Support']
    for label,c in pooled['per_class'].items():lines.append(f"{label:26} {c['precision']:10.2%} {c['recall']:12.2%} {c['f1']:12.2%} {c['support']:9}")
    lines += [f"Confusion matrix gộp: {pooled['confusion_matrix']}",
        f"Bỏ sót thiếu thiếc tổng cộng: {pooled['confusion_matrix'][1][0]}/128; báo nhầm OK: {pooled['confusion_matrix'][0][1]}/96.",
        f"Accuracy trung bình không trọng số theo ba PCB: {averages['accuracy_mean']:.2%} (độ lệch chuẩn mô tả {averages['accuracy_std']:.2%}).",
        f"Recall thiếu thiếc trung bình không trọng số theo PCB: {averages['insufficient_recall_mean']:.2%}.",'',
        'GIỚI HẠN VÀ OVERFITTING',
        'Khoảng cách Train sạch và Test chỉ dùng mô tả sau khi huấn luyện, không dùng điều chỉnh mô hình.',
        *[f"PCB {r['test_pcb']}: Train-Test accuracy chênh {r['train_test_accuracy_gap']:.2%}." for r in results],
        'Train cao hơn Test rõ rệt gợi ý overfitting hoặc khác biệt giữa PCB/ánh sáng, chưa đủ chứng minh nguyên nhân cụ thể.',
        'Chỉ có ba PCB vật lý. 224 crop có liên quan theo vị trí và lần chụp, không phải 224 PCB độc lập.',
        'PCB B có 96 crop, A/C mỗi PCB 64: kết quả gộp theo crop và trung bình theo PCB có trọng số khác nhau.',
        'Bộ dữ liệu/PCB đã được dùng trong các thử nghiệm trước. Dù không dùng lại checkpoint và không tối ưu theo Test trong lần này, đây vẫn không phải bộ ngoài chưa từng quan sát.',
        'Không suy ra độ chính xác tổng quát hoặc độ chính xác triển khai từ ba PCB này. Cần thêm PCB ngoài độc lập để đánh giá tiếp.',
        'Giữ nguyên dataset/nhãn/crop, checkpoint cũ, nhánh cầu hàn, xước và GUI. Chưa tích hợp mô hình.','',
        'TỆP BÀN GIAO',
        'fold_*/final_model.pt, history.csv/json, test_predictions.csv, classification_report.json, test_confusion_matrix.csv/png.',
        'out_of_fold_predictions.csv, aggregate_metrics.json, fold_summary.csv, aggregate_confusion_matrix.csv/png.',
        'preflight.json, run_config.json, completion_checks.json và source_code/ lưu cấu hình và truy vết.']
    (out/'BAO_CAO_GROUP_KFOLD.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--epochs',type=int,default=30);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--batch-size',type=int,default=16);parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.threads)<1:parser.error('Positive epochs/batch/threads required.')
    data=args.data.resolve();rows,splits,checks=preflight(data)
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    out=ROOT/'results/pcb_insufficient_solder_new_board_v1'/('group_kfold_3pcb_'+stamp());out.mkdir(parents=True,exist_ok=False)
    save_json(out/'preflight.json',checks)
    weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1;name=Path(weights.url).name
    cache=ROOT/'results/pretrained_weights/checkpoints'/name;local=out/name
    if cache.is_file():shutil.copyfile(cache,local)
    else:torch.hub.download_url_to_file(weights.url,str(local),hash_prefix='047dcff4')
    if not sha(local).startswith('047dcff4'):raise ValueError('ImageNet weight SHA mismatch.')
    config=dict(data=str(data),epochs=args.epochs,seed=args.seed,batch_size=args.batch_size,threads=args.threads,
        model='mobilenet_v3_small',pretrained=weights.name,pretrained_sha256=sha(local),pretrained_url=weights.url,
        class_to_idx=CLASSES,splitter='GroupKFold(n_splits=3, shuffle=False)',fold_order=['A','B','C'],
        checkpoint_selection='Fixed final epoch chosen before all folds; no Test-based selection.',
        optimizer='AdamW',feature_lr=1e-5,classifier_lr=1e-3,weight_decay=1e-3,train_only_class_weights=True,
        input=dict(size=[224,224],resize='bilinear keep aspect; RGB centered letterbox 127',normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225])),
        augmentation_train_only=['RandomHorizontalFlip(p=.5)','ColorJitter(brightness=.15,contrast=.15)'],
        device='cpu',deterministic_algorithms=True,python=sys.version,torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        sklearn=str(sklearn.__version__),evaluation_notice=NOTICE)
    (out/'source_code').mkdir()
    for path in [Path(__file__),Path(__file__).with_name('train.py'),Path(__file__).with_name('prepare_dataset.py')]:shutil.copyfile(path,out/'source_code'/path.name)
    save_json(out/'run_config.json',config);print('OUTPUT',out.resolve(),flush=True)
    results=[];predictions=[];began=time.perf_counter()
    for i,alias in enumerate('ABC',1):
        result,pred=fit_fold(i,alias,splits[alias],rows,data,out,local,config);results.append(result);predictions.extend(pred)
    if len(predictions)!=224 or {p['sample_id'] for p in predictions}!={r['sample_id'] for r in rows}:raise ValueError('Out-of-fold prediction coverage mismatch.')
    if len({r['initial_model_state_sha256'] for r in results})!=1:raise ValueError('Fold initializations differ despite same seed/ImageNet.')
    pooled=metrics([CLASSES[r['true_label']] for r in predictions],[CLASSES[r['predicted_label']] for r in predictions])
    summed=np.sum([r['test']['confusion_matrix'] for r in results],axis=0)
    assert pooled['confusion_matrix']==summed.tolist()
    averages=dict(accuracy_mean=float(np.mean([r['test']['accuracy'] for r in results])),
        accuracy_std=float(np.std([r['test']['accuracy'] for r in results])),
        macro_f1_mean=float(np.mean([r['test']['macro_f1'] for r in results])),
        insufficient_recall_mean=float(np.mean([r['test']['per_class']['INSUFFICIENT_SOLDER']['recall'] for r in results])))
    write_csv(out/'out_of_fold_predictions.csv',predictions)
    fold_rows=[dict(fold=r['fold'],test_pcb=r['test_pcb'],train_samples=r['train_samples'],test_samples=r['test_samples'],
        accuracy=r['test']['accuracy'],macro_f1=r['test']['macro_f1'],
        ok_precision=r['test']['per_class']['OK']['precision'],ok_recall=r['test']['per_class']['OK']['recall'],ok_f1=r['test']['per_class']['OK']['f1'],
        insufficient_precision=r['test']['per_class']['INSUFFICIENT_SOLDER']['precision'],insufficient_recall=r['test']['per_class']['INSUFFICIENT_SOLDER']['recall'],
        insufficient_f1=r['test']['per_class']['INSUFFICIENT_SOLDER']['f1'],missed_insufficient=r['missed_insufficient'],false_alarm_on_ok=r['false_alarm_on_ok'],checkpoint=r['checkpoint']) for r in results]
    write_csv(out/'fold_summary.csv',fold_rows)
    save_json(out/'aggregate_metrics.json',dict(out_of_fold=pooled,unweighted_pcb_average=averages,folds=results,
        elapsed_seconds=time.perf_counter()-began,evaluation_notice=NOTICE))
    changed=[p for p,h in checks['data_integrity_hashes'].items() if sha(p)!=h]
    if changed:raise ValueError('Dataset files changed during training: '+str(changed))
    save_json(out/'completion_checks.json',dict(input_dataset_files_unchanged=len(checks['data_integrity_hashes']),changed_inputs=changed,
        unique_out_of_fold_predictions=224,each_crop_tested_once=True,folds=3,independent_ImageNet_initialization=True,
        test_evaluations_per_fold=[r['test_evaluation_count'] for r in results],test_used_for_checkpoint_selection=False,
        fixed_epochs_per_fold=args.epochs,aggregate_confusion_equals_fold_sum=True))
    matrix_files(out,'aggregate',pooled);vietnamese_report(out,config,results,pooled,averages)
    print('AGGREGATE',json.dumps(pooled),flush=True);print('FINISHED',out.resolve(),flush=True)


if __name__=='__main__':main()
