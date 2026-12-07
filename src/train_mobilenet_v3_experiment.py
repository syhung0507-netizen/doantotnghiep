"""Standalone reproducible ImageNet transfer-learning experiment for PCB pairs."""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
import torchvision
from torchvision import transforms
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_DATA=ROOT/'datasets/pcb_pairs_v2/training/mobilenet_v3_small_20261102_202113_737505_384313e1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32
    random.seed(seed)
    np.random.seed(seed)


def make_transform(config,training):
    norm=config['input']['normalization']
    steps=[]
    if training:
        # Label-preserving transforms only; never cut out either solder joint.
        steps+=[transforms.RandomHorizontalFlip(.5),
                transforms.ColorJitter(brightness=.15,contrast=.15)]
    return transforms.Compose(steps+[transforms.ToTensor(),transforms.Normalize(norm['mean'],norm['std'])])


class PairDataset(Dataset):
    def __init__(self,root,records,transform):
        self.root=root
        self.records=records
        self.transform=transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row=self.records[index]
        with Image.open(self.root/row['prepared_path']) as image:
            if image.mode!='RGB' or image.size!=(224,224):
                raise ValueError('Prepared image must be RGB 224x224')
            tensor=self.transform(image)
        return tensor,int(row['class_index'])


def classification_metrics(targets,predictions,names=('OK','BRIDGE')):
    matrix=np.zeros((len(names),len(names)),np.int64)
    np.add.at(matrix,(np.asarray(targets,np.int64),np.asarray(predictions,np.int64)),1)
    per_class={}
    for index,name in enumerate(names):
        true_positive=int(matrix[index,index])
        actual=int(matrix[index].sum())
        predicted=int(matrix[:,index].sum())
        precision=true_positive/predicted if predicted else 0.
        recall=true_positive/actual if actual else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        per_class[name]=dict(precision=precision,recall=recall,f1=f1,support=actual)
    count=int(matrix.sum())
    return dict(accuracy=float(matrix.trace()/count) if count else 0.,
        macro_f1=float(np.mean([r['f1'] for r in per_class.values()])),
        balanced_accuracy=float(np.mean([r['recall'] for r in per_class.values()])),
        per_class=per_class,confusion_matrix=matrix.tolist(),
        confusion_matrix_axes='rows=true, columns=predicted',class_order=list(names),
        zero_division=0)


def run_epoch(model,loader,device,weights,optimizer=None):
    model.train(optimizer is not None)
    targets,predictions,probabilities=[],[],[]
    numerator=denominator=0.
    with torch.set_grad_enabled(optimizer is not None):
        for inputs,labels in loader:
            inputs,labels=inputs.to(device),labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits=model(inputs)
            loss_sum=nn.functional.cross_entropy(logits,labels,weight=weights,reduction='sum')
            weight_sum=weights[labels].sum()
            loss=loss_sum/weight_sum
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            numerator+=float(loss_sum.detach())
            denominator+=float(weight_sum.detach())
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
            probabilities.extend(logits.softmax(1)[:,1].detach().cpu().tolist())
    metrics=classification_metrics(targets,predictions)
    metrics['loss']=numerator/denominator
    return metrics,dict(targets=targets,predictions=predictions,probability_bridge=probabilities)


def save_plots(output,history,test_metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs=[row['epoch'] for row in history]
    figure,axes=plt.subplots(1,2,figsize=(11,4))
    for split in ('train','validation'):
        axes[0].plot(epochs,[r[f'{split}_loss'] for r in history],label=split)
        axes[1].plot(epochs,[r[f'{split}_accuracy'] for r in history],label=split)
    axes[0].set(title='Weighted cross entropy',xlabel='Epoch',ylabel='Loss')
    axes[1].set(title='Accuracy',xlabel='Epoch',ylabel='Accuracy',ylim=(0,1.02))
    for axis in axes:
        axis.legend();axis.grid(alpha=.25)
    figure.tight_layout();figure.savefig(output/'learning_curves.png',dpi=160);plt.close(figure)
    matrix=np.array(test_metrics['confusion_matrix'])
    figure,axis=plt.subplots(figsize=(5,4))
    axis.imshow(matrix,cmap='Blues')
    for i in range(2):
        for j in range(2):
            axis.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black',fontsize=17)
    axis.set(xticks=[0,1],yticks=[0,1],xticklabels=['OK','BRIDGE'],yticklabels=['OK','BRIDGE'],
             xlabel='Predicted',ylabel='True',title='Test confusion matrix')
    figure.tight_layout();figure.savefig(output/'test_confusion_matrix.png',dpi=160);plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--patience',type=int,default=8)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.threads,args.patience)<1 or args.workers<0:
        parser.error('Epochs, batch size, threads and patience must be positive; workers nonnegative.')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    data=args.data.resolve()
    config=json.loads((data/'training_config.json').read_text(encoding='utf-8'))
    if config['class_to_idx']!={'OK':0,'BRIDGE':1}:
        raise ValueError('Expected explicit OK=0, BRIDGE=1 class mapping.')
    records={split:read_csv(data/path) for split,path in config['manifests'].items()}
    groups={split:{r['source_group'] for r in rows} for split,rows in records.items()}
    if any(groups[a]&groups[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Source-image leakage between splits.')
    protected={p:sha(p) for p in data.rglob('*') if p.is_file()}
    dataset_summary=json.loads((data/'dataset_summary.json').read_text(encoding='utf-8'))
    for entry in dataset_summary['source_labels']:
        path=ROOT/entry['path']
        protected[path]=sha(path)
    for rows in records.values():
        for row in rows:
            if row['label'] not in ('OK','BRIDGE') or int(row['class_index'])!=config['class_to_idx'][row['label']]:
                raise ValueError('Unexpected or uncertain class in manifest')
            prepared=data/row['prepared_path']
            if sha(prepared)!=row['prepared_sha256']:
                raise ValueError(f'Prepared image checksum mismatch: {prepared}')
            original=ROOT/row['source_crop_path']
            if sha(original)!=row['source_sha256']:
                raise ValueError(f'Original crop checksum mismatch: {original}')
            protected[original]=row['source_sha256']
    now=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh'))
    output=ROOT/'results'/f'mobilenet_v3_small_{now:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
    output.mkdir(parents=True,exist_ok=False)
    torch.hub.set_dir(str(ROOT/'results/pretrained_weights'))
    pretrained=MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model=mobilenet_v3_small(weights=pretrained)
    features_in=model.classifier[-1].in_features
    model.classifier[-1]=nn.Linear(features_in,2)
    model.to(device)
    counts=Counter(int(r['class_index']) for r in records['train'])
    if any(counts[i]==0 for i in (0,1)):
        raise ValueError('Train needs both classes')
    weights=torch.tensor([len(records['train'])/(2*counts[i]) for i in (0,1)],dtype=torch.float32,device=device)
    optimizer=torch.optim.AdamW([
        dict(params=model.features.parameters(),lr=1e-5),
        dict(params=model.classifier.parameters(),lr=1e-3)],weight_decay=1e-3)
    generator=torch.Generator().manual_seed(args.seed)
    datasets={split:PairDataset(data,rows,make_transform(config,split=='train')) for split,rows in records.items()}
    loaders={split:DataLoader(dataset,batch_size=args.batch_size,shuffle=split=='train',
        generator=generator if split=='train' else torch.Generator().manual_seed(args.seed),
        num_workers=args.workers,worker_init_fn=seed_worker) for split,dataset in datasets.items()}
    environment=dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),numpy=np.__version__,device=str(device),
        seed=args.seed,deterministic_algorithms=True,torch_threads=args.threads)
    run_config=dict(data=str(data),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        class_to_idx=config['class_to_idx'],class_weights=weights.cpu().tolist(),
        split_class_counts={split:dict(Counter(r['label'] for r in rows)) for split,rows in records.items()},
        model='mobilenet_v3_small',pretrained_weights=pretrained.name,pretrained_url=pretrained.url,
        optimizer='AdamW',feature_lr=1e-5,classifier_lr=1e-3,weight_decay=1e-3,
        training='full fine-tuning including batch norm; no frozen parameters',
        augmentation_train_only=['RandomHorizontalFlip(p=.5)','ColorJitter(brightness=.15,contrast=.15)'],
        validation_test_augmentation=[],normalization=config['input']['normalization'],
        checkpoint_selection='maximize validation macro F1, break ties with lower validation weighted loss',
        test_policy='one evaluation after selecting checkpoint; argmax with no test threshold tuning',
        environment=environment)
    write_json(output/'run_config.json',run_config)
    write_json(output/'dataset_provenance.json',dict(dataset_config=config,source_groups={k:sorted(v) for k,v in groups.items()},
        protected_files=[dict(path=str(p),sha256=h) for p,h in protected.items()]))
    print('OUTPUT:',output,flush=True)
    print('CLASS_WEIGHTS:',weights.cpu().tolist(),'DEVICE:',device,flush=True)
    history=[];best_score=(-1.,-float('inf'));best_epoch=0;stale=0
    start=time.perf_counter()
    fields=['epoch','train_loss','train_accuracy','train_macro_f1','validation_loss','validation_accuracy','validation_macro_f1','seconds']
    with (output/'history.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for epoch in range(1,args.epochs+1):
            epoch_start=time.perf_counter()
            train,_=run_epoch(model,loaders['train'],device,weights,optimizer)
            validation,_=run_epoch(model,loaders['validation'],device,weights)
            row=dict(epoch=epoch,train_loss=train['loss'],train_accuracy=train['accuracy'],train_macro_f1=train['macro_f1'],
                validation_loss=validation['loss'],validation_accuracy=validation['accuracy'],
                validation_macro_f1=validation['macro_f1'],seconds=time.perf_counter()-epoch_start)
            history.append(row);writer.writerow(row);stream.flush()
            score=(validation['macro_f1'],-validation['loss'])
            if score>best_score:
                best_score=score;best_epoch=epoch;stale=0
                checkpoint=dict(epoch=epoch,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                    class_to_idx=config['class_to_idx'],normalization=config['input']['normalization'],
                    validation_metrics=validation,run_config=run_config)
                temp=output/'best_model.tmp'
                torch.save(checkpoint,temp);os.replace(temp,output/'best_model.pt')
            else:
                stale+=1
            print(f'Epoch {epoch:02}/{args.epochs} | train loss {train["loss"]:.4f} acc {train["accuracy"]:.3f} | '
                  f'val loss {validation["loss"]:.4f} acc {validation["accuracy"]:.3f} macroF1 {validation["macro_f1"]:.3f} | best {best_epoch}',flush=True)
            if stale>=args.patience:
                print('EARLY_STOPPING: validation selection did not improve.',flush=True)
                break
    checkpoint=torch.load(output/'best_model.pt',map_location=device,weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    clean_train_loader=DataLoader(PairDataset(data,records['train'],make_transform(config,False)),batch_size=args.batch_size,shuffle=False,num_workers=0)
    clean_train,_=run_epoch(model,clean_train_loader,device,weights)
    # Validation metrics are already in the selected checkpoint; Test has not been used.
    validation=checkpoint['validation_metrics']
    test,predictions=run_epoch(model,loaders['test'],device,weights)
    with (output/'test_predictions.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['sample_id','source_group','roi_id','true_label','predicted_label','probability_bridge'])
        for row,predicted,probability in zip(records['test'],predictions['predictions'],predictions['probability_bridge']):
            writer.writerow([row['sample_id'],row['source_group'],row['roi_id'],row['label'],('OK','BRIDGE')[predicted],probability])
    with (output/'test_confusion_matrix.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['true / predicted','OK','BRIDGE'])
        for label,values in zip(('OK','BRIDGE'),test['confusion_matrix']):
            writer.writerow([label,*values])
    signs=[]
    accuracy_gap=clean_train['accuracy']-validation['accuracy']
    f1_gap=clean_train['macro_f1']-validation['macro_f1']
    if accuracy_gap>.10 or f1_gap>.10:
        signs.append('Clean Train exceeds Validation by >10 percentage points in accuracy or macro F1.')
    best_loss=min(history,key=lambda r:r['validation_loss'])
    if (history[-1]['validation_loss']>best_loss['validation_loss']*1.25 and
        history[-1]['train_loss']<best_loss['train_loss'] and len(history)-best_loss['epoch']>=3):
        signs.append('Validation loss rose >25% above its minimum while training loss continued falling for at least three epochs.')
    warnings=[
        f'BRIDGE counts: Train={counts[1]}, Validation={sum(r["label"]=="BRIDGE" for r in records["validation"])}, '
        f'Test={sum(r["label"]=="BRIDGE" for r in records["test"])}; small held-out support makes estimates sensitive to individual examples.',
        'Source-photo groups are disjoint, but physical PCB and physical bridge independence was not verified; repeated views of the same defect can inflate performance.',
        'Seeded deterministic execution improves reproducibility on this recorded environment; bitwise results across PyTorch versions/devices are not guaranteed.',
        'Accuracy alone is misleading with this imbalance; compare BRIDGE recall/F1 and the majority-OK baseline.',
    ]
    integrity=all(sha(path)==checksum for path,checksum in protected.items())
    if not integrity:
        raise RuntimeError('An input changed during training; inspect provenance before using results.')
    result=dict(best_epoch=best_epoch,epochs_completed=len(history),elapsed_seconds=time.perf_counter()-start,
        class_to_idx=config['class_to_idx'],best_clean_train=clean_train,best_validation=validation,test=test,
        majority_OK_test_accuracy=sum(r['label']=='OK' for r in records['test'])/len(records['test']),
        overfitting=dict(signs_detected=bool(signs),signs=signs,clean_train_validation_accuracy_gap=accuracy_gap,
                        clean_train_validation_macro_f1_gap=f1_gap,
                        note='Heuristic signs only; absence of a gap does not establish generalization.'),
        warnings=warnings,input_integrity_unchanged=integrity,model_sha256=sha(output/'best_model.pt'))
    write_json(output/'history.json',history);write_json(output/'metrics.json',result)
    save_plots(output,history,test)
    lines=['# MobileNetV3-Small PCB: thử nghiệm huấn luyện','',
        f'Best epoch: {best_epoch}; completed: {len(history)}; seed: {args.seed}; device: {device}.','',
        'ImageNet pretrained; classifier 2 outputs (OK=0, BRIDGE=1). Full fine-tuning, AdamW, weighted CrossEntropy. '
        'Weights calculated only from Train: '+str(weights.cpu().tolist())+'.','',
        'Train only: horizontal flip + mild brightness/contrast jitter. Validation/Test: only tensor conversion and normalization; '
        'no extra resize, center crop or augmentation.','',
        'Best checkpoint selected using Validation macro F1 then weighted loss. Test evaluated once, no threshold tuning.','',
        '| Test class | Precision | Recall | F1 | Support |','|---|---:|---:|---:|---:|']
    for label,row in test['per_class'].items():
        lines.append(f'| {label} | {row["precision"]:.4f} | {row["recall"]:.4f} | {row["f1"]:.4f} | {row["support"]} |')
    lines+=['',f'Test accuracy: {test["accuracy"]:.4f}; macro F1: {test["macro_f1"]:.4f}; '
        f'majority-OK baseline accuracy: {result["majority_OK_test_accuracy"]:.4f}.','',
        'Confusion matrix (rows true, columns predicted; OK, BRIDGE):','',
        '```text',str(test['confusion_matrix'][0]),str(test['confusion_matrix'][1]),'```','',
        '## Overfitting và giới hạn','',
        f'Best-model clean Train accuracy={clean_train["accuracy"]:.4f}, macro F1={clean_train["macro_f1"]:.4f}; '
        f'Validation accuracy={validation["accuracy"]:.4f}, macro F1={validation["macro_f1"]:.4f}.','']
    lines+=signs if signs else ['Không thấy dấu hiệu mạnh theo hai tiêu chí khoảng cách/loss đang dùng; điều này không chứng minh mô hình không overfit.']
    lines+=['',*warnings,'','## Files','',
        '- `best_model.pt`: state_dict tốt nhất, optimizer và metadata.','- `history.csv`, `history.json`, `learning_curves.png`: lịch sử.',
        '- `metrics.json`, `test_confusion_matrix.csv`, `test_confusion_matrix.png`, `test_predictions.csv`: đánh giá.',
        '- `run_config.json`, `dataset_provenance.json`: cấu hình, môi trường và checksum đầu vào.','',
        'Đã kiểm tra ảnh/nhãn đầu vào không thay đổi. Không import hoặc sửa camera/PyQt. Mô hình chưa được tích hợp chương trình chính.','',
        'Trọng số: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html','']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('FINAL:',json.dumps(dict(output=str(output),best_epoch=best_epoch,test=test,overfitting=result['overfitting']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
