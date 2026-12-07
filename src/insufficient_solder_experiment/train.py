"""Independent insufficient-solder ImageNet transfer learning, no bridge imports."""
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
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
import torchvision
from torchvision import transforms
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights

from prepare_dataset import ROOT,DATA,CLASSES,SPLITS,read_csv,save_json,stamp


def metrics(targets,predictions):
    matrix=np.zeros((2,2),dtype=np.int64)
    for a,b in zip(targets,predictions):matrix[a,b]+=1
    per={}
    for i,label in enumerate(CLASSES):
        tp=int(matrix[i,i]);support=int(matrix[i].sum());predicted=int(matrix[:,i].sum())
        precision=tp/predicted if predicted else 0.;recall=tp/support if support else 0.
        per[label]=dict(precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.,support=support)
    return dict(accuracy=float(matrix.trace()/matrix.sum()),macro_f1=float(np.mean([p['f1'] for p in per.values()])),
        per_class=per,confusion_matrix=matrix.tolist(),class_order=list(CLASSES),axes='rows=true, columns=predicted')


class Crops(Dataset):
    def __init__(self,root,rows,training):
        self.root=root;self.rows=rows
        aug=[transforms.RandomHorizontalFlip(.5),transforms.ColorJitter(brightness=.15,contrast=.15)] if training else []
        self.transform=transforms.Compose(aug+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        with Image.open(self.root/row['relative_crop_path']) as image:
            im=image.convert('RGB');scale=min(224/im.width,224/im.height)
            resized=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.BILINEAR)
            canvas=Image.new('RGB',(224,224),(127,127,127));canvas.paste(resized,((224-resized.width)//2,(224-resized.height)//2))
            return self.transform(canvas),int(row['class_index'])


def epoch(model,loader,weights,optimizer=None):
    model.train(optimizer is not None);truth=[];pred=[];prob=[];num=den=0.
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            if optimizer is not None:optimizer.zero_grad(set_to_none=True)
            logits=model(x);loss_sum=nn.functional.cross_entropy(logits,y,weight=weights,reduction='sum')
            weight_sum=weights[y].sum();loss=loss_sum/weight_sum
            if optimizer is not None:loss.backward();optimizer.step()
            num+=float(loss_sum.detach());den+=float(weight_sum)
            truth.extend(y.tolist());pred.extend(logits.argmax(1).tolist());prob.extend(logits.softmax(1)[:,1].detach().tolist())
    result=metrics(truth,pred);result['loss']=num/den
    return result,dict(targets=truth,predictions=pred,probability_insufficient_solder=prob)


def plots(out,history,test):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for split in ('train','validation'):
        axes[0].plot([r['epoch'] for r in history],[r[split]['loss'] for r in history],label=split)
        axes[1].plot([r['epoch'] for r in history],[r[split]['accuracy'] for r in history],label=split)
    for axis in axes:axis.set_xlabel('Epoch');axis.legend();axis.grid(alpha=.25)
    axes[0].set_ylabel('Weighted loss');axes[1].set_ylabel('Accuracy');fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=140);plt.close(fig)
    matrix=np.array(test['confusion_matrix']);fig,ax=plt.subplots(figsize=(7,5));ax.imshow(matrix,cmap='Blues')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=18)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=list(CLASSES),yticklabels=list(CLASSES),xlabel='Predicted',ylabel='True',title='Test confusion matrix')
    fig.tight_layout();fig.savefig(out/'test_confusion_matrix.png',dpi=140);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--patience',type=int,default=8);args=p.parse_args()
    if args.epochs<1 or args.patience<1:p.error('Positive epochs and patience required.')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    data=args.data.resolve();config=json.loads((data/'dataset_config.json').read_text(encoding='utf-8'))
    if config['class_to_idx']!=CLASSES:raise ValueError('Wrong class mapping.')
    records={s:read_csv(data/config['manifests'][s]) for s in SPLITS}
    groups={s:{r['source_group'] for r in records[s]} for s in SPLITS}
    for s in SPLITS:
        if set(r['label'] for r in records[s])!=set(CLASSES):raise ValueError('STOP: missing class in '+s)
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        if groups[a]&groups[b]:raise ValueError('STOP: source-group leakage.')
    out=ROOT/'results/pcb_insufficient_solder_new_board_v1'/('mobilenet_v3_small_'+stamp());out.mkdir(parents=True,exist_ok=False)
    # Only official ImageNet weights are copied. No bridge model/checkpoint is read.
    weight_name=Path(MobileNet_V3_Small_Weights.IMAGENET1K_V1.url).name
    cache=ROOT/'results/pretrained_weights/checkpoints'/weight_name
    local=out/weight_name
    if cache.is_file():shutil.copyfile(cache,local)
    else:torch.hub.download_url_to_file(MobileNet_V3_Small_Weights.IMAGENET1K_V1.url,str(local),hash_prefix='047dcff4')
    weight_sha=hashlib.sha256(local.read_bytes()).hexdigest()
    if not weight_sha.startswith('047dcff4'):raise ValueError('ImageNet weight hash mismatch.')
    model=mobilenet_v3_small(weights=None);model.load_state_dict(torch.load(local,map_location='cpu',weights_only=True))
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    counts=Counter(int(r['class_index']) for r in records['train'])
    weights=torch.tensor([len(records['train'])/(2*counts[i]) for i in (0,1)],dtype=torch.float32)
    optimizer=torch.optim.AdamW([dict(params=model.features.parameters(),lr=1e-5),dict(params=model.classifier.parameters(),lr=1e-3)],weight_decay=1e-3)
    generator=torch.Generator().manual_seed(42)
    train=DataLoader(Crops(data,records['train'],True),batch_size=16,shuffle=True,generator=generator,num_workers=0)
    validation=DataLoader(Crops(data,records['validation'],False),batch_size=16,shuffle=False,num_workers=0)
    run_config=dict(model='mobilenet_v3_small',pretrained='ImageNet IMAGENET1K_V1',pretrained_sha256=weight_sha,
        class_to_idx=CLASSES,dataset=str(data),seed=42,device='cpu',epochs_limit=args.epochs,patience=args.patience,
        batch_size=16,feature_lr=1e-5,classifier_lr=1e-3,weight_decay=1e-3,optimizer='AdamW',class_weights=weights.tolist(),
        preprocessing=config['input'],augmentation_train_only=['HorizontalFlip(p=.5)','ColorJitter(brightness=.15,contrast=.15)'],
        checkpoint_selection='Max validation macro F1, tie-break lower validation weighted loss',
        test_policy='Only one evaluation after final checkpoint selection; argmax; no threshold tuning',
        torch=str(torch.__version__),torchvision=str(torchvision.__version__),python=sys.version,
        dataset_config=config)
    save_json(out/'run_config.json',run_config);print('RESULTS',out,flush=True)
    history=[];best=(-1.,-float('inf'));best_epoch=0;stale=0;start=time.perf_counter()
    with (out/'history.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['epoch','train_loss','train_accuracy','train_macro_f1','validation_loss','validation_accuracy','validation_macro_f1','seconds'])
        for i in range(1,args.epochs+1):
            t=time.perf_counter();tm,_=epoch(model,train,weights,optimizer);vm,_=epoch(model,validation,weights)
            history.append(dict(epoch=i,train=tm,validation=vm,seconds=time.perf_counter()-t))
            writer.writerow([i,tm['loss'],tm['accuracy'],tm['macro_f1'],vm['loss'],vm['accuracy'],vm['macro_f1'],time.perf_counter()-t]);f.flush()
            score=(vm['macro_f1'],-vm['loss'])
            if score>best:
                best=score;best_epoch=i;stale=0
                torch.save(dict(epoch=i,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                    class_to_idx=CLASSES,validation_metrics=vm,run_config=run_config),out/'best_model.tmp')
                os.replace(out/'best_model.tmp',out/'best_model.pt')
            else:stale+=1
            print(f'Epoch {i:02d}: train acc={tm["accuracy"]:.3f} loss={tm["loss"]:.4f}; validation acc={vm["accuracy"]:.3f} F1={vm["macro_f1"]:.3f}; best={best_epoch}',flush=True)
            if stale>=args.patience:print('EARLY STOPPING',flush=True);break
    save_json(out/'history.json',history)
    best_checkpoint=torch.load(out/'best_model.pt',map_location='cpu',weights_only=True);model.load_state_dict(best_checkpoint['model_state_dict'])
    clean_train,_=epoch(model,DataLoader(Crops(data,records['train'],False),batch_size=16),weights)
    # Test images are first decoded here, after model/checkpoint selection is complete.
    test,predictions=epoch(model,DataLoader(Crops(data,records['test'],False),batch_size=16),weights)
    val=best_checkpoint['validation_metrics'];matrix=test['confusion_matrix'];signs=[]
    if clean_train['accuracy']-val['accuracy']>.10:signs.append('Train accuracy exceeds validation by more than 10 percentage points: possible overfitting/domain shift.')
    if sum(r['train']['accuracy']>=.95 and r['validation']['accuracy']<=.70 for r in history)>=3:
        signs.append('At least three epochs had augmented Train accuracy >=95% while Validation stayed <=70%: overfitting/generalization warning, despite early stopping.')
    if test['accuracy']<val['accuracy']-.10:signs.append('Test accuracy is more than 10 percentage points below validation: limited generalization on held-out sources.')
    result=dict(best_epoch=best_epoch,epochs_completed=len(history),elapsed_seconds=time.perf_counter()-start,
        train=clean_train,validation=val,test=test,missed_insufficient_solder=matrix[1][0],false_alarm_on_ok=matrix[0][1],
        warnings=signs,limitations=[config['physical_identity_note'],'Only seven image sources; Test has one source per class. Results are exploratory.'],
        checkpoint=str((out/'best_model.pt').resolve()),checkpoint_sha256=hashlib.sha256((out/'best_model.pt').read_bytes()).hexdigest())
    save_json(out/'results.json',result)
    with (out/'test_predictions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','source_group','true_label','predicted_label','probability_insufficient_solder'])
        for r,y,prob in zip(records['test'],predictions['predictions'],predictions['probability_insufficient_solder']):w.writerow([r['sample_id'],r['source_group'],r['label'],list(CLASSES)[y],prob])
    with (out/'test_confusion_matrix.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['true / predicted',*CLASSES]);w.writerows([[k,*v] for k,v in zip(CLASSES,matrix)])
    save_json(out/'classification_report.json',dict(train=clean_train,validation=val,test=test))
    text=['INSUFFICIENT SOLDER - EXPERIMENT RESULTS',f'Dataset: {data}',f'Best checkpoint: {result["checkpoint"]}',f'Best epoch: {best_epoch}/{len(history)}',
        'Source-group split (not random crops):',json.dumps(config['counts'],indent=2),
        'Actual ratios: '+str(config['ratios']),'', 'Configuration:',json.dumps(run_config,ensure_ascii=False,indent=2),
        '', 'Classification results:',json.dumps(dict(train=clean_train,validation=val,test=test),indent=2),
        f'Missed INSUFFICIENT_SOLDER: {matrix[1][0]}/{sum(matrix[1])}',f'False alarm on OK: {matrix[0][1]}/{sum(matrix[0])}',
        '', 'Warnings and limitations:',*signs,*result['limitations'],
        'No original image/label changes, no repeated image quality audit, no bridge checkpoint/code/GUI changes.']
    (out/'REPORT.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    plots(out,history,test)
    print('FINAL',json.dumps(result),flush=True)


if __name__=='__main__':main()
