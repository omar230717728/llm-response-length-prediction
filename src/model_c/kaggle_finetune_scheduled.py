# CELL C06 — MODEL C SCHEDULED FINE-TUNING WITH LOSS LOGS. Fresh run only.
"""Fine-tune DistilBERT on all train rows; compare on all validation rows."""
import json
import hashlib
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA=Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet')
BACKUP=Path('/kaggle/input/datasets/omarbinh/model-b-today-backup-zip')
OUT=Path('/kaggle/working/model_c_scheduled')
OUT.mkdir(exist_ok=True)
assert torch.cuda.is_available(),'Enable a Kaggle GPU for C05'
assert (BACKUP/'model_b_history/validation_predictions.npz').exists(),'Attach backup Input'
SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(4)
device=torch.device('cuda')
print('C06_DEVICE',torch.cuda.get_device_name(0),flush=True)

main=pd.read_parquet(DATA,columns=[
    'sample_id','model_id','model_text','current_prompt','length_class','split'])
partition=main.split.to_numpy()
all_train=np.flatnonzero(partition=='train')
all_valid=np.flatnonzero(partition=='validation')
train=all_train
valid=all_valid
y=main.length_class.to_numpy(dtype=np.int64)
assert len(train)==1059139 and len(valid)==208508
print('C06_ROWS','train',len(train),'valid',len(valid),
      'train_class_counts',np.bincount(y[train],minlength=3).tolist(),
      'valid_class_counts',np.bincount(y[valid],minlength=3).tolist(),flush=True)
assert (np.bincount(y[valid],minlength=3)>100).all(), 'Validation sample has too few long examples'

MODEL='distilbert/distilbert-base-uncased'
tok=AutoTokenizer.from_pretrained(MODEL)
tok.truncation_side='left'
net=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=3).to(device)
net.gradient_checkpointing_enable()
optimizer=torch.optim.AdamW(net.parameters(),lr=2e-5,weight_decay=.01)
scaler=torch.amp.GradScaler('cuda')
batch_size=16
accumulation=4
epochs=2
steps_per_epoch=math.ceil(len(train)/batch_size/accumulation)
total_steps=steps_per_epoch*epochs
warmup_steps=max(1,int(.05*total_steps))
base_lr=2e-5

def text_for(index):
    row=main.iloc[index]
    prefix='Target model: '+str(row.model_id)+'\n'
    prompt=str(row.current_prompt or '')
    if len(tok.encode(prefix+prompt,add_special_tokens=True))>512:
        ids=tok.encode(prompt,add_special_tokens=False)
        prompt=tok.decode(ids[:245]+ids[-245:],skip_special_tokens=True)
        return prefix+prompt
    return prefix+str(row.model_text or '')

class Rows(Dataset):
    def __init__(self,indices): self.indices=indices
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        index=int(self.indices[i])
        return text_for(index),int(y[index])
def collate(batch):
    texts,labels=zip(*batch)
    encoded=tok(list(texts),padding=True,truncation=True,max_length=512,return_tensors='pt')
    encoded['labels']=torch.tensor(labels,dtype=torch.long)
    return encoded
valid_loader=DataLoader(Rows(valid),batch_size=32,shuffle=False,
                        collate_fn=collate,num_workers=0)

def evaluate():
    net.eval();parts=[];loss_sum=0.;count=0
    with torch.inference_mode():
        for batch in valid_loader:
            batch={k:v.to(device) for k,v in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                output=net(**batch)
            parts.append(output.logits.float().softmax(1).cpu().numpy())
            loss_sum+=float(output.loss.item())*len(batch['labels'])
            count+=len(batch['labels'])
    p=np.concatenate(parts)
    return p,loss_sum/count
def metrics(truth,pred):
    precision,recall,f1,_=precision_recall_fscore_support(
        truth,pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(truth,pred)),
            'macro_f1':float(f1.mean()),'class_f1':f1.tolist(),
            'precision':precision.tolist(),'recall':recall.tolist()}

with np.load(BACKUP/'model_b_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],main.sample_id.iloc[all_valid].to_numpy())
    tree=z['probabilities']
with np.load(BACKUP/'model_b_neural_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],main.sample_id.iloc[all_valid].to_numpy())
    old_neural=z['probabilities']
positions=np.searchsorted(all_valid,valid)
assert np.array_equal(all_valid[positions],valid)
baseline=.5*tree[positions]+.5*old_neural[positions]
baseline_pred=baseline[:,:2].argmax(1)
baseline_pred[baseline[:,2]>=.35]=2
baseline_metrics=metrics(y[valid],baseline_pred)
print('C06_BASELINE',json.dumps(baseline_metrics),flush=True)
del tree,old_neural

last=OUT/'last.pt'
resume_source=last
if not resume_source.exists():
    prior=list(Path('/kaggle/input').rglob('model_c_scheduled/last.pt'))
    if len(prior)==1: resume_source=prior[0]
    elif len(prior)>1: raise RuntimeError('Multiple C05 resume checkpoints found; attach only the intended one')
start_epoch=1
start_offset=0
optimizer_step=0
train_loss_sum=0.
train_loss_count=0
train_hash=hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
if resume_source.exists():
    saved=torch.load(resume_source,map_location='cpu',weights_only=False)
    assert saved['train_indices_hash']==train_hash
    net.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    scaler.load_state_dict(saved['scaler'])
    start_epoch=saved['epoch']
    start_offset=saved['next_offset']
    optimizer_step=saved['optimizer_step']
    train_loss_sum=saved['train_loss_sum']
    train_loss_count=saved['train_loss_count']
    print('C06_RESUMING','epoch',start_epoch,'next_row',start_offset,flush=True)

metrics_source=OUT/'metrics.json'
if not metrics_source.exists() and resume_source!=last:
    metrics_source=resume_source.parent/'metrics.json'
history=json.loads(metrics_source.read_text()) if metrics_source.exists() else []
best_f1=max((entry['model']['macro_f1'] for entry in history),default=-1)
for epoch in range(start_epoch,epochs+1):
    order=np.random.default_rng(SEED+epoch).permutation(train)
    training_rows=Rows(order)
    offset0=start_offset if epoch==start_epoch else 0
    if offset0==0: train_loss_sum=0.;train_loss_count=0
    net.train();optimizer.zero_grad(set_to_none=True)
    for offset in range(offset0,len(order),batch_size):
        batch_number=offset//batch_size+1
        batch=collate([training_rows[i] for i in range(offset,min(offset+batch_size,len(order)))])
        batch={k:v.to(device) for k,v in batch.items()}
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            loss=net(**batch).loss/accumulation
        train_loss_sum+=float(loss.item()*accumulation)*len(batch['labels'])
        train_loss_count+=len(batch['labels'])
        scaler.scale(loss).backward()
        if batch_number%accumulation==0 or offset+batch_size>=len(order):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            optimizer_step+=1
            lr=base_lr*min(optimizer_step/warmup_steps,max(0.,(total_steps-optimizer_step)/(total_steps-warmup_steps)))
            for group in optimizer.param_groups: group['lr']=lr
            scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
        if batch_number%1000==0:
            torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                'scaler':scaler.state_dict(),'epoch':epoch,'next_offset':offset+batch_size,
                'train_indices_hash':train_hash,'optimizer_step':optimizer_step,
                'train_loss_sum':train_loss_sum,'train_loss_count':train_loss_count},OUT/'last.tmp.pt')
            (OUT/'last.tmp.pt').replace(last)
            print('C06_CHECKPOINT','epoch',epoch,'batch',batch_number,
                  'of',math.ceil(len(order)/batch_size),flush=True)
        elif batch_number%100==0:
            print('C06_PROGRESS','epoch',epoch,'batch',batch_number,
                  'of',math.ceil(len(order)/batch_size),flush=True)
    p,validation_loss=evaluate()
    result={'epoch':epoch,'train_loss':train_loss_sum/train_loss_count,
            'validation_loss':validation_loss,'learning_rate':optimizer.param_groups[0]['lr'],
            'optimizer_steps':optimizer_step,'model':metrics(y[valid],p.argmax(1)),
            'baseline':baseline_metrics}
    history.append(result)
    if result['model']['macro_f1']>best_f1:
        best_f1=result['model']['macro_f1']
        torch.save({'model':net.state_dict(),'epoch':epoch,'metrics':result['model'],
                    'train_indices_hash':train_hash},OUT/'best.tmp.pt')
        (OUT/'best.tmp.pt').replace(OUT/'best.pt')
    np.savez_compressed(OUT/f'validation_epoch_{epoch}.npz',
        sample_ids=main.sample_id.iloc[valid].to_numpy(dtype=str),labels=y[valid],probabilities=p)
    torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                'scaler':scaler.state_dict(),'epoch':epoch+1,'next_offset':0,
                'train_indices_hash':train_hash,'optimizer_step':optimizer_step,
                'train_loss_sum':train_loss_sum,'train_loss_count':train_loss_count},OUT/'last.tmp.pt')
    (OUT/'last.tmp.pt').replace(last)
    (OUT/'metrics.json').write_text(json.dumps(history,indent=2))
    print('C06_EPOCH_COMPLETE',json.dumps(result),flush=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4),dpi=160)
ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],marker='o',label='Train')
ax.plot([r['epoch'] for r in history],[r['validation_loss'] for r in history],marker='o',label='Validation')
ax.set(xlabel='Epoch',ylabel='Cross-entropy loss',title='Model C training and validation loss')
ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'loss_curve.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4),dpi=160)
steps=np.arange(1,total_steps+1)
rates=base_lr*np.minimum(steps/warmup_steps,np.maximum(0.,(total_steps-steps)/(total_steps-warmup_steps)))
ax.plot(steps,rates)
ax.set(xlabel='Optimizer step',ylabel='Learning rate',title='Model C warmup and linear decay')
ax.grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'learning_rate.png');plt.close(fig)
print('C06_FULL_COMPLETE',json.dumps(history),flush=True)
