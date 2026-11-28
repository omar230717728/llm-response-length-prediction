# CELL C05 — MODEL C FULL-DATA FINE-TUNING. Attach examples.parquet and last.pt, then run with GPU.
"""Fine-tune DistilBERT on all train rows; compare on all validation rows."""
import json
import hashlib
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, balanced_accuracy_score,
                             average_precision_score)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

data_candidates=list(Path('/kaggle/input/datasets/samfrenko/filess').rglob('examples.parquet'))
assert len(data_candidates)==1,f'Attach one original examples.parquet; found {data_candidates}'
DATA=data_candidates[0]
OUT=Path('/kaggle/working/model_c_finetune')
OUT.mkdir(exist_ok=True)
assert torch.cuda.is_available(),'Enable a Kaggle GPU for C05'
SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(4)
device=torch.device('cuda')
print('C05_DEVICE',torch.cuda.get_device_name(0),flush=True)

main=pd.read_parquet(DATA,columns=[
    'sample_id','model_id','model_text','current_prompt','length_class','split'])
partition=main.split.to_numpy()
all_train=np.flatnonzero(partition=='train')
all_valid=np.flatnonzero(partition=='validation')
train=all_train
valid=all_valid
y=main.length_class.to_numpy(dtype=np.int64)
assert len(train)==1059139 and len(valid)==208508
print('C05_ROWS','train',len(train),'valid',len(valid),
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
    net.eval();parts=[]
    with torch.inference_mode():
        for batch in valid_loader:
            batch={k:v.to(device) for k,v in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                logits=net(**batch).logits
            parts.append(logits.float().softmax(1).cpu().numpy())
    p=np.concatenate(parts)
    return p
def metrics(truth,pred):
    precision,recall,f1,support=precision_recall_fscore_support(
        truth,pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(truth,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(truth,pred)),
            'macro_f1':float(f1.mean()),
            'weighted_f1':float(np.average(f1,weights=support)),
            'macro_precision':float(precision.mean()),
            'macro_recall':float(recall.mean()),
            'class_f1':f1.tolist(),'class_support':support.tolist(),
            'precision':precision.tolist(),'recall':recall.tolist(),
            'confusion_matrix':confusion_matrix(truth,pred,labels=[0,1,2]).tolist()}

# Fixed 10k-row probes make train/validation classification loss comparable.
probe_rng=np.random.default_rng(SEED+900)
train_probe=np.sort(probe_rng.choice(train,10000,replace=False))
valid_probe_positions=np.sort(probe_rng.choice(len(valid),10000,replace=False))
def train_probe_loss():
    net.eval();total=0.0;count=0
    loader=DataLoader(Rows(train_probe),batch_size=32,shuffle=False,
                      collate_fn=collate,num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                logits=net(**batch).logits.float()
            value=torch.nn.functional.cross_entropy(logits,batch['labels'],reduction='sum')
            total+=float(value.item());count+=len(batch['labels'])
    return total/count

baseline_metrics={
    'accuracy':0.822189076678113,
    'macro_f1':0.6378948659967983,
    'class_f1':[0.8799666574048347,0.6739863969613992,0.3597315436241611],
    'class_support':[148605,59047,856],
    'source':'Previously computed fixed Model B ensemble on full validation'
}
print('C05_BASELINE',json.dumps(baseline_metrics),flush=True)

last=OUT/'last.pt'
resume_source=last
if not resume_source.exists():
    checkpoint_candidates=[p for p in Path('/kaggle/input').rglob('last.pt') if p.stat().st_size>500_000_000]
    assert len(checkpoint_candidates)==1,f'Attach one C05 last.pt checkpoint; found {checkpoint_candidates}'
    resume_source=checkpoint_candidates[0]
print('C05_CHECKPOINT_SOURCE',str(resume_source) if resume_source.exists() else 'none',flush=True)
assert resume_source.exists(),'C05 resume checkpoint missing; stopping before new training starts'
start_epoch=1
start_offset=0
train_hash=hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
if resume_source.exists():
    saved=torch.load(resume_source,map_location='cpu',weights_only=False)
    assert saved['train_indices_hash']==train_hash
    net.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    scaler.load_state_dict(saved['scaler'])
    start_epoch=saved['epoch']
    start_offset=saved['next_offset']
    print('C05_RESUMING','epoch',start_epoch,'next_row',start_offset,flush=True)

metrics_source=OUT/'metrics.json'
if not metrics_source.exists() and resume_source!=last:
    metrics_source=resume_source.parent/'metrics.json'
history=json.loads(metrics_source.read_text()) if metrics_source.exists() else []
best_f1=max((entry['model']['macro_f1'] for entry in history),default=-1)
def save_graphs(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs=[item['epoch'] for item in rows]
    fig,axes=plt.subplots(2,2,figsize=(10,7),dpi=150)
    axes[0,0].plot(epochs,[item['train_loss_10k_probe'] for item in rows],marker='o',label='Train')
    axes[0,0].plot(epochs,[item['validation_loss_10k_probe'] for item in rows],marker='o',label='Validation')
    axes[0,0].set_title('Cross-entropy on fixed 10k-row probes');axes[0,0].legend()
    axes[0,1].plot(epochs,[item['model']['macro_f1'] for item in rows],marker='o',label='Model C')
    axes[0,1].axhline(baseline_metrics['macro_f1'],color='gray',linestyle='--',label='Model B')
    axes[0,1].set_title('Full-validation macro F1');axes[0,1].legend()
    axes[1,0].plot(epochs,[item['model']['accuracy'] for item in rows],marker='o')
    axes[1,0].set_title('Full-validation accuracy')
    axes[1,1].plot(epochs,[item['learning_rate'] for item in rows],marker='o')
    axes[1,1].set_title('Learning rate')
    for ax in axes.flat: ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'training_curves.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),dpi=150)
    for i,name in enumerate(('Short','Medium','Long')):
        ax.plot(epochs,[item['model']['class_f1'][i] for item in rows],marker='o',label=name)
    ax.set(xlabel='Epoch',ylabel='F1',title='Model C validation F1 by class')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(OUT/'class_f1_curves.png');plt.close(fig)
for epoch in range(start_epoch,epochs+1):
    order=np.random.default_rng(SEED+epoch).permutation(train)
    training_rows=Rows(order)
    offset0=start_offset if epoch==start_epoch else 0
    net.train();optimizer.zero_grad(set_to_none=True)
    for offset in range(offset0,len(order),batch_size):
        batch_number=offset//batch_size+1
        batch=collate([training_rows[i] for i in range(offset,min(offset+batch_size,len(order)))])
        batch={k:v.to(device) for k,v in batch.items()}
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            loss=net(**batch).loss/accumulation
        scaler.scale(loss).backward()
        if batch_number%accumulation==0 or offset+batch_size>=len(order):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
        if batch_number%1000==0:
            torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                'scaler':scaler.state_dict(),'epoch':epoch,'next_offset':offset+batch_size,
                'train_indices_hash':train_hash},OUT/'last.tmp.pt')
            (OUT/'last.tmp.pt').replace(last)
            print('C05_CHECKPOINT','epoch',epoch,'batch',batch_number,
                  'of',math.ceil(len(order)/batch_size),flush=True)
        elif batch_number%100==0:
            print('C05_PROGRESS','epoch',epoch,'batch',batch_number,
                  'of',math.ceil(len(order)/batch_size),flush=True)
    p=evaluate()
    result={'epoch':epoch,'model':metrics(y[valid],p.argmax(1)),
            'baseline':baseline_metrics,
            'train_loss_10k_probe':train_probe_loss(),
            'validation_loss_10k_probe':float(-np.log(np.clip(
                p[valid_probe_positions,y[valid][valid_probe_positions]],1e-8,1)).mean()),
            'validation_log_loss_full':float(-np.log(np.clip(
                p[np.arange(len(valid)),y[valid]],1e-8,1)).mean()),
            'class_average_precision':[float(average_precision_score(
                (y[valid]==i).astype(int),p[:,i])) for i in range(3)],
            'learning_rate':float(optimizer.param_groups[0]['lr'])}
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
                'train_indices_hash':train_hash},OUT/'last.tmp.pt')
    (OUT/'last.tmp.pt').replace(last)
    (OUT/'metrics.json').write_text(json.dumps(history,indent=2))
    save_graphs(history)
    print('C05_EPOCH_COMPLETE',json.dumps(result),flush=True)
print('C05_FULL_COMPLETE',json.dumps(history),flush=True)
