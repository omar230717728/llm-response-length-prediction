# CELL C09 — MODEL D: MODERATE CLASS WEIGHTS. Resume Model C epoch-2 last.pt; one full training epoch; validation only.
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

data_candidates=list(Path('/kaggle/input/datasets/omarbdjh/filess').rglob('examples.parquet'))
assert len(data_candidates)==1,f'Attach one original examples.parquet; found {data_candidates}'
DATA=data_candidates[0]
OUT=Path('/kaggle/working/model_c_classweights')
OUT.mkdir(exist_ok=True)
assert torch.cuda.is_available(),'Enable a Kaggle GPU for C09'
SEED=42
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(4)
device=torch.device('cuda')
print('C09_DEVICE',torch.cuda.get_device_name(0),flush=True)
def mixed_precision():
    return torch.autocast(device_type='cuda',dtype=torch.float16)

main=pd.read_parquet(DATA,columns=[
    'sample_id','model_id','model_text','current_prompt','length_class','split'])
partition=main.split.to_numpy()
all_train=np.flatnonzero(partition=='train')
all_valid=np.flatnonzero(partition=='validation')
train=all_train
valid=all_valid
y=main.length_class.to_numpy(dtype=np.int64)
train_counts=np.bincount(y[train],minlength=3)
class_weights=torch.tensor(np.minimum(np.sqrt(train_counts.max()/train_counts),3.0),dtype=torch.float32,device=device)
EXPERIMENT={'name':'C09_moderate_classweights','weights':class_weights.cpu().tolist(),'lr':2e-5,'batch_size':16,'accumulation':4,'extra_epochs':1,'oversampling':False,'focal_loss':False}
(OUT/'experiment.json').write_text(json.dumps(EXPERIMENT,indent=2))
print('C09_CONFIG',json.dumps(EXPERIMENT),flush=True)
assert len(train)==1059139 and len(valid)==208508
print('C09_ROWS','train',len(train),'valid',len(valid),
      'train_class_counts',np.bincount(y[train],minlength=3).tolist(),
      'valid_class_counts',np.bincount(y[valid],minlength=3).tolist(),flush=True)
assert (np.bincount(y[valid],minlength=3)>100).all(), 'Validation sample has too few long examples'

MODEL='distilbert/distilbert-base-uncased'
tok=AutoTokenizer.from_pretrained(MODEL)
tok.truncation_side='left'
net=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=3).to(device)
if torch.cuda.get_device_properties(0).total_memory < 14_000_000_000:
    net.gradient_checkpointing_enable()
    print('C09_GRADIENT_CHECKPOINTING enabled',flush=True)
else:
    print('C09_GRADIENT_CHECKPOINTING disabled for speed',flush=True)
optimizer=torch.optim.AdamW(net.parameters(),lr=2e-5,weight_decay=.01)
scaler=torch.amp.GradScaler('cuda')
batch_size=16
accumulation=4
epochs=3
steps_per_epoch=math.ceil(len(train)/batch_size/accumulation)
total_steps=steps_per_epoch*epochs

model_ids=main.model_id.to_numpy()
model_texts=main.model_text.to_numpy()
prompts=main.current_prompt.to_numpy()
def text_for(index):
    prefix='Target model: '+str(model_ids[index])+'\n'
    prompt=str(prompts[index] or '')
    if len(tok.encode(prefix+prompt,add_special_tokens=True))>512:
        ids=tok.encode(prompt,add_special_tokens=False)
        prompt=tok.decode(ids[:245]+ids[-245:],skip_special_tokens=True)
        return prefix+prompt
    return prefix+str(model_texts[index] or '')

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
            with mixed_precision():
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
            with mixed_precision():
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
print('C09_BASELINE',json.dumps(baseline_metrics),flush=True)

last=OUT/'last.pt'
resume_source=last
if not resume_source.exists():
    checkpoint_candidates=[p for p in Path('/kaggle/input').rglob('last.pt') if p.stat().st_size>500_000_000]
    previous_output=Path('/kaggle/working/model_c_finetune/last.pt')
    if previous_output.exists():
        checkpoint_candidates.insert(0,previous_output)
    eligible=[]
    recoverable=[]
    for candidate in checkpoint_candidates:
        header=torch.load(candidate,map_location='cpu',weights_only=False,mmap=True)
        print('C09_FOUND_CHECKPOINT',str(candidate),'epoch',header.get('epoch'),
              'next_row',header.get('next_offset'),flush=True)
        if header.get('experiment')==EXPERIMENT and header.get('epoch') in (3,4):
            recoverable.append((header['epoch'],header['next_offset'],candidate))
        elif header.get('experiment') is None and header.get('epoch')==3 and header.get('next_offset')==0:
            eligible.append(candidate)
        del header
    assert recoverable or eligible,f'Attach the epoch-2 last.pt or a C09 resume checkpoint; scanned={checkpoint_candidates}'
    resume_source=max(recoverable,key=lambda x:(x[0],x[1]))[2] if recoverable else eligible[0]
print('C09_CHECKPOINT_SOURCE',str(resume_source),flush=True)
start_epoch=1
start_offset=0
train_hash=hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
if resume_source.exists():
    saved=torch.load(resume_source,map_location='cpu',weights_only=False,mmap=True)
    assert saved['train_indices_hash']==train_hash
    net.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    scaler.load_state_dict(saved['scaler'])
    if resume_source==last: assert saved.get('experiment')==EXPERIMENT,'Wrong experiment checkpoint'
    if saved.get('experiment')==EXPERIMENT and 'torch_rng' in saved:
        torch.set_rng_state(saved['torch_rng'])
        if len(saved['cuda_rng'])==torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    start_epoch=saved['epoch']
    start_offset=saved['next_offset']
    assert 3<=start_epoch<=4 and start_offset>=0, f'Wrong checkpoint: epoch={start_epoch} offset={start_offset}'
    print('C09_RESUMING','epoch',start_epoch,'next_row',start_offset,flush=True)

metrics_source=OUT/'metrics.json'
if not metrics_source.exists() and resume_source!=last:
    metrics_source=resume_source.parent/'metrics.json'
EPOCH2_HISTORY=json.loads('[{"epoch": 1, "model": {"accuracy": 0.8414737084428415, "balanced_accuracy": 0.538712119425604, "macro_f1": 0.5420500763943567, "weighted_f1": 0.8390791516002497, "macro_precision": 0.8290900355081043, "macro_recall": 0.538712119425604, "class_f1": [0.8919173371615531, 0.7180291883178131, 0.016203703703703703], "class_support": [148605, 59047, 856], "precision": [0.8850621169455027, 0.7272079895788103, 0.875], "recall": [0.8988795800948824, 0.7090792080884719, 0.008177570093457943], "confusion_matrix": [[133578, 15027, 0], [17177, 41869, 1], [170, 679, 7]]}, "baseline": {"accuracy": 0.822189076678113, "macro_f1": 0.6378948659967983, "class_f1": [0.8799666574048347, 0.6739863969613992, 0.3597315436241611], "class_support": [148605, 59047, 856], "source": "Previously computed fixed Model B ensemble on full validation"}, "train_loss_10k_probe": 0.31491037740707395, "validation_loss_10k_probe": 0.3511942923069, "validation_log_loss_full": 0.3567950129508972, "class_average_precision": [0.9608250609442168, 0.7869041382417468, 0.12517914044847095], "learning_rate": 2e-05}, {"epoch": 2, "model": {"accuracy": 0.8454016152857444, "balanced_accuracy": 0.556635929735594, "macro_f1": 0.5695116333185405, "weighted_f1": 0.843739841964416, "macro_precision": 0.739198431182961, "macro_recall": 0.556635929735594, "class_f1": [0.8942393424819163, 0.7276216679829143, 0.0866738894907909], "class_support": [148605, 59047, 856], "precision": [0.8908828617034776, 0.7296975064722714, 0.5970149253731343], "recall": [0.8976212105918374, 0.7255576066523278, 0.04672897196261682], "confusion_matrix": [[133391, 15209, 5], [16183, 42842, 22], [155, 661, 40]]}, "baseline": {"accuracy": 0.822189076678113, "macro_f1": 0.6378948659967983, "class_f1": [0.8799666574048347, 0.6739863969613992, 0.3597315436241611], "class_support": [148605, 59047, 856], "source": "Previously computed fixed Model B ensemble on full validation"}, "train_loss_10k_probe": 0.27354618377685547, "validation_loss_10k_probe": 0.3454967141151428, "validation_log_loss_full": 0.35163354873657227, "class_average_precision": [0.9624687287156241, 0.793898952288415, 0.17893047540567983], "learning_rate": 2e-05}]')
history=saved.get('history',EPOCH2_HISTORY)
del saved
if history:
    assert history[-1]['epoch'] in (start_epoch-1,start_epoch), 'Metrics history and checkpoint disagree'
best_f1=max((entry['model']['macro_f1'] for entry in history),default=0.5695116333185405)
(OUT/'metrics.json').write_text(json.dumps(history,indent=2))
if start_epoch==4 and history[-1]['model']['macro_f1']>0.5695116333185405:
    torch.save({'model':net.state_dict(),'epoch':3,'metrics':history[-1]['model'],
                'train_indices_hash':train_hash,'experiment':EXPERIMENT},OUT/'best.pt')
# The original epoch-2 best.pt remains the fallback. Save a new best.pt only
# when this experiment improves validation macro F1.
batch_log=OUT/'batch_loss.jsonl'
if not batch_log.exists() and (resume_source.parent/'batch_loss.jsonl').exists():
    batch_log.write_bytes((resume_source.parent/'batch_loss.jsonl').read_bytes())
if batch_log.exists():
    completed_batches=(start_epoch-3)*math.ceil(len(train)/batch_size)+start_offset//batch_size
    retained=[line for line in batch_log.read_text().splitlines()
              if json.loads(line)['batch_since_resume']<=completed_batches]
    batch_log.write_text('\n'.join(retained)+ ('\n' if retained else ''))
def batch_validation_loss():
    net.eval();total=0.0;count=0
    indices=valid[valid_probe_positions[:2048]]
    loader=DataLoader(Rows(indices),batch_size=32,shuffle=False,collate_fn=collate,num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            with mixed_precision():
                logits=net(**batch).logits.float()
            total+=float(torch.nn.functional.cross_entropy(logits,batch['labels'],reduction='sum').item())
            count+=len(batch['labels'])
    net.train()
    return total/count
def save_batch_graph():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[json.loads(line) for line in batch_log.read_text().splitlines()]
    train_rows=[row for row in rows if row['kind']=='train']
    valid_rows=[row for row in rows if row['kind']=='validation']
    fig,ax=plt.subplots(figsize=(9,4.5),dpi=160)
    ax.plot([r['batch_since_resume'] for r in train_rows],[r['loss'] for r in train_rows],label='Train: mean of 250 batches',alpha=.8)
    if valid_rows:
        ax.plot([r['batch_since_resume'] for r in valid_rows],[r['loss'] for r in valid_rows],marker='o',label='Validation: fixed 2,048 rows')
    ax.set(xlabel='Batches since loss logging began',ylabel='Cross-entropy loss',title='Class-weight experiment: ordinary cross-entropy measurements')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'batch_loss_curves.png');plt.close(fig)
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
    loss_sum=0.0;loss_count=0
    for offset in range(offset0,len(order),batch_size):
        batch_number=offset//batch_size+1
        batch=collate([training_rows[i] for i in range(offset,min(offset+batch_size,len(order)))])
        batch={k:v.to(device) for k,v in batch.items()}
        with mixed_precision():
            logits=net(**batch).logits.float()
            loss=torch.nn.functional.cross_entropy(logits,batch['labels'],weight=class_weights)/accumulation
        # Log ordinary CE so the plotted loss scale matches the validation probes.
        unweighted_loss=torch.nn.functional.cross_entropy(logits.detach(),batch['labels'])
        loss_sum+=float(unweighted_loss.item())
        loss_count+=1
        scaler.scale(loss).backward()
        if batch_number%accumulation==0 or offset+batch_size>=len(order):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
        batch_since_resume=(epoch-3)*math.ceil(len(train)/batch_size)+batch_number
        if batch_number%250==0:
            with batch_log.open('a') as f:
                f.write(json.dumps({'kind':'train','epoch':epoch,'batch_since_resume':batch_since_resume,
                    'loss':loss_sum/loss_count,'learning_rate':optimizer.param_groups[0]['lr']})+'\n')
            loss_sum=0.0;loss_count=0
        if batch_number%5000==0:
            vloss=batch_validation_loss()
            with batch_log.open('a') as f:
                f.write(json.dumps({'kind':'validation','epoch':epoch,'batch_since_resume':batch_since_resume,
                    'loss':vloss})+'\n')
            save_batch_graph()
            print('C09_LOSS','epoch',epoch,'batch',batch_number,'validation_2048',round(vloss,5),flush=True)
        if batch_number%1000==0:
            torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                'scaler':scaler.state_dict(),'epoch':epoch,'next_offset':offset+batch_size,
                'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'train_indices_hash':train_hash,'experiment':EXPERIMENT},OUT/'last.tmp.pt')
            (OUT/'last.tmp.pt').replace(last)
            print('C09_CHECKPOINT','epoch',epoch,'batch',batch_number,
                  'of',math.ceil(len(order)/batch_size),flush=True)
        elif batch_number%100==0:
            print('C09_PROGRESS','epoch',epoch,'batch',batch_number,
                  'of',math.ceil(len(order)/batch_size),flush=True)
    if loss_count:
        with batch_log.open('a') as f:
            f.write(json.dumps({'kind':'train','epoch':epoch,'batch_since_resume':(epoch-2)*math.ceil(len(train)/batch_size),
                'loss':loss_sum/loss_count,'learning_rate':optimizer.param_groups[0]['lr']})+'\n')
    save_batch_graph()
    p=evaluate()
    result={'epoch':epoch,'experiment':EXPERIMENT,'model':metrics(y[valid],p.argmax(1)),
            'baseline':baseline_metrics,
            'train_loss_10k_probe':train_probe_loss(),
            'validation_loss_10k_probe':float(-np.log(np.clip(
                p[valid_probe_positions,y[valid][valid_probe_positions]],1e-8,1)).mean()),
            'validation_log_loss_full':float(-np.log(np.clip(
                p[np.arange(len(valid)),y[valid]],1e-8,1)).mean()),
            'class_average_precision':[float(average_precision_score(
                (y[valid]==i).astype(int),p[:,i])) for i in range(3)],
            'learning_rate':float(optimizer.param_groups[0]['lr'])}
    previous_best_f1=best_f1
    history.append(result)
    if result['model']['macro_f1']>best_f1:
        best_f1=result['model']['macro_f1']
        torch.save({'model':net.state_dict(),'epoch':epoch,'metrics':result['model'],
                    'train_indices_hash':train_hash,'experiment':EXPERIMENT},OUT/'best.tmp.pt')
        (OUT/'best.tmp.pt').replace(OUT/'best.pt')
    np.savez_compressed(OUT/f'validation_epoch_{epoch}.npz',
        sample_ids=main.sample_id.iloc[valid].to_numpy(dtype=str),labels=y[valid],probabilities=p)
    torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                'scaler':scaler.state_dict(),'epoch':epoch+1,'next_offset':0,
                'history':history,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'train_indices_hash':train_hash,'experiment':EXPERIMENT},OUT/'last.tmp.pt')
    (OUT/'last.tmp.pt').replace(last)
    (OUT/'metrics.json').write_text(json.dumps(history,indent=2))
    save_graphs(history)
    print('C09_EPOCH_COMPLETE',json.dumps(result),flush=True)
    if result['model']['macro_f1']<previous_best_f1:
        print('C09_EARLY_STOP','validation macro F1 fell below best',round(previous_best_f1,6),flush=True)
        break
print('C09_FULL_COMPLETE',json.dumps(history),flush=True)
