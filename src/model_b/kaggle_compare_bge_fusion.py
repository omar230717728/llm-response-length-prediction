# CELL B16 — DISTILBERT + BGE FUSION
"""Selected-row comparison on identical examples and labels."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, mean_absolute_error
from torch import nn

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
OLD = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
NEW = Path('/kaggle/working/model_b_bge_probe')
OUT = Path('/kaggle/working/model_b_bge_fusion')
OUT.mkdir(exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4)
print('TRAINING_DEVICE', device, flush=True)

main = pd.read_parquet(DATA/'examples.parquet',columns=['sample_id','model_id','split','length_class','response_tokens'])
numeric_frame = pd.read_parquet(DATA/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(),numeric_frame.sample_id.to_numpy())
new_files = sorted(NEW.glob('part_*.npz'))
assert len(new_files) == 33, f'Expected 33 BGE parts, found {len(new_files)}'
indices, bge_parts = [], []
for path in new_files:
    with np.load(path) as z:
        idx = z['indices'].astype(np.int64)
        assert len(idx) and idx.min() >= 0 and idx.max() < len(main)
        indices.append(idx)
        bge_parts.append(z['embeddings'].astype(np.float32))
idx = np.concatenate(indices)
bge = np.concatenate(bge_parts)
assert len(idx) == 65695 and np.all(np.diff(idx) > 0)
assert bge.shape == (len(idx),768) and np.isfinite(bge).all()

bert = np.empty((len(idx),768),dtype=np.float32)
old_files = sorted(OLD.glob('chunk_*.npz'))
assert len(old_files) == 30
for path in old_files:
    first,last = map(int,path.stem.split('_')[1:])
    left,right = np.searchsorted(idx,[first,last])
    if left == right: continue
    local = idx[left:right] - first
    with np.load(path) as z:
        assert np.array_equal(z['sample_ids'][local].astype(str),main.sample_id.iloc[idx[left:right]].to_numpy())
        bert[left:right] = z['embeddings'][local]
assert np.isfinite(bert).all()

train = np.flatnonzero(main.split.iloc[idx].to_numpy() == 'train')
valid = np.flatnonzero(main.split.iloc[idx].to_numpy() == 'validation')
assert len(train) == 54839 and len(valid) == 10856
labels = main.length_class.iloc[idx].to_numpy(dtype=np.int64)
tokens = main.response_tokens.iloc[idx].to_numpy(dtype=np.float32)
columns = [c for c in numeric_frame if c != 'sample_id']
numeric = np.log1p(numeric_frame[columns].iloc[idx].to_numpy(dtype=np.float32))
mean,std = numeric[train].mean(0),numeric[train].std(0)
std[std < 1e-6] = 1
numeric = np.clip((numeric-mean)/std,-10,10)
names = sorted(main.model_id.iloc[idx[train]].unique())
name_to_index = {name:i for i,name in enumerate(names)}
onehot = np.zeros((len(idx),len(names)),dtype=np.float32)
for row,name in enumerate(main.model_id.iloc[idx]):
    if name in name_to_index: onehot[row,name_to_index[name]] = 1
extra = np.concatenate((numeric,onehot),axis=1)

class Net(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(size),nn.Linear(size,512),nn.GELU(),
                                  nn.Dropout(.2),nn.Linear(512,256),nn.GELU(),nn.Dropout(.1))
        self.cls = nn.Linear(256,3)
        self.log_tokens = nn.Linear(256,1)
    def forward(self,x):
        h = self.body(x)
        return self.cls(h),self.log_tokens(h).squeeze(1)

def fit(kind,representation):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    x = np.concatenate((representation,extra),axis=1)
    net = Net(x.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-3)
    counts = np.bincount(labels[train],minlength=3)
    weights = np.sqrt(counts.sum()/(3*counts))
    weights = np.minimum(weights/weights.mean(),8)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    huber = nn.SmoothL1Loss()
    history,best,stale = [],-1,0
    for epoch in range(1,21):
        net.train()
        for batch in np.array_split(np.random.permutation(train),max(1,(len(train)+1023)//1024)):
            xb = torch.from_numpy(x[batch]).to(device)
            yc = torch.from_numpy(labels[batch]).to(device)
            yr = torch.from_numpy(np.log1p(tokens[batch])).to(device)
            logits,logcount = net(xb)
            loss = ce(logits,yc) + .25*huber(logcount,yr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        preds,token_preds = [],[]
        with torch.inference_mode():
            for batch in np.array_split(valid,max(1,(len(valid)+2047)//2048)):
                logits,logcount = net(torch.from_numpy(x[batch]).to(device))
                preds.append(logits.argmax(1).cpu().numpy())
                token_preds.append(torch.expm1(logcount.clamp(0,np.log1p(tokens[train].max()))).cpu().numpy())
        pred = np.concatenate(preds)
        score = f1_score(labels[valid],pred,average='macro',zero_division=0)
        metrics = {'epoch':epoch,'accuracy':float(np.mean(pred == labels[valid])),
                   'macro_f1':float(score),
                   'class_f1':f1_score(labels[valid],pred,labels=[0,1,2],average=None,zero_division=0).tolist(),
                   'token_mae':float(mean_absolute_error(tokens[valid],np.concatenate(token_preds)))}
        history.append(metrics)
        (OUT/f'{kind}_history.json').write_text(json.dumps(history,indent=2))
        print(kind,metrics,flush=True)
        if score > best + 1e-4:
            best,stale = score,0
            torch.save({'state_dict':net.state_dict(),'metrics':metrics},OUT/f'{kind}_best.pt')
        else: stale += 1
        if stale >= 4: break
    return max(history,key=lambda m:m['macro_f1'])

results = {'selection':'54,839 train and 10,856 validation; all rare long rows included',
           'distilbert':fit('distilbert',bert),
           'fusion':fit('fusion',np.concatenate((bert,bge),axis=1))}
(OUT/'comparison.json').write_text(json.dumps(results,indent=2))
print('FUSION_COMPLETE',json.dumps(results),flush=True)
