"""Continue full-data Model B training with extra rare-class practice."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_recall_fscore_support
from torch import nn

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
CHUNKS = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
BASE = Path('/kaggle/working/model_b_nonlinear/best.pt')
OUT = Path('/kaggle/working/model_b_rare_focus')
OUT.mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('DEVICE',device,flush=True)
checkpoint = torch.load(BASE,map_location='cpu',weights_only=False) if BASE.exists() else None

main = pd.read_parquet(DATA/'examples.parquet',columns=['sample_id','model_id','response_tokens','length_class','split'])
num = pd.read_parquet(DATA/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(),num.sample_id.to_numpy())
n = len(main)
files = sorted(CHUNKS.glob('chunk_*.npz'))
assert len(files) == 30
vectors = np.empty((n,768),dtype=np.float32)
cursor = 0
for path in files:
    first,last = map(int,path.stem.split('_')[1:])
    assert first == cursor
    with np.load(path) as z:
        assert np.array_equal(z['sample_ids'].astype(str),main.sample_id.iloc[first:last].to_numpy())
        vectors[first:last] = z['embeddings']
    cursor = last
assert cursor == n and np.isfinite(vectors).all()

split = main.split.to_numpy()
train = np.flatnonzero(split == 'train')
valid = np.flatnonzero(split == 'validation')
labels = main.length_class.to_numpy(dtype=np.int64)
tokens = main.response_tokens.to_numpy(dtype=np.float32)
cols = checkpoint['feature_columns'] if checkpoint else [c for c in num if c != 'sample_id']
numeric = np.log1p(num[cols].to_numpy(dtype=np.float32))
mean = checkpoint['numeric_mean'] if checkpoint else numeric[train].mean(0)
std = checkpoint['numeric_std'] if checkpoint else numeric[train].std(0)
std[std < 1e-6] = 1
numeric = np.clip((numeric-mean)/std,-10,10)
name_list = checkpoint['model_names'] if checkpoint else sorted(main.model_id.iloc[train].unique())
names = {v:i for i,v in enumerate(name_list)}
onehot = np.zeros((n,len(names)),dtype=np.float32)
for i,name in enumerate(main.model_id):
    if name in names: onehot[i,names[name]] = 1
x = np.concatenate((vectors,numeric,onehot),axis=1)
del vectors,numeric,onehot
assert np.isfinite(x).all()

class Net(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(size),nn.Linear(size,512),nn.GELU(),
                                  nn.Dropout(.2),nn.Linear(512,256),nn.GELU(),nn.Dropout(.1))
        self.cls = nn.Linear(256,3)
        self.log_tokens = nn.Linear(256,1)
    def forward(self,x):
        z = self.body(x)
        return self.cls(z),self.log_tokens(z).squeeze(1)

net = Net(x.shape[1]).to(device)
if checkpoint: net.load_state_dict(checkpoint['state_dict'])
optimizer = torch.optim.AdamW(net.parameters(),lr=8e-5 if checkpoint else 3e-4,weight_decay=1e-3)
class_counts = np.bincount(labels[train],minlength=3)
weights = np.sqrt(class_counts.sum()/(3*class_counts))
weights = np.minimum(weights/weights.mean(),8)
ce = nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
huber = nn.SmoothL1Loss()
batch_size = 2048

def assess():
    net.eval()
    preds,counts = [],[]
    with torch.inference_mode():
        for start in range(0,len(valid),batch_size):
            idx = valid[start:start+batch_size]
            logits,logcount = net(torch.from_numpy(x[idx]).to(device))
            preds.append(logits.argmax(1).cpu().numpy())
            counts.append(torch.expm1(logcount.clamp(0,np.log1p(tokens[train].max()))).cpu().numpy())
    pred = np.concatenate(preds)
    predicted_tokens = np.concatenate(counts)
    precision,recall,f1,_ = precision_recall_fscore_support(
        labels[valid],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(labels[valid],pred)),
            'macro_f1':float(f1.mean()),
            'precision':precision.tolist(),'recall':recall.tolist(),'class_f1':f1.tolist(),
            'token_mae':float(mean_absolute_error(tokens[valid],predicted_tokens))}

baseline = assess() if checkpoint else None
print('START_MODE','continued' if checkpoint else 'fresh',flush=True)
if baseline: print('BASELINE',json.dumps(baseline),flush=True)
history = []
best = baseline['macro_f1'] if baseline else -1
stale = 0
by_class = [train[labels[train] == k] for k in range(3)]
for epoch in range(1,9 if checkpoint else 21):
    net.train()
    # Every original training row gets one pass. Then add 50k sampled rows,
    # concentrating practice on the rare long class without discarding data.
    extra = np.concatenate([np.random.choice(by_class[0],10000,replace=True),
                            np.random.choice(by_class[1],25000,replace=True),
                            np.random.choice(by_class[2],15000,replace=True)])
    order = np.concatenate((np.random.permutation(train),np.random.permutation(extra)))
    for start in range(0,len(order),batch_size):
        idx = order[start:start+batch_size]
        xb = torch.from_numpy(x[idx]).to(device)
        yc = torch.from_numpy(labels[idx]).to(device)
        yr = torch.from_numpy(np.log1p(tokens[idx])).to(device)
        logits,logcount = net(xb)
        loss = ce(logits,yc) + .25*huber(logcount,yr)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
    metrics = assess()
    metrics['epoch'] = epoch
    history.append(metrics)
    (OUT/'history.json').write_text(json.dumps({'baseline':baseline,'epochs':history},indent=2))
    print('RARE_FOCUS',json.dumps(metrics),flush=True)
    if metrics['macro_f1'] > best + 1e-4:
        best,stale = metrics['macro_f1'],0
        torch.save({'state_dict':net.state_dict(),'metrics':metrics,
                    'base_epoch':checkpoint['epoch'] if checkpoint else None,
                    'feature_columns':cols,'model_names':name_list,
                    'numeric_mean':mean,'numeric_std':std},OUT/'best.pt')
    else: stale += 1
    if stale >= 3: break
print('RARE_FOCUS_COMPLETE','best_macro_f1',round(best,4),flush=True)
