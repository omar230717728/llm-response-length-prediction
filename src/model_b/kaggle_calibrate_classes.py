"""Tune class decisions on half of validation, assess on the other half."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
CHUNKS = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
OUT = Path('/kaggle/working/model_b_nonlinear')
checkpoint = torch.load(OUT/'best.pt', map_location='cpu', weights_only=False)
main = pd.read_parquet(DATA/'examples.parquet', columns=['sample_id','group_id','model_id','split','length_class'])
num = pd.read_parquet(DATA/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(), num.sample_id.to_numpy())
cols = checkpoint['feature_columns']
numeric = np.log1p(num[cols].to_numpy(dtype=np.float32))
numeric = np.clip((numeric - checkpoint['numeric_mean']) / checkpoint['numeric_std'], -10, 10)
names = {x:i for i,x in enumerate(checkpoint['model_names'])}
model_ids = main.model_id.to_numpy()

class Net(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(size), nn.Linear(size,512), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(512,256), nn.GELU(), nn.Dropout(0.1))
        self.cls = nn.Linear(256,3)
        self.log_tokens = nn.Linear(256,1)
    def forward(self,x):
        return self.cls(self.body(x))

net = Net(768 + len(cols) + len(names))
net.load_state_dict(checkpoint['state_dict'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net.to(device).eval()
probabilities, actual, groups = [], [], []
files = sorted(CHUNKS.glob('chunk_*.npz'))
assert len(files) == 30, f'Expected 30 corrected chunks, found {len(files)}'
with torch.inference_mode():
    for path in files:
        first,last = map(int,path.stem.split('_')[1:])
        select = np.flatnonzero(main.split.iloc[first:last].to_numpy() == 'validation')
        if not len(select): continue
        with np.load(path) as z:
            assert np.array_equal(z['sample_ids'].astype(str),main.sample_id.iloc[first:last].to_numpy())
            vectors = z['embeddings'][select].astype(np.float32)
        idx = first + select
        onehot = np.zeros((len(idx),len(names)),dtype=np.float32)
        for j,k in enumerate(idx):
            if model_ids[k] in names: onehot[j,names[model_ids[k]]] = 1
        x = np.concatenate((vectors,numeric[idx],onehot),axis=1)
        for begin in range(0,len(idx),2048):
            logits = net(torch.from_numpy(x[begin:begin+2048]).to(device))
            probabilities.append(logits.softmax(1).cpu().numpy())
        actual.extend(main.length_class.iloc[idx].to_numpy())
        groups.extend(main.group_id.iloc[idx].to_numpy())

p = np.concatenate(probabilities)
y = np.asarray(actual)
groups = np.asarray(groups)
cal, check = next(GroupShuffleSplit(n_splits=1,test_size=0.5,random_state=42).split(p,y,groups))
def decide(p,t1,t2):
    return np.where(p[:,2] >= t2,2,np.where(p[:,1] >= t1,1,0))

best = (-1,None,None)
for t1 in np.arange(0.20,0.71,0.05):
    for t2 in np.arange(0.02,0.41,0.02):
        pred = decide(p[cal],t1,t2)
        score = f1_score(y[cal],pred,average='macro',zero_division=0)
        if score > best[0]: best = (float(score),float(t1),float(t2))

def report(indices,t1=None,t2=None):
    pred = p[indices].argmax(1) if t1 is None else decide(p[indices],t1,t2)
    precision,recall,f1,_ = precision_recall_fscore_support(y[indices],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(y[indices],pred)),
            'macro_f1':float(f1.mean()),'precision':precision.tolist(),
            'recall':recall.tolist(),'class_f1':f1.tolist(),'rows':len(indices)}

result = {'checkpoint_epoch':checkpoint['epoch'],
          'thresholds':{'medium':best[1],'long':best[2]},
          'calibration':report(cal,best[1],best[2]),
          'holdout_default':report(check),
          'holdout_calibrated':report(check,best[1],best[2])}
(OUT/'class_calibration.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
