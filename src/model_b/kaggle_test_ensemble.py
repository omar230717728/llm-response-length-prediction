# CELL B12 — FINAL ENSEMBLE TEST. Run this cell once; reads backup from Kaggle Input.
"""CELL B12 — FINAL ENSEMBLE TEST. Run once after attaching backup ZIP to Input."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# CELL B12 — Final ensemble test. Run once after adding backup ZIP and corrected chunks to Input.
import zipfile, io, re
root = Path('/kaggle/working')
backup_input = Path('/kaggle/input/datasets/omarbinh/model-b-today-backup-zip')
assert backup_input.is_dir(), f'Kaggle backup Input missing: {backup_input}'
required = ['model_b_history/best.txt','model_b_history/history_features.npy',
            'model_b_neural_history/best.pt','model_b_neural_history/history_scaler.npz']
class BackupFiles:
    def __init__(self, directory): self.directory = directory
    def read(self, name): return (self.directory/name).read_bytes()
    def open(self, name): return (self.directory/name).open('rb')

# Kaggle often extracts an uploaded ZIP into this Input dataset.
roots = [p.parent.parent for p in backup_input.rglob('model_b_history/best.txt')]
extracted = [p for p in roots if all((p/name).is_file() for name in required)]
if len(extracted) == 1:
    archive = BackupFiles(extracted[0])
    print('BACKUP_SOURCE extracted', extracted[0], flush=True)
else:
    zip_files = list(backup_input.rglob('*.zip'))
    matching = []
    for path in zip_files:
        with zipfile.ZipFile(path) as probe:
            if all(name in probe.namelist() for name in required): matching.append(path)
    assert len(matching) == 1, ('Could not find extracted model folders or a matching ZIP in '
                                + str(backup_input) + '. Top-level entries: '
                                + str([p.name for p in backup_input.iterdir()]))
    archive = zipfile.ZipFile(matching[0])
    print('BACKUP_SOURCE zip', matching[0], flush=True)
source = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
main = pd.read_parquet(source/'examples.parquet',columns=['sample_id','split','model_id','length_class'])
num = pd.read_parquet(source/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(),num.sample_id.to_numpy())
test = np.flatnonzero(main.split.to_numpy() == 'test')
train = np.flatnonzero(main.split.to_numpy() == 'train')
labels = main.length_class.to_numpy()
with archive.open('model_b_history/history_features.npy') as stream:
    history = np.load(io.BytesIO(stream.read()))
assert history.shape == (len(main),8)
files = sorted(Path('/kaggle/input/datasets/omarbinh/corrected-chunks').glob('chunk_*.npz'))
assert len(files) == 30
vectors = np.empty((len(test),768),dtype=np.float32)
cursor=0
for file in files:
    first,last=map(int,file.stem.split('_')[1:])
    assert first==cursor
    mask=(test>=first)&(test<last)
    with np.load(file) as z:
        assert np.array_equal(z['sample_ids'].astype(str),main.sample_id.iloc[first:last].to_numpy())
        vectors[mask]=z['embeddings'][test[mask]-first]
    cursor=last
assert cursor==len(main)
numeric_raw=np.log1p(num.drop(columns='sample_id').to_numpy(dtype=np.float32))
names=sorted(main.model_id.iloc[train].unique())
models=np.zeros((len(test),len(names)),dtype=np.float32)
mapping={name:i for i,name in enumerate(names)}
for i,name in enumerate(main.model_id.iloc[test]):
    if name in mapping: models[i,mapping[name]]=1
prompts=pd.read_parquet(source/'examples.parquet',columns=['current_prompt']).iloc[test,0]
number_unit=re.compile(r'\b(\d{1,5})\s*(words?|tokens?|sentences?|paragraphs?|pages?|steps?|items?|bullet\s*points?)\b',re.I)
short_cue=re.compile(r'\b(brief|briefly|short|concise|one sentence|in a sentence|tl;dr)\b',re.I)
long_cue=re.compile(r'\b(detailed|in depth|comprehensive|step.by.step|elaborate|long answer)\b',re.I)
cue=np.zeros((len(test),5),dtype=np.float32)
for i,prompt in enumerate(prompts):
    text=prompt if isinstance(prompt,str) else ''
    matches=list(number_unit.finditer(text))
    if matches:
        cue[i,0]=np.log1p(max(int(m.group(1)) for m in matches))
        cue[i,1]=len(matches)
        cue[i,2]=int(any(m.group(2).lower().startswith(('word','token','page')) for m in matches))
    cue[i,3]=int(bool(short_cue.search(text)))
    cue[i,4]=int(bool(long_cue.search(text)))
base=np.concatenate((vectors,numeric_raw[test],models,cue),axis=1)
assert base.shape[1]==814
tree_x=np.concatenate((base,history[test]),axis=1)
tree_model=root/'ensemble_tree.txt'
tree_model.write_bytes(archive.read('model_b_history/best.txt'))
neural_file=io.BytesIO(archive.read('model_b_neural_history/best.pt'))
scale=np.load(io.BytesIO(archive.read('model_b_neural_history/history_scaler.npz')))
tree = lgb.Booster(model_file=str(tree_model)).predict(tree_x)

checkpoint = torch.load(neural_file,map_location='cpu',weights_only=False)
assert np.array_equal(num.sample_id.iloc[test].to_numpy(),main.sample_id.iloc[test].to_numpy())
numeric = np.log1p(num[checkpoint['feature_columns']].iloc[test].to_numpy(dtype=np.float32))
numeric = np.clip((numeric-checkpoint['numeric_mean'])/checkpoint['numeric_std'],-10,10)
names = checkpoint['model_names']
onehot = np.zeros((len(test),len(names)),dtype=np.float32)
name_index = {name:i for i,name in enumerate(names)}
for row,name in enumerate(main.model_id.iloc[test]):
    if name in name_index: onehot[row,name_index[name]]=1
neural_base = np.concatenate([base[:,:768],numeric,onehot],axis=1)
assert neural_base.shape[1] == 809
assert names == checkpoint['model_names']
extra = np.log1p(history[test].copy())
extra = np.clip((extra-scale['mean'])/scale['std'],-10,10)
neural_x = np.concatenate([neural_base,extra],axis=1).astype('float32')
from torch import nn
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.body=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,256),nn.GELU(),nn.Dropout(.1))
        self.cls=nn.Linear(256,3)
        self.log_tokens=nn.Linear(256,1)
    def forward(self,x):
        h=self.body(x)
        return self.cls(h),self.log_tokens(h).squeeze(-1)
net=Net(neural_x.shape[1])
net.load_state_dict(checkpoint['state_dict'])
net.eval()
parts=[]
with torch.inference_mode():
    for start in range(0,len(test),2048):
        logits,_=net(torch.from_numpy(neural_x[start:start+2048]))
        parts.append(logits.softmax(1).numpy())
neural=np.concatenate(parts)
combined=.5*tree+.5*neural
pred=combined[:,:2].argmax(1)
pred[combined[:,2]>=.35]=2
y=labels[test]
p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
result={'test_rows':len(test),'accuracy':float(accuracy_score(y,pred)),
        'macro_f1':float(f.mean()),'class_f1':f.tolist(),
        'precision':p.tolist(),'recall':r.tolist(),
        'rule':'equal probability blend; long threshold 0.35 selected on validation'}
(root/'model_b_ensemble_test.json').write_text(json.dumps(result,indent=2))
print('ENSEMBLE_TEST_COMPLETE',json.dumps(result),flush=True)
