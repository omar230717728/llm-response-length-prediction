# CELL C08 — FIXED MODEL B+C BLEND TEST. Run once after attaching all inputs, with GPU.
"""Evaluate the already-fixed B+C rule on the test split without tuning it."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

import zipfile, io, re
root = Path('/kaggle/working')
inputs=Path('/kaggle/input')
assert torch.cuda.is_available(),'Enable a GPU for Model C inference'
backup_input = inputs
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
examples=[p for p in inputs.rglob('examples.parquet')]
numeric_files=[p for p in inputs.rglob('numeric_features.parquet')]
assert examples and numeric_files,f'Attach examples.parquet and numeric_features.parquet: {examples}, {numeric_files}'
example_file=next((p for p in examples if 'filess' in str(p)),examples[0])
numeric_file=numeric_files[0]
print('C08_DATA',str(example_file),str(numeric_file),flush=True)
main = pd.read_parquet(example_file,columns=['sample_id','split','model_id','length_class'])
num = pd.read_parquet(numeric_file)
assert np.array_equal(main.sample_id.to_numpy(),num.sample_id.to_numpy())
test = np.flatnonzero(main.split.to_numpy() == 'test')
train = np.flatnonzero(main.split.to_numpy() == 'train')
labels = main.length_class.to_numpy()
with archive.open('model_b_history/history_features.npy') as stream:
    history = np.load(io.BytesIO(stream.read()))
assert history.shape == (len(main),8)
chunk_groups={}
for p in inputs.rglob('chunk_*.npz'):
    if re.fullmatch(r'chunk_\d+_\d+\.npz',p.name):
        chunk_groups.setdefault(p.parent,[]).append(p)
groups=[sorted(paths) for paths in chunk_groups.values() if len(paths)==30]
assert len(groups)==1,f'Attach the 30 corrected chunk files; found candidate groups {[(str(k),len(v)) for k,v in chunk_groups.items()]}'
files=groups[0]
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
prompts=pd.read_parquet(example_file,columns=['current_prompt']).iloc[test,0]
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

# The Model C checkpoint was chosen at epoch 2 on validation. The blend
# weight 0.5 and long threshold 0.275 were fixed before this test run.
candidates=[p for p in inputs.rglob('best.pt') if p.stat().st_size>200_000_000]
model_c_files=[]
for path in candidates:
    meta=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if meta.get('epoch')==2 and meta.get('train_indices_hash')=='e1e702d2ce0581f6ed8c98f1ae156d5737a8c9f2fcd3398d4a2720e0702e6f9a':
        model_c_files.append(path)
    del meta
assert model_c_files,f'Attach epoch-2 Model C best.pt; scanned={candidates}'
model_c_file=next((p for p in model_c_files if 'epoch2' in str(p)),model_c_files[0])
print('C08_MODEL_C_CHECKPOINT',str(model_c_file),flush=True)
model_c_state=torch.load(model_c_file,map_location='cpu',weights_only=False,mmap=True)
model_name='distilbert/distilbert-base-uncased'
tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.truncation_side='left'
model_c=AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=3)
model_c.load_state_dict(model_c_state['model'])
model_c.to('cuda').eval()
text_data=pd.read_parquet(example_file,columns=['model_id','model_text','current_prompt'])
model_ids=text_data.model_id.to_numpy()
model_texts=text_data.model_text.to_numpy()
current_prompts=text_data.current_prompt.to_numpy()
def model_c_text(index):
    prefix='Target model: '+str(model_ids[index])+'\n'
    prompt=str(current_prompts[index] or '')
    if len(tokenizer.encode(prefix+prompt,add_special_tokens=True))>512:
        ids=tokenizer.encode(prompt,add_special_tokens=False)
        prompt=tokenizer.decode(ids[:245]+ids[-245:],skip_special_tokens=True)
        return prefix+prompt
    return prefix+str(model_texts[index] or '')
c_parts=[]
with torch.inference_mode():
    for start in range(0,len(test),32):
        idx=test[start:start+32]
        encoded=tokenizer([model_c_text(int(i)) for i in idx],padding=True,truncation=True,
                          max_length=512,return_tensors='pt').to('cuda')
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            logits=model_c(**encoded).logits
        c_parts.append(logits.float().softmax(1).cpu().numpy())
        if start and start%16000==0: print('C08_MODEL_C_PROGRESS',start,'of',len(test),flush=True)
c=np.concatenate(c_parts)
assert c.shape==combined.shape and np.isfinite(c).all()
blend=.5*combined+.5*c
pred=blend[:,:2].argmax(1)
pred[blend[:,2]>=.275]=2
y=labels[test]
p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
result={'test_rows':len(test),'accuracy':float(accuracy_score(y,pred)),
        'macro_f1':float(f.mean()),'class_f1':f.tolist(),
        'precision':p.tolist(),'recall':r.tolist(),
        'support':np.bincount(y,minlength=3).tolist(),
        'rule':'0.5 * fixed Model B ensemble + 0.5 * Model C epoch 2; long threshold 0.275 fixed on validation'}
(root/'model_b_c_blend_test.json').write_text(json.dumps(result,indent=2))
np.savez_compressed(root/'model_b_c_test_predictions.npz',
    sample_ids=main.sample_id.iloc[test].to_numpy(dtype=str),labels=y,
    b_probabilities=combined.astype('float32'),c_probabilities=c.astype('float32'),
    blend_probabilities=blend.astype('float32'),predictions=pred)
print('C08_BLEND_TEST_COMPLETE',json.dumps(result),flush=True)
