# CELL B17 — TWO BOUNDARY MODEL. Run this cell only; Input datasets must be attached.
"""Train >256 and >768 token predictors; compare on development validation."""
import json
import re
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
CHUNKS = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
BACKUP = Path('/kaggle/input/datasets/omarbinh/model-b-today-backup-zip')
OUT = Path('/kaggle/working/model_b_ordinal')
OUT.mkdir(exist_ok=True)
assert (BACKUP/'model_b_history/history_features.npy').is_file(), 'Attach backup Input dataset'

main = pd.read_parquet(DATA/'examples.parquet',columns=[
    'sample_id','model_id','current_prompt','length_class','split'])
numeric_frame = pd.read_parquet(DATA/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(),numeric_frame.sample_id.to_numpy())
n=len(main)
history=np.load(BACKUP/'model_b_history/history_features.npy',mmap_mode='r')
assert history.shape==(n,8)
files=sorted(CHUNKS.glob('chunk_*.npz'))
assert len(files)==30
vectors=np.empty((n,768),dtype=np.float32)
cursor=0
for path in files:
    first,last=map(int,path.stem.split('_')[1:])
    assert first==cursor
    with np.load(path) as z:
        assert np.array_equal(z['sample_ids'].astype(str),main.sample_id.iloc[first:last].to_numpy())
        vectors[first:last]=z['embeddings']
    cursor=last
assert cursor==n and np.isfinite(vectors).all()
train=np.flatnonzero(main.split.to_numpy()=='train')
valid=np.flatnonzero(main.split.to_numpy()=='validation')
y=main.length_class.to_numpy(dtype=np.int32)
number_unit=re.compile(r'\b(\d{1,5})\s*(words?|tokens?|sentences?|paragraphs?|pages?|steps?|items?|bullet\s*points?)\b',re.I)
short_cue=re.compile(r'\b(brief|briefly|short|concise|one sentence|in a sentence|tl;dr)\b',re.I)
long_cue=re.compile(r'\b(detailed|in depth|comprehensive|step.by.step|elaborate|long answer)\b',re.I)
cue=np.zeros((n,5),dtype=np.float32)
for i,prompt in enumerate(main.current_prompt):
    text=prompt if isinstance(prompt,str) else ''
    matches=list(number_unit.finditer(text))
    if matches:
        cue[i,0]=np.log1p(max(int(m.group(1)) for m in matches))
        cue[i,1]=len(matches)
        cue[i,2]=int(any(m.group(2).lower().startswith(('word','token','page')) for m in matches))
    cue[i,3]=int(bool(short_cue.search(text)))
    cue[i,4]=int(bool(long_cue.search(text)))
names=sorted(main.model_id.iloc[train].unique())
mapping={name:i for i,name in enumerate(names)}
models=np.zeros((n,len(names)),dtype=np.float32)
for i,name in enumerate(main.model_id):
    if name in mapping: models[i,mapping[name]]=1
numeric=np.log1p(numeric_frame.drop(columns='sample_id').to_numpy(dtype=np.float32))
x=np.concatenate([vectors,numeric,models,cue,np.asarray(history)],axis=1)
del vectors,numeric,models,cue,numeric_frame
assert x.shape==(n,822) and np.isfinite(x).all()
print('B17_FEATURES',x.shape,'TRAIN',len(train),'VALID',len(valid),flush=True)

params={'objective':'binary','metric':'binary_logloss','learning_rate':.05,
        'num_leaves':63,'max_bin':127,'min_data_in_leaf':100,
        'feature_fraction':.8,'bagging_fraction':.8,'bagging_freq':1,
        'lambda_l2':1.,'num_threads':4,'seed':42,'verbosity':-1}
prob=[]
for boundary in (0,1):
    binary=(y>boundary).astype(np.int32)
    ds=lgb.Dataset(x[train],label=binary[train])
    dv=lgb.Dataset(x[valid],label=binary[valid],reference=ds)
    model=lgb.train(params,ds,num_boost_round=800,valid_sets=[dv],
                    callbacks=[lgb.early_stopping(60),lgb.log_evaluation(50)])
    model.save_model(str(OUT/f'over_{256 if boundary==0 else 768}.txt'))
    prob.append(model.predict(x[valid],num_iteration=model.best_iteration))
    print('B17_BOUNDARY_COMPLETE',256 if boundary==0 else 768,
          'best_iteration',model.best_iteration,flush=True)

p256,p768=prob
p768=np.minimum(p768,p256)
ordinal=np.column_stack([1-p256,p256-p768,p768])
assert np.all(ordinal>=-1e-6)
with np.load(BACKUP/'model_b_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],main.sample_id.iloc[valid].to_numpy())
    tree=z['probabilities']
with np.load(BACKUP/'model_b_neural_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],main.sample_id.iloc[valid].to_numpy())
    neural=z['probabilities']
baseline=.5*tree+.5*neural
cal,hold=np.array_split(np.random.default_rng(42).permutation(len(valid)),2)
def decide(p,t):
    pred=p[:,:2].argmax(1)
    pred[p[:,2]>=t]=2
    return pred
def score(rows,pred):
    precision,recall,f1,_=precision_recall_fscore_support(
        y[valid][rows],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(y[valid][rows],pred)),
            'macro_f1':float(f1.mean()),'class_f1':f1.tolist(),
            'precision':precision.tolist(),'recall':recall.tolist()}
options=[]
for weight in [0.,.25,.5,.75,1.]:
    blend=(1-weight)*baseline[cal]+weight*ordinal[cal]
    for threshold in np.round(np.arange(.10,.501,.025),3):
        options.append((score(cal,decide(blend,threshold))['macro_f1'],weight,float(threshold)))
best=max(options)
_,weight,threshold=best
candidate=(1-weight)*baseline[hold]+weight*ordinal[hold]
result={'selected_weight':weight,'selected_long_threshold':threshold,
        'calibration_macro_f1':best[0],
        'fixed_ensemble_comparison_half':score(hold,decide(baseline[hold],.35)),
        'ordinal_default_comparison_half':score(hold,ordinal[hold].argmax(1)),
        'candidate_comparison_half':score(hold,decide(candidate,threshold)),
        'note':'Development validation used repeatedly; test labels not accessed.'}
np.savez_compressed(OUT/'validation_predictions.npz',sample_ids=main.sample_id.iloc[valid].to_numpy(dtype=str),probabilities=ordinal)
(OUT/'metrics.json').write_text(json.dumps(result,indent=2))
print('B17_ORDINAL_COMPLETE',json.dumps(result),flush=True)
