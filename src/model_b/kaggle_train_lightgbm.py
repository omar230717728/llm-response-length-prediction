# CELL ID: ORIGINAL_LIGHTGBM — loads 814 base features and trains the baseline tree.
"""Full-data boosted-tree Model B classifier with prompt length cues."""
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
CHUNKS = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
OUT = Path('/kaggle/working/model_b_lightgbm')
OUT.mkdir(exist_ok=True)

main = pd.read_parquet(DATA/'examples.parquet',columns=[
    'sample_id','model_id','current_prompt','length_class','split'])
numeric_frame = pd.read_parquet(DATA/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(),numeric_frame.sample_id.to_numpy())
files = sorted(CHUNKS.glob('chunk_*.npz'))
assert len(files) == 30
n = len(main)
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

train = np.flatnonzero(main.split.to_numpy() == 'train')
valid = np.flatnonzero(main.split.to_numpy() == 'validation')
labels = main.length_class.to_numpy(dtype=np.int32)
number_unit = re.compile(r'\b(\d{1,5})\s*(words?|tokens?|sentences?|paragraphs?|pages?|steps?|items?|bullet\s*points?)\b',re.I)
short_cue = re.compile(r'\b(brief|briefly|short|concise|one sentence|in a sentence|tl;dr)\b',re.I)
long_cue = re.compile(r'\b(detailed|in depth|comprehensive|step.by.step|elaborate|long answer)\b',re.I)
cue = np.zeros((n,5),dtype=np.float32)
for i,prompt in enumerate(main.current_prompt):
    text = prompt if isinstance(prompt,str) else ''
    matches = list(number_unit.finditer(text))
    if matches:
        numbers = [int(m.group(1)) for m in matches]
        cue[i,0] = np.log1p(max(numbers))
        cue[i,1] = len(matches)
        cue[i,2] = int(any(m.group(2).lower().startswith(('word','token','page')) for m in matches))
    cue[i,3] = int(bool(short_cue.search(text)))
    cue[i,4] = int(bool(long_cue.search(text)))
del main['current_prompt']

numeric_cols = [c for c in numeric_frame if c != 'sample_id']
numeric = np.log1p(numeric_frame[numeric_cols].to_numpy(dtype=np.float32))
names = sorted(main.model_id.iloc[train].unique())
name_to_col = {name:i for i,name in enumerate(names)}
models = np.zeros((n,len(names)),dtype=np.float32)
for i,name in enumerate(main.model_id):
    if name in name_to_col: models[i,name_to_col[name]] = 1
features = np.concatenate((vectors,numeric,models,cue),axis=1)
del vectors,numeric,models,cue,numeric_frame
assert np.isfinite(features).all()
print('FEATURES',features.shape,'TRAIN',len(train),'VALID',len(valid),flush=True)

dtrain = lgb.Dataset(features[train],label=labels[train],free_raw_data=True)
dvalid = lgb.Dataset(features[valid],label=labels[valid],reference=dtrain,free_raw_data=True)
def macro_f1(preds,data):
    y = data.get_label().astype(np.int32)
    predicted = np.asarray(preds).reshape(-1,3).argmax(1)
    return 'macro_f1',float(f1_score(y,predicted,average='macro',zero_division=0)),True

params = {'objective':'multiclass','num_class':3,'metric':'None','learning_rate':0.05,
          'num_leaves':63,'max_bin':127,'min_data_in_leaf':100,
          'feature_fraction':0.8,'bagging_fraction':0.8,'bagging_freq':1,
          'lambda_l2':1.0,'num_threads':4,'seed':42,'verbosity':-1}
model = lgb.train(params,dtrain,num_boost_round=600,valid_sets=[dvalid],
                  feval=macro_f1,callbacks=[lgb.early_stopping(50,first_metric_only=True),
                                            lgb.log_evaluation(25)])
prob = model.predict(features[valid],num_iteration=model.best_iteration)
pred = prob.argmax(1)
precision,recall,f1,_ = precision_recall_fscore_support(labels[valid],pred,labels=[0,1,2],zero_division=0)
result = {'best_iteration':model.best_iteration,
          'accuracy':float(accuracy_score(labels[valid],pred)),
          'macro_f1':float(f1.mean()),'precision':precision.tolist(),
          'recall':recall.tolist(),'class_f1':f1.tolist(),
          'validation_rows':len(valid),'train_rows':len(train)}
model.save_model(str(OUT/'best.txt'))
(OUT/'metrics.json').write_text(json.dumps(result,indent=2))
print('LIGHTGBM_COMPLETE',json.dumps(result),flush=True)
