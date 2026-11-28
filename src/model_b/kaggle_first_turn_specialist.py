# CELL B13 — FIRST-TURN SPECIALIST. Run after restoring backup Input and corrected chunks.
"""Train on first-turn rows only; compare with fixed ensemble on held-out validation half."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

root = Path('/kaggle/working')
backup = Path('/kaggle/input/datasets/omarbinh/model-b-today-backup-zip')
source = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
chunks = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
assert (backup/'model_b_history/history_features.npy').exists(), 'Backup folders missing from Input'
main = pd.read_parquet(source/'examples.parquet',columns=['sample_id','model_id','current_prompt','length_class','split'])
num = pd.read_parquet(source/'numeric_features.parquet')
history = np.load(backup/'model_b_history/history_features.npy',mmap_mode='r')
assert np.array_equal(main.sample_id.to_numpy(),num.sample_id.to_numpy())
assert history.shape == (len(main),8)
train = np.flatnonzero((main.split.to_numpy()=='train') & (history[:,0]==0))
valid = np.flatnonzero((main.split.to_numpy()=='validation') & (history[:,0]==0))
all_valid = np.flatnonzero(main.split.to_numpy()=='validation')
assert len(train)>100000 and len(valid)>10000
base = np.empty((len(train)+len(valid),768),dtype=np.float32)
selection = np.concatenate([train,valid])
files = sorted(chunks.glob('chunk_*.npz'))
assert len(files)==30
cursor=0
for file in files:
    first,last=map(int,file.stem.split('_')[1:])
    assert first==cursor
    mask=(selection>=first)&(selection<last)
    if mask.any():
        with np.load(file) as z:
            assert np.array_equal(z['sample_ids'].astype(str),main.sample_id.iloc[first:last].to_numpy())
            base[mask]=z['embeddings'][selection[mask]-first]
    cursor=last
assert cursor==len(main)
numeric=np.log1p(num.drop(columns='sample_id').iloc[selection].to_numpy(dtype=np.float32))
names=sorted(main.model_id.iloc[train].unique())
mapping={name:i for i,name in enumerate(names)}
onehot=np.zeros((len(selection),len(names)),dtype=np.float32)
for i,name in enumerate(main.model_id.iloc[selection]):
    if name in mapping: onehot[i,mapping[name]]=1
x=np.concatenate([base,numeric,onehot],axis=1)
del base,numeric,onehot
ntrain=len(train)
y=main.length_class.to_numpy(dtype=np.int32)
ds=lgb.Dataset(x[:ntrain],label=y[train])
dv=lgb.Dataset(x[ntrain:],label=y[valid],reference=ds)
def eval_f1(pred,data):
    return 'macro_f1',float(f1_score(data.get_label(),pred.argmax(1),average='macro')),True
params={'objective':'multiclass','num_class':3,'metric':'None','learning_rate':.05,
        'num_leaves':63,'max_bin':127,'min_data_in_leaf':100,'feature_fraction':.8,
        'bagging_fraction':.8,'bagging_freq':1,'lambda_l2':1.,'num_threads':4,
        'seed':42,'verbosity':-1}
model=lgb.train(params,ds,num_boost_round=600,valid_sets=[dv],feval=eval_f1,
                callbacks=[lgb.early_stopping(50),lgb.log_evaluation(25)])
p=model.predict(x[ntrain:],num_iteration=model.best_iteration)
with np.load(backup/'model_b_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],main.sample_id.iloc[all_valid].to_numpy())
    tree=z['probabilities']
with np.load(backup/'model_b_neural_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],main.sample_id.iloc[all_valid].to_numpy())
    neural=z['probabilities']
baseline=.5*tree+.5*neural
position=np.searchsorted(all_valid,valid)
assert np.array_equal(all_valid[position],valid)
base_p=baseline[position]
perm=np.random.default_rng(42).permutation(len(valid))
cal,hold=np.array_split(perm,2)
def decide(prob,threshold=.35):
    pred=prob[:,:2].argmax(1)
    pred[prob[:,2]>=threshold]=2
    return pred
weights=[0.,.25,.5,.75,1.]
chosen=max(weights,key=lambda w:f1_score(y[valid][cal],decide((1-w)*base_p[cal]+w*p[cal]),average='macro'))
def report(pred):
    precision,recall,f1,_=precision_recall_fscore_support(y[valid][hold],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(y[valid][hold],pred)),
            'macro_f1':float(f1.mean()),'class_f1':f1.tolist()}
result={'train_rows':len(train),'validation_first_turn_rows':len(valid),
        'best_iteration':model.best_iteration,'selected_specialist_weight':chosen,
        'baseline_first_turn':report(decide(base_p[hold])),
        'candidate_first_turn':report(decide((1-chosen)*base_p[hold]+chosen*p[hold])),
        'note':'Repeated development validation; no test data used.'}
out=root/'model_b_first_turn'
out.mkdir(exist_ok=True)
model.save_model(str(out/'best.txt'))
(out/'metrics.json').write_text(json.dumps(result,indent=2))
print('FIRST_TURN_SPECIALIST_COMPLETE',json.dumps(result),flush=True)
