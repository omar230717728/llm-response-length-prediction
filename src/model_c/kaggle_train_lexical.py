# CELL C02 — LEXICAL MODEL C. Run only this cell with existing Kaggle Inputs attached.
"""Train hashed word/phrase classifier and test complementarity with Model B."""
import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

DATA=Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet')
BACKUP=Path('/kaggle/input/datasets/omarbinh/model-b-today-backup-zip')
OUT=Path('/kaggle/working/model_c_lexical')
OUT.mkdir(exist_ok=True)
assert (BACKUP/'model_b_history/validation_predictions.npz').exists(), 'Attach backup Input'

frame=pd.read_parquet(DATA,columns=['sample_id','split','current_prompt','model_id','length_class'])
train=np.flatnonzero(frame.split.to_numpy()=='train')
valid=np.flatnonzero(frame.split.to_numpy()=='validation')
y=frame.length_class.to_numpy(dtype=np.int32)
assert len(train)==1059139 and len(valid)==208508
with np.load(BACKUP/'model_b_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],frame.sample_id.iloc[valid].to_numpy())
    tree=z['probabilities']
with np.load(BACKUP/'model_b_neural_history/validation_predictions.npz') as z:
    assert np.array_equal(z['sample_ids'],frame.sample_id.iloc[valid].to_numpy())
    neural=z['probabilities']
baseline=.5*tree+.5*neural
del tree,neural

vectorizer=HashingVectorizer(n_features=2**18,ngram_range=(1,2),
    alternate_sign=False,norm='l2',dtype=np.float32,strip_accents='unicode')
texts=frame.current_prompt.fillna('').astype(str).to_numpy()
models=frame.model_id.fillna('unknown').astype(str).to_numpy()
def inputs(indices):
    return [texts[i][:12000]+' __model_'+models[i].replace('-','_') for i in indices]

# The fixed development half is used for choosing a blend; the other half checks it.
cal,hold=np.array_split(np.random.default_rng(42).permutation(len(valid)),2)
X_valid=vectorizer.transform(inputs(valid))
model=SGDClassifier(loss='log_loss',alpha=1e-6,penalty='l2',
                    learning_rate='optimal',random_state=42,average=True)
classes=np.array([0,1,2])
print('C02_START',len(train),'train',len(valid),'validation',flush=True)
best_epoch,best_score,best_model=0,-1,None
for epoch in range(1,6):
    order=np.random.default_rng(42+epoch).permutation(train)
    for offset in range(0,len(order),25000):
        idx=order[offset:offset+25000]
        x=vectorizer.transform(inputs(idx))
        # Mild long emphasis; the former 15k extra long/epoch was too aggressive.
        weights=np.where(y[idx]==2,2.0,1.0)
        model.partial_fit(x,y[idx],classes=classes,sample_weight=weights)
    p=model.predict_proba(X_valid)
    pred=p.argmax(1)
    precision,recall,f1,_=precision_recall_fscore_support(
        y[valid],pred,labels=[0,1,2],zero_division=0)
    print('C02_EPOCH',epoch,'accuracy',round(float(accuracy_score(y[valid],pred)),4),
          'macro_f1',round(float(f1.mean()),4),
          'class_f1',[round(float(v),4) for v in f1],flush=True)
    calibration_score=float(f1_score(y[valid][cal],pred[cal],average='macro'))
    if calibration_score>best_score:
        best_epoch,best_score,best_model=epoch,calibration_score,copy.deepcopy(model)

model=best_model
lexical=model.predict_proba(X_valid)
def decide(p,threshold):
    pred=p[:,:2].argmax(1)
    pred[p[:,2]>=threshold]=2
    return pred
def score(rows,pred):
    precision,recall,f1,_=precision_recall_fscore_support(
        y[valid][rows],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(y[valid][rows],pred)),
            'macro_f1':float(f1.mean()),'class_f1':f1.tolist(),
            'precision':precision.tolist(),'recall':recall.tolist()}
options=[]
for weight in [0.,.1,.25,.5,.75,1.]:
    mixed=(1-weight)*baseline[cal]+weight*lexical[cal]
    for threshold in np.round(np.arange(.15,.501,.025),3):
        options.append((score(cal,decide(mixed,threshold))['macro_f1'],weight,float(threshold)))
best=max(options)
_,weight,threshold=best
candidate=(1-weight)*baseline[hold]+weight*lexical[hold]
result={'best_epoch':best_epoch,'selected_lexical_weight':weight,'selected_long_threshold':threshold,
        'calibration_macro_f1':best[0],
        'fixed_ensemble_comparison_half':score(hold,decide(baseline[hold],.35)),
        'lexical_default_comparison_half':score(hold,lexical[hold].argmax(1)),
        'candidate_comparison_half':score(hold,decide(candidate,threshold)),
        'note':'Train and validation only. Test was previously opened and not used here.'}
joblib.dump({'model':model,'vectorizer_config':vectorizer.get_params(),
             'input_rule':'current_prompt first 12000 characters plus model ID'},OUT/'model.joblib')
np.savez_compressed(OUT/'validation_predictions.npz',
    sample_ids=frame.sample_id.iloc[valid].to_numpy(dtype=str),
    labels=y[valid],probabilities=lexical)
(OUT/'metrics.json').write_text(json.dumps(result,indent=2))
print('C02_LEXICAL_COMPLETE',json.dumps(result),flush=True)
