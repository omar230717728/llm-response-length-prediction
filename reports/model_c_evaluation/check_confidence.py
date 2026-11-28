"""Descriptive validation coverage for the fixed blend; no threshold is selected here."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

root=Path(__file__).resolve().parents[2]
paths=[root/'model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz',
       root/'model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz',
       root/'epoch2/validation_epoch_2.npz']
arrays=[]
for path in paths:
    with np.load(path) as z:
        arrays.append((z['sample_ids'],z['labels'],z['probabilities']))
assert all(np.array_equal(arrays[0][0],a[0]) and np.array_equal(arrays[0][1],a[1]) for a in arrays[1:])
y=arrays[0][1]
b=.5*arrays[0][2]+.5*arrays[1][2]
p=.5*b+.5*arrays[2][2]
pred=p[:,:2].argmax(1)
pred[p[:,2]>=.275]=2
confidence=p[np.arange(len(p)),pred]
order=np.argsort(-confidence)
rows=[]
for fraction in (1,.9,.8,.7,.5):
    idx=order[:round(len(order)*fraction)]
    rows.append({'coverage':fraction,'rows':len(idx),
                 'accuracy':float(accuracy_score(y[idx],pred[idx])),
                 'macro_f1':float(f1_score(y[idx],pred[idx],labels=[0,1,2],average='macro',zero_division=0)),
                 'long_support':int((y[idx]==2).sum())})
result={'validation_confidence_summary':rows,
        'limitation':'Confidence ranking is descriptive on the repeatedly used validation set; no calibrated guarantee or independent test coverage.'}
Path(__file__).with_name('confidence_summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
