"""Development-only check of whether C adds signal to the fixed B ensemble."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

root = Path(__file__).resolve().parents[2]
paths = [root/'model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz',
         root/'model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz',
         root/'epoch2/validation_epoch_2.npz']
arrays=[]
for path in paths:
    with np.load(path) as z:
        arrays.append((z['sample_ids'],z['labels'],z['probabilities']))
assert all(np.array_equal(arrays[0][0],a[0]) and np.array_equal(arrays[0][1],a[1]) for a in arrays[1:])
y=arrays[0][1]
b=.5*arrays[0][2]+.5*arrays[1][2]
c=arrays[2][2]
rng=np.random.default_rng(114)
order=rng.permutation(len(y))
cal, comparison=order[:len(order)//2],order[len(order)//2:]

def decide(p, long_threshold):
    result=p[:,:2].argmax(1).astype(np.int8)
    result[p[:,2]>=long_threshold]=2
    return result
def metrics(idx, pred):
    prec,rec,f1,support=precision_recall_fscore_support(y[idx],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(y[idx],pred)), 'macro_f1':float(f1.mean()),
            'class_f1':f1.tolist(),'precision':prec.tolist(),'recall':rec.tolist(),
            'support':support.tolist()}

best=(-1,None,None)
for weight in np.arange(0,.51,.05):
    p=(1-weight)*b[cal]+weight*c[cal]
    for threshold in np.arange(.20,.451,.025):
        score=f1_score(y[cal],decide(p,threshold),labels=[0,1,2],average='macro',zero_division=0)
        if score>best[0]: best=(score,float(round(weight,3)),float(round(threshold,3)))
candidate=(1-best[1])*b[comparison]+best[1]*c[comparison]
result={'calibration_best':{'macro_f1':best[0],'model_c_weight':best[1], 'long_threshold':best[2]},
        'comparison_fixed_b':metrics(comparison,decide(b[comparison],.35)),
        'comparison_candidate':metrics(comparison,decide(candidate,best[2])),
        'limitation':'Validation was already used to develop both models and Model B test was previously opened. This is a development comparison, not an independent final result.'}
Path(__file__).with_name('model_b_c_blend_check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
