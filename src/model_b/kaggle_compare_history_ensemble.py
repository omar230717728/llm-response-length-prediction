"""One new cell; compare saved neural/tree predictions without training."""
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

root = Path(os.environ.get('MODEL_B_OUTPUT_ROOT', '/kaggle/working'))
with np.load(root/'model_b_history/validation_predictions.npz') as a, np.load(
        root/'model_b_neural_history/validation_predictions.npz') as b:
    assert np.array_equal(a['sample_ids'], b['sample_ids'])
    assert np.array_equal(a['labels'], b['labels'])
    tree, neural, y = a['probabilities'], b['probabilities'], a['labels'].astype(int)
cal, hold = np.array_split(np.random.default_rng(42).permutation(len(y)), 2)

def decision(p, threshold):
    pred = p[:,:2].argmax(1)
    pred[p[:,2] >= threshold] = 2
    return pred

def score(y, pred):
    m = np.bincount(3*y+pred,minlength=9).reshape(3,3)
    den = m.sum(0)+m.sum(1)
    return float(np.divide(2*m.diagonal(),den,out=np.zeros(3),where=den>0).mean())

def metrics(pred):
    p,r,f,_ = precision_recall_fscore_support(y[hold],pred,labels=[0,1,2],zero_division=0)
    return {'accuracy':float(accuracy_score(y[hold],pred)), 'macro_f1':float(f.mean()),
            'precision':p.tolist(),'recall':r.tolist(),'class_f1':f.tolist()}

# Tune only on the calibration half. Include argmax so tuning need not force a threshold.
candidates = []
for weight in [0., .25, .5, .75, 1.]:
    p = (1-weight)*tree[cal]+weight*neural[cal]
    options = [(score(y[cal],p.argmax(1)), None)]
    for threshold in sorted(set([.205]+np.round(np.arange(.10,.61,.025),3).tolist())):
        options.append((score(y[cal],decision(p,threshold)),float(threshold)))
    value, threshold = max(options,key=lambda item:item[0])
    candidates.append({'neural_weight':weight,'long_threshold':threshold,'calibration_macro_f1':value})
chosen = max(candidates,key=lambda item:item['calibration_macro_f1'])
def evaluate(candidate):
    w,t = candidate['neural_weight'],candidate['long_threshold']
    p = (1-w)*tree[hold]+w*neural[hold]
    return metrics(p.argmax(1) if t is None else decision(p,t))
result = {'selected_on_calibration':chosen, 'selected_comparison_half':evaluate(chosen),
          'tree_tuned_comparison_half':evaluate(candidates[0]),
          'neural_tuned_comparison_half':evaluate(candidates[-1]),
          'neural_default_comparison_half':metrics(neural[hold].argmax(1)),
          'existing_tree_rule_comparison_half':metrics(decision(tree[hold],.205)),
          'calibration_candidates':candidates,
          'note':'Repeated development validation, not final independent test performance.'}
(root/'model_b_neural_history/ensemble_comparison.json').write_text(json.dumps(result,indent=2))
print('ENSEMBLE_COMPARISON_COMPLETE',json.dumps(result),flush=True)
