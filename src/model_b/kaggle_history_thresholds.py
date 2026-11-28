"""Run in one new cell after history training. Uses saved predictions only."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

root = Path('/kaggle/working/model_b_history')
with np.load(root/'validation_predictions.npz') as z:
    probability = z['probabilities']
    actual = z['labels'].astype(int)
calibration, comparison = np.array_split(
    np.random.default_rng(42).permutation(len(actual)), 2)
medium_score = probability[:,1] / np.maximum(probability[:,:2].sum(1), 1e-12)

def classify(indices, medium, long):
    result = (medium_score[indices] >= medium).astype(int)
    result[probability[indices,2] >= long] = 2
    return result

def fast_f1(y, p):
    matrix = np.bincount(3*y+p, minlength=9).reshape(3,3)
    denominator = matrix.sum(0)+matrix.sum(1)
    return float(np.divide(2*matrix.diagonal(), denominator,
                           out=np.zeros(3), where=denominator>0).mean())

old_long = json.loads((root/'metrics.json').read_text())['threshold']
best = (fast_f1(actual[calibration], classify(calibration,.5,old_long)), .5, old_long)
for medium in np.round(np.arange(.30,.611,.01),3):
    for long in np.round(np.arange(.10,.351,.01),3):
        score = fast_f1(actual[calibration], classify(calibration,medium,long))
        if score > best[0]:
            best = (score,float(medium),float(long))

def report(pred):
    y = actual[comparison]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y,pred,labels=[0,1,2],zero_division=0)
    return {'accuracy': float(accuracy_score(y,pred)), 'macro_f1': float(f1.mean()),
            'precision': precision.tolist(), 'recall': recall.tolist(),
            'class_f1': f1.tolist()}

result = {'calibration_macro_f1': best[0],
          'medium_threshold': best[1], 'long_threshold': best[2],
          'previous_same_half': report(classify(comparison,.5,old_long)),
          'candidate_same_half': report(classify(comparison,best[1],best[2])),
          'note': 'Repeated development validation; not independent test performance.'}
(root/'joint_threshold_candidate.json').write_text(json.dumps(result,indent=2))
print('JOINT_THRESHOLDS_COMPLETE',json.dumps(result),flush=True)
