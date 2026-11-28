"""Quick, reproducible development check; test data is never read."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

root = Path(__file__).resolve().parents[2]
with np.load(root / 'epoch2' / 'validation_epoch_2.npz') as z:
    p = z['probabilities']
    y = z['labels']
assert p.shape == (208508, 3) and y.shape == (208508,)
rng = np.random.default_rng(114)
order = rng.permutation(len(y))
cal, comparison = order[:len(order)//2], order[len(order)//2:]

def decide(prob, medium_threshold, long_threshold):
    pred = np.zeros(len(prob), dtype=np.int8)
    pred[prob[:, 1] >= medium_threshold] = 1
    pred[prob[:, 2] >= long_threshold] = 2
    return pred

best = (-1, None, None)
for medium in np.arange(.30, .66, .025):
    for long in np.arange(.025, .401, .025):
        pred = decide(p[cal], medium, long)
        score = f1_score(y[cal], pred, labels=[0, 1, 2], average='macro', zero_division=0)
        if score > best[0]:
            best = (score, float(round(medium, 3)), float(round(long, 3)))

def report(indices, pred):
    prec, rec, f1, support = precision_recall_fscore_support(
        y[indices], pred, labels=[0, 1, 2], zero_division=0)
    return {'accuracy':float(accuracy_score(y[indices], pred)),
            'macro_f1':float(f1.mean()), 'class_f1':f1.tolist(),
            'precision':prec.tolist(), 'recall':rec.tolist(),
            'support':support.tolist()}

result = {'selected_on_calibration':{'macro_f1':best[0], 'medium_threshold':best[1],
                                     'long_threshold':best[2]},
          'comparison_default':report(comparison, p[comparison].argmax(1)),
          'comparison_adjusted':report(comparison, decide(p[comparison], best[1], best[2])),
          'limitations':'Model C epoch 2 was already selected using full validation; comparison half is not an independent test.'}
path = Path(__file__).with_name('epoch2_threshold_check.json')
path.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
