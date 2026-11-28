"""Run after kaggle_train_lightgbm.py in the same Kaggle session."""
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

assert prob.shape == (len(valid), 3)
y = labels[valid]
rng = np.random.default_rng(42)
order = rng.permutation(len(y))
cal, hold = np.array_split(order, 2)


def predict(threshold, rows):
    p = prob[rows]
    choice = p[:, :2].argmax(axis=1)
    choice[p[:, 2] >= threshold] = 2
    return choice


grid = np.round(np.arange(0.02, 0.505, 0.005), 3)
scores = [(float(f1_score(y[cal], predict(t, cal), average='macro')),
           float(t)) for t in grid]
best_score, threshold = max(scores)


def report(rows, pred):
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        y[rows], pred, labels=[0, 1, 2], zero_division=0)
    return {'accuracy': float(accuracy_score(y[rows], pred)),
            'macro_f1': float(class_f1.mean()),
            'precision': precision.tolist(), 'recall': recall.tolist(),
            'class_f1': class_f1.tolist(),
            'predicted_long': int((pred == 2).sum()),
            'actual_long': int((y[rows] == 2).sum())}


result = {'threshold': threshold, 'calibration_score': best_score,
          'holdout_default': report(hold, prob[hold].argmax(axis=1)),
          'holdout_adjusted': report(hold, predict(threshold, hold))}
(OUT/'threshold_check.json').write_text(json.dumps(result, indent=2))
print('LIGHTGBM_THRESHOLD_CHECK', json.dumps(result), flush=True)
