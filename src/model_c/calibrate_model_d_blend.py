"""Calibrate B+D with the same search budget and split previously used for B+C.

This is repeated development validation, not a fresh holdout or final test.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/model_d_evaluation'
paths = {
    'tree': ROOT / 'model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz',
    'neural': ROOT / 'model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz',
    'C': ROOT / 'epoch2/validation_epoch_2.npz',
    'D': ROOT / 'model D/validation_epoch_3.npz',
}
parts = {}
for name, path in paths.items():
    with np.load(path) as z:
        if not parts:
            ids, y = z['sample_ids'], z['labels']
        else:
            assert np.array_equal(ids, z['sample_ids']) and np.array_equal(y, z['labels'])
        parts[name] = z['probabilities']
assert len(y) == 208508
b = .5 * parts['tree'] + .5 * parts['neural']
order = np.random.default_rng(114).permutation(len(y))
cal, comparison = order[:len(y)//2], order[len(y)//2:]


def predict(p, threshold):
    result = p[:, :2].argmax(1)
    result[p[:, 2] >= threshold] = 2
    return result


def macro_f1(truth, predicted):
    cm = np.bincount(3 * truth + predicted, minlength=9).reshape(3, 3)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.divide(2 * cm.diagonal(), denom, out=np.zeros(3), where=denom != 0).mean())


def metrics(idx, pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y[idx], pred, labels=[0, 1, 2], zero_division=0)
    return {'rows': len(idx), 'accuracy': float(accuracy_score(y[idx], pred)),
            'macro_f1': float(f1.mean()), 'class_f1': f1.tolist(),
            'precision': precision.tolist(), 'recall': recall.tolist(), 'class_support': support.tolist()}


results, searches = {}, {}
for name in ('C', 'D'):
    best = (-1, None, None)
    trace = []
    for weight in np.arange(0, .51, .05):
        p = (1 - weight) * b[cal] + weight * parts[name][cal]
        for threshold in np.arange(.20, .451, .025):
            score = macro_f1(y[cal], predict(p, threshold))
            trace.append({'weight': float(round(weight, 3)), 'threshold': float(round(threshold, 3)), 'macro_f1': score})
            if score > best[0]:
                best = (score, float(round(weight, 3)), float(round(threshold, 3)))
    p = (1 - best[1]) * b + best[1] * parts[name]
    results['B+' + name] = {
        'selected_on_calibration': {'macro_f1': best[0], 'second_model_weight': best[1], 'long_threshold': best[2]},
        'comparison_half': metrics(comparison, predict(p[comparison], best[2])),
        'full_validation': metrics(np.arange(len(y)), predict(p, best[2])),
    }
    searches[name] = trace
original = json.loads((ROOT / 'reports/model_c_evaluation/model_b_c_blend_check.json').read_text())
assert results['B+C']['selected_on_calibration']['second_model_weight'] == .5
assert results['B+C']['selected_on_calibration']['long_threshold'] == .275
assert np.isclose(results['B+C']['comparison_half']['macro_f1'], original['comparison_candidate']['macro_f1'])
out = {'results': results, 'searches': searches,
       'protocol': 'Same seed-114 calibration/comparison split, weights 0..0.5 by 0.05, thresholds 0.2..0.45 by 0.025 for both blends. Select by calibration macro F1 only.',
       'limitation': 'Both halves were repeatedly used in development. No test predictions were read. Any gain is a development result, not a new independent test score.'}
(OUT / 'calibrated_b_d_comparison.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(results, indent=2))
