"""Rebuild the fixed B+C evaluation report from saved validation/test predictions.

No model fitting or test-threshold selection occurs here. Requires NumPy,
scikit-learn and matplotlib; does not need a GPU.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, log_loss,
                             precision_recall_fscore_support, precision_recall_curve,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports' / 'model_c_evaluation' / 'fixed_blend'
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['Short', 'Medium', 'Long']
COLORS = ['#3973AC', '#E6902E', '#279382']


def decision(probabilities, threshold):
    predictions = probabilities[:, :2].argmax(1)
    predictions[probabilities[:, 2] >= threshold] = 2
    return predictions


def metrics(labels, probabilities, predictions):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0)
    # Averaging float32 softmax outputs introduces tiny row-sum rounding errors.
    # Normalize a float64 copy only for log loss; preserve scores and decisions.
    normalized = probabilities.astype(np.float64)
    normalized /= normalized.sum(axis=1, keepdims=True)
    return {
        'rows': len(labels), 'accuracy': float(accuracy_score(labels, predictions)),
        'balanced_accuracy': float(recall.mean()), 'macro_f1': float(f1.mean()),
        'weighted_f1': float(np.average(f1, weights=support)),
        'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean()),
        'precision': precision.tolist(), 'recall': recall.tolist(),
        'class_f1': f1.tolist(), 'class_support': support.tolist(),
        'confusion_matrix': confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
        'class_average_precision': [float(average_precision_score(labels == i, probabilities[:, i])) for i in range(3)],
        'class_roc_auc': [float(roc_auc_score(labels == i, probabilities[:, i])) for i in range(3)],
        'log_loss': float(log_loss(labels, normalized, labels=[0, 1, 2])),
    }


with np.load(ROOT / 'model C' / 'model_b_c_test_predictions.npz') as saved:
    test_ids = saved['sample_ids']
    test_y = saved['labels']
    test_b = saved['b_probabilities']
    test_c = saved['c_probabilities']
    test_blend = saved['blend_probabilities']
    test_pred = saved['predictions']
assert len(test_ids) == 213156 and len(np.unique(test_ids)) == len(test_ids)
assert np.allclose(test_blend, .5 * test_b + .5 * test_c, atol=1e-7)
assert np.array_equal(decision(test_blend, .275), test_pred)
for p in (test_b, test_c, test_blend):
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1), 1, atol=1e-6)

val_sources = [
    ROOT / 'model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz',
    ROOT / 'model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz',
    ROOT / 'epoch2/validation_epoch_2.npz',
]
val_probs = []
for source in val_sources:
    with np.load(source) as z:
        if not val_probs:
            val_ids, val_y = z['sample_ids'], z['labels']
        else:
            assert np.array_equal(z['sample_ids'], val_ids)
            assert np.array_equal(z['labels'], val_y)
        val_probs.append(z['probabilities'])
assert len(val_ids) == 208508 and len(np.unique(val_ids)) == len(val_ids)
assert not set(val_ids).intersection(test_ids), 'Validation/test sample IDs overlap'
val_b = .5 * val_probs[0] + .5 * val_probs[1]
val_c = val_probs[2]
val_blend = .5 * val_b + .5 * val_c
val_pred = decision(val_blend, .275)

reports = {}
for name, vy, vp, vpred, ty, tp, tpred in [
    ('Model B', val_y, val_b, decision(val_b, .35), test_y, test_b, decision(test_b, .35)),
    ('Model C epoch 2', val_y, val_c, val_c.argmax(1), test_y, test_c, test_c.argmax(1)),
    ('B+C blend', val_y, val_blend, val_pred, test_y, test_blend, test_pred),
]:
    reports[name] = {'validation': metrics(vy, vp, vpred), 'test': metrics(ty, tp, tpred)}

original = json.loads((ROOT / 'model C/model_b_c_blend_test.json').read_text())
old_b = json.loads((ROOT / 'reports/model_b_evaluation/metrics.json').read_text())['test']
for name, reference in [('B+C blend', original), ('Model B', old_b)]:
    for metric in ('accuracy', 'macro_f1', 'class_f1', 'precision', 'recall'):
        assert np.allclose(reports[name]['test'][metric], reference[metric], atol=1e-8), (name, metric)

# The 80% coverage choice was proposed using validation before C08 test results.
# Apply the validation cutoff to test unchanged; probabilities are not calibrated.
val_conf = val_blend[np.arange(len(val_y)), val_pred]
test_conf = test_blend[np.arange(len(test_y)), test_pred]
cutoff = float(np.quantile(val_conf, .2))
selected = test_conf >= cutoff
selective = {
    'threshold_source': '20th percentile of predicted-class probability on validation',
    'threshold': cutoff, 'test_coverage': float(selected.mean()),
    'test_metrics': metrics(test_y[selected], test_blend[selected], test_pred[selected]),
    'test_class_retention': (np.bincount(test_y[selected], minlength=3) / np.bincount(test_y, minlength=3)).tolist(),
    'limitation': 'Subset performance; excluded rows still need fallback handling. Probability scores are not calibrated confidence guarantees.',
}
provenance = (
    'Blend weight 0.5 and long threshold 0.275 were selected on development validation before C08. '
    'Both components were developed using the full validation split. Model B test results were previously seen; '
    'this is a fixed-rule test evaluation on a previously opened test set, not a pristine independent replication. '
    'No weights or thresholds were selected using these C08 test predictions.'
)
output = {'models': reports, 'selective_prediction': selective, 'provenance': provenance}
(OUT / 'metrics.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
with (OUT / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['model', 'split', 'rows', 'accuracy', 'macro_f1', 'balanced_accuracy',
                     'weighted_f1', 'short_f1', 'medium_f1', 'long_f1'])
    for name, splits in reports.items():
        for split, m in splits.items():
            writer.writerow([name, split, m['rows'], m['accuracy'], m['macro_f1'],
                             m['balanced_accuracy'], m['weighted_f1'], *m['class_f1']])

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white',
                     'axes.titlepad': 14})


def finish(fig, name, note):
    fig.text(.5, .015, note, ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(OUT / f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


fig, ax = plt.subplots(figsize=(10, 5.4))
x = np.arange(3)
for i, (name, splits) in enumerate(reports.items()):
    m = splits['test']
    values = 100 * np.array([m['accuracy'], m['macro_f1'], m['class_f1'][2]])
    bars = ax.bar(x + (i - 1) * .24, values, width=.23, label=name, color=COLORS[i])
    ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
ax.set(xticks=x, xticklabels=['Accuracy', 'Macro F1', 'Long-class F1'],
       ylabel='Score (%)', ylim=(0, 100), title='Test comparison on the same 213,156 examples')
ax.legend(ncol=3, loc='upper center', frameon=False, fontsize=10)
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=.18)
finish(fig, 'test_model_comparison', 'Fixed rules from validation. Higher is better; test data was previously opened for Model B.')

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, names, keys in [(axes[0], ['Accuracy', 'Macro F1', 'Balanced accuracy'],
                         ['accuracy', 'macro_f1', 'balanced_accuracy']),
                        (axes[1], CLASSES, None)]:
    for j, (split, color) in enumerate([('validation', '#3973AC'), ('test', '#279382')]):
        m = reports['B+C blend'][split]
        values = np.array([m[k] for k in keys] if keys else m['class_f1']) * 100
        bars = ax.bar(np.arange(3) + (j - .5) * .34, values, width=.33, label=split.title(), color=color)
        ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    ax.set(xticks=np.arange(3), xticklabels=names, ylim=(0, 100), ylabel='Score (%)')
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, loc='upper right', fontsize=9)
axes[0].set_title('B+C blend: overall metrics')
axes[1].set_title('B+C blend: F1 by response length')
finish(fig, 'validation_vs_test', 'Validation: 208,508 examples. Test: 213,156 examples. Long responses remain the main weakness.')

fig, ax = plt.subplots(figsize=(7.5, 6))
cm = np.array(reports['B+C blend']['test']['confusion_matrix'])
fractions = cm / cm.sum(1, keepdims=True)
im = ax.imshow(fractions, cmap='Blues', vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f'{cm[i, j]:,}\n({fractions[i, j]:.1%})', ha='center', va='center',
                color='white' if fractions[i, j] > .6 else '#152536', fontsize=11)
ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
       xlabel='Predicted response length', ylabel='Actual response length',
       title='B+C blend: test confusion matrix')
fig.colorbar(im, ax=ax, label='Fraction within actual class', shrink=.8)
finish(fig, 'test_confusion_matrix', 'Each cell gives a count and a percentage of its actual class.')

fig, ax = plt.subplots(figsize=(9, 5))
for i, (key, name) in enumerate([('precision', 'Precision'), ('recall', 'Recall'), ('class_f1', 'F1')]):
    values = 100 * np.array(reports['B+C blend']['test'][key])
    bars = ax.bar(np.arange(3) + (i - 1) * .24, values, width=.23, label=name, color=COLORS[i])
    ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
ax.set(xticks=range(3), xticklabels=CLASSES, ylim=(0, 105), ylabel='Score (%)',
       title='B+C blend: precision, recall and F1 on test')
ax.legend(frameon=False, ncol=3, loc='upper center', fontsize=10)
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=.18)
finish(fig, 'test_class_metrics', 'Class counts: 153,266 short; 58,970 medium; 920 long. Report all classes, not accuracy alone.')

fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
for i, ax in enumerate(axes):
    precision, recall, _ = precision_recall_curve(test_y == i, test_blend[:, i])
    ap = reports['B+C blend']['test']['class_average_precision'][i]
    ax.plot(recall, precision, linewidth=2, color=COLORS[i], label=f'AP = {ap:.3f}')
    ax.axhline((test_y == i).mean(), linestyle=':', color='#777777', label='Class prevalence')
    ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.03), title=CLASSES[i])
    ax.grid(alpha=.18)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
finish(fig, 'test_precision_recall', 'One class versus the rest. Curves describe the fixed blend scores; no test threshold was selected.')

print(json.dumps({'blend_validation': reports['B+C blend']['validation'],
                  'blend_test': reports['B+C blend']['test'],
                  'model_c_test_macro_f1': reports['Model C epoch 2']['test']['macro_f1'],
                  'selective_prediction': selective}, indent=2))
