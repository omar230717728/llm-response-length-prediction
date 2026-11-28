"""Compare B+D against B+C on validation using the already-fixed blend rule.

No fitting, weight/threshold search, or test prediction access.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/model_d_evaluation'
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = {
    'B_tree': ROOT / 'model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz',
    'B_neural': ROOT / 'model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz',
    'C_epoch2': ROOT / 'epoch2/validation_epoch_2.npz',
    'D': ROOT / 'model D/validation_epoch_3.npz',
}
probabilities = {}
provenance = {}
for name, path in SOURCES.items():
    with np.load(path) as z:
        if not probabilities:
            sample_ids, y = z['sample_ids'], z['labels']
        else:
            assert np.array_equal(sample_ids, z['sample_ids']), f'Sample IDs/order differ: {name}'
            assert np.array_equal(y, z['labels']), f'Labels differ: {name}'
        p = z['probabilities']
        assert p.shape == (208508, 3) and np.isfinite(p).all()
        assert (p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(1), 1, atol=1e-6)
        probabilities[name] = p
    provenance[name] = {'path': str(path.relative_to(ROOT)),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
assert len(np.unique(sample_ids)) == len(sample_ids) == 208508
assert np.array_equal(np.bincount(y, minlength=3), [148605, 59047, 856])


def decide(p):
    pred = p[:, :2].argmax(1)
    pred[p[:, 2] >= .275] = 2
    return pred


def metrics(labels, pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, pred, labels=[0, 1, 2], zero_division=0)
    return {'rows': len(labels), 'accuracy': float(accuracy_score(labels, pred)),
            'macro_f1': float(f1.mean()), 'balanced_accuracy': float(recall.mean()),
            'class_f1': f1.tolist(), 'precision': precision.tolist(), 'recall': recall.tolist(),
            'class_support': support.tolist(),
            'confusion_matrix': confusion_matrix(labels, pred, labels=[0, 1, 2]).tolist()}


d_history = json.loads((ROOT / 'model D/metrics.json').read_text())
d_record = d_history[-1]
assert d_record['epoch'] == 3 and d_record['experiment']['name'] == 'C09_moderate_classweights'
d_standalone = metrics(y, probabilities['D'].argmax(1))
for key in ('accuracy', 'macro_f1', 'balanced_accuracy', 'class_f1', 'precision', 'recall', 'confusion_matrix'):
    assert np.allclose(d_standalone[key], d_record['model'][key], atol=1e-10), key

b = .5 * probabilities['B_tree'] + .5 * probabilities['B_neural']
bc = .5 * b + .5 * probabilities['C_epoch2']
bd = .5 * b + .5 * probabilities['D']
pred_bc, pred_bd = decide(bc), decide(bd)
comparison = np.random.default_rng(114).permutation(len(y))[len(y)//2:]
splits = {'full_validation': np.arange(len(y)), 'same_comparison_half': comparison}
results = {}
for split, idx in splits.items():
    m_bc, m_bd = metrics(y[idx], pred_bc[idx]), metrics(y[idx], pred_bd[idx])
    results[split] = {
        'B+C': m_bc, 'B+D': m_bd,
        'delta_percentage_points': {
            'accuracy': 100 * (m_bd['accuracy'] - m_bc['accuracy']),
            'macro_f1': 100 * (m_bd['macro_f1'] - m_bc['macro_f1']),
            'class_f1': (100 * (np.array(m_bd['class_f1']) - np.array(m_bc['class_f1']))).tolist(),
        },
        'changed_predictions': int((pred_bc[idx] != pred_bd[idx]).sum()),
        'errors_corrected': int(((pred_bc[idx] != y[idx]) & (pred_bd[idx] == y[idx])).sum()),
        'correct_predictions_lost': int(((pred_bc[idx] == y[idx]) & (pred_bd[idx] != y[idx])).sum()),
    }
assert np.isclose(results['full_validation']['B+C']['macro_f1'], .6618086696075857, atol=1e-12)
previous = json.loads((ROOT / 'reports/model_c_evaluation/model_b_c_blend_check.json').read_text())
assert np.isclose(results['same_comparison_half']['B+C']['macro_f1'],
                  previous['comparison_candidate']['macro_f1'], atol=1e-12)

output = {
    'rule': 'For each blend use 0.5*B + 0.5*C_or_D; long threshold 0.275, otherwise choose short/medium argmax.',
    'parameters_changed_for_comparison': False,
    'D_standalone_verified': d_standalone,
    'comparisons': results, 'sources': provenance,
    'limitations': 'Repeated development validation; even the comparison half was used during component training/selection. No test data accessed. This fixed-rule comparison does not establish the best achievable separately calibrated B+D configuration or statistical significance.',
}
(OUT / 'b_d_vs_b_c_validation.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
table = []
for split, result in results.items():
    for name in ('B+C', 'B+D'):
        m = result[name]
        table.append({'split': split, 'model': name, 'rows': m['rows'], 'accuracy': m['accuracy'],
                      'macro_f1': m['macro_f1'], 'short_f1': m['class_f1'][0],
                      'medium_f1': m['class_f1'][1], 'long_f1': m['class_f1'][2],
                      'long_precision': m['precision'][2], 'long_recall': m['recall'][2]})
pd.DataFrame(table).to_csv(OUT / 'b_d_vs_b_c_validation.csv', index=False)

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, categories, keys in [(axes[0], ['Accuracy', 'Macro F1'], ['accuracy', 'macro_f1']),
                              (axes[1], ['Short', 'Medium', 'Long'], None)]:
    for i, (name, color) in enumerate([('B+C', '#279382'), ('B+D', '#7454A3')]):
        m = results['full_validation'][name]
        values = np.array([m[k] for k in keys] if keys else m['class_f1']) * 100
        bars = ax.bar(np.arange(len(categories)) + (i-.5)*.34, values, width=.33,
                      label=name, color=color)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    ax.set(xticks=np.arange(len(categories)), xticklabels=categories, ylim=(0, 105), ylabel='Score (%)')
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper right')
axes[0].set_title('Overall validation scores')
axes[1].set_title('Validation F1 by response length')
fig.text(.5, .015, 'Same 208,508 validation examples; fixed 50/50 blends and long threshold 0.275. No test evaluation.',
         ha='center', fontsize=9, color='#555555')
fig.tight_layout(rect=(0,.06,1,1))
fig.savefig(OUT / 'b_d_vs_b_c_validation.png', dpi=180, bbox_inches='tight')
fig.savefig(OUT / 'b_d_vs_b_c_validation.pdf', bbox_inches='tight')
plt.close(fig)
print(json.dumps(results, indent=2))
