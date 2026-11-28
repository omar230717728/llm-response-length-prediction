"""Evaluate C10 repaired inputs under the already selected B+C decision rule.

Validation only. No calibration, threshold search, training, or test access.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/model_c_evaluation'
paths = {
    'tree': ROOT / 'model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz',
    'neural': ROOT / 'model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz',
    'C_original': ROOT / 'epoch2/validation_epoch_2.npz',
    'C_repaired': ROOT / 'model_c_input_repair_validation/validation_predictions.npz',
}
arrays = {}
for name, path in paths.items():
    with np.load(path) as z:
        if not arrays:
            ids, y = z['sample_ids'], z['labels']
        else:
            assert np.array_equal(ids, z['sample_ids']), f'Sample IDs/order differ: {name}'
            assert np.array_equal(y, z['labels']), f'Labels differ: {name}'
        arrays[name] = z['probabilities']
        assert arrays[name].shape == (208508, 3)
        assert np.isfinite(arrays[name]).all()
        assert np.allclose(arrays[name].sum(1), 1, atol=1e-6)
assert len(np.unique(ids)) == len(ids)
manifest = json.loads((ROOT / 'model_c_input_repair_validation/input_repair_manifest.json').read_text())
assert manifest['rows'] == len(ids) and manifest['split'] == 'validation'
reported = json.loads((ROOT / 'model_c_input_repair_validation/metrics.json').read_text())


def measures(truth, predictions):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=[0, 1, 2], zero_division=0)
    return {'rows': len(truth), 'accuracy': float(accuracy_score(truth, predictions)),
            'macro_f1': float(f1.mean()), 'class_f1': f1.tolist(),
            'precision': precision.tolist(), 'recall': recall.tolist(),
            'class_support': support.tolist(),
            'confusion_matrix': confusion_matrix(truth, predictions, labels=[0, 1, 2]).tolist()}


standalone = measures(y, arrays['C_repaired'].argmax(1))
for field in ('accuracy', 'macro_f1', 'class_f1', 'precision', 'recall', 'confusion_matrix'):
    assert np.allclose(standalone[field], reported[field], atol=1e-10), field
b = .5 * arrays['tree'] + .5 * arrays['neural']
results = {}
for name in ('C_original', 'C_repaired'):
    p = .5 * b + .5 * arrays[name]
    pred = p[:, :2].argmax(1)
    pred[p[:, 2] >= .275] = 2
    results[name] = {'full_validation': measures(y, pred)}
    comparison = np.random.default_rng(114).permutation(len(y))[len(y)//2:]
    results[name]['same_comparison_half'] = measures(y[comparison], pred[comparison])
assert np.isclose(results['C_original']['full_validation']['macro_f1'], .6618086696075857, atol=1e-12)
output = {'rule': 'Fixed 0.5*B + 0.5*C probabilities; predict long if probability >= 0.275, else short/medium argmax.',
          'parameter_search_performed': False,
          'reported_C10_standalone_verified': standalone,
          'results': results,
          'limitations': 'Development validation was repeatedly used for model selection. C10 changes input formatting for an unchanged checkpoint. No test predictions accessed; a gain would need independent confirmation.'}
(OUT / 'c10_blend_comparison.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
print(json.dumps(results, indent=2))
