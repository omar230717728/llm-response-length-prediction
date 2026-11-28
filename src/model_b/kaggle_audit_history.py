"""Run in a new Kaggle cell after HISTORY_COMPLETE; uses saved outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

audit_dir = Path('/kaggle/working/model_b_history')
audit_main = pd.read_parquet(
    '/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet',
    columns=['sample_id','split','model_id','input_truncated','response_tokens'])
audit_valid = np.flatnonzero(audit_main.split.to_numpy() == 'validation')
audit_rows = audit_main.iloc[audit_valid].reset_index(drop=True)
with np.load(audit_dir/'validation_predictions.npz') as saved:
    assert np.array_equal(saved['sample_ids'], audit_rows.sample_id.to_numpy())
    audit_prob = saved['probabilities']
    audit_y = saved['labels']
audit_features = np.load(audit_dir/'history_features.npy', mmap_mode='r')
audit_history = audit_features[audit_valid,0] > 0
audit_threshold = json.loads((audit_dir/'metrics.json').read_text())['threshold']
audit_pred = audit_prob[:,:2].argmax(1)
audit_pred[audit_prob[:,2] >= audit_threshold] = 2
_, audit_half = np.array_split(np.random.default_rng(42).permutation(len(audit_y)), 2)
audit_mask = np.zeros(len(audit_y), dtype=bool)
audit_mask[audit_half] = True

def audit_score(mask):
    mask = mask & audit_mask
    y, p = audit_y[mask], audit_pred[mask]
    precision, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=[0,1,2], zero_division=0)
    return {'rows': int(mask.sum()), 'accuracy': float((y == p).mean()) if len(y) else None,
            'macro_f1': float(f1.mean()), 'class_f1': f1.tolist(),
            'class_support': support.tolist(),
            'confusion_matrix': confusion_matrix(y,p,labels=[0,1,2]).tolist()}

audit_booster = lgb.Booster(model_file=str(audit_dir/'best.txt'))
audit_gain = audit_booster.feature_importance(importance_type='gain')
audit_names = json.loads((audit_dir/'feature_spec.json').read_text())['added_columns']
audit_result = {
    'note': 'Development validation only. Tree gain is an association, not causal feature benefit.',
    'groups': {'first_turn': audit_score(~audit_history),
               'has_previous_answer': audit_score(audit_history),
               'truncated': audit_score(audit_rows.input_truncated.to_numpy()),
               'not_truncated': audit_score(~audit_rows.input_truncated.to_numpy())},
    'added_feature_gain_fraction': {name: float(audit_gain[814+i]/max(audit_gain.sum(),1))
                                    for i,name in enumerate(audit_names)},
    'models': {str(name): audit_score(audit_rows.model_id.to_numpy() == name)
               for name in audit_rows.model_id.value_counts().head(10).index}}
(audit_dir/'diagnostics.json').write_text(json.dumps(audit_result,indent=2))
print('HISTORY_DIAGNOSTICS', json.dumps(audit_result), flush=True)
