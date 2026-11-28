"""Run after LightGBM and its threshold check; no training required."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

assert prob.shape == (len(valid), 3)
rows = pd.read_parquet(DATA/'examples.parquet', columns=[
    'sample_id', 'current_prompt', 'model_id', 'response_tokens',
    'length_class', 'input_truncated']).iloc[valid].reset_index(drop=True)
pred = prob[:, :2].argmax(1)
pred[prob[:, 2] >= 0.2] = 2
rows['predicted_class'] = pred
rows['p_long'] = prob[:, 2]
rows['wrong'] = pred != rows.length_class.to_numpy()
# Use the untouched half from the threshold experiment for diagnostics.
rows = rows.iloc[hold].copy()
summary = {'rows': len(rows), 'confusion_matrix_actual_by_predicted':
           confusion_matrix(rows.length_class, rows.predicted_class,
                            labels=[0, 1, 2]).tolist()}
summary['truncation_groups'] = rows.groupby('input_truncated').agg(
    count=('wrong', 'size'), error_rate=('wrong', 'mean')).reset_index().to_dict('records')
summary['long_misses_by_length'] = {}
for lo, hi in [(769, 850), (851, 1024), (1025, 2048), (2049, 10**9)]:
    part = rows[rows.response_tokens.between(lo, hi)]
    summary['long_misses_by_length'][str((lo, hi))] = {
        'count': len(part), 'misses': int(part.wrong.sum())}
examples = []
for actual, predicted in [(2, 0), (2, 1), (0, 2), (1, 2)]:
    part = rows[(rows.length_class == actual) & (rows.predicted_class == predicted)]
    for _, r in part.sample(n=min(4, len(part)), random_state=42).iterrows():
        examples.append({'actual': actual, 'predicted': predicted,
                         'tokens': int(r.response_tokens), 'model': r.model_id,
                         'truncated': bool(r.input_truncated),
                         'prompt': str(r.current_prompt)[:1200]})
summary['error_examples'] = examples
rows.drop(columns='current_prompt').to_parquet(OUT/'audit_predictions.parquet', index=False)
(OUT/'error_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('ERROR_AUDIT', json.dumps(summary), flush=True)
