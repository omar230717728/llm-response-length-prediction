"""Paste into ONE cell after the completed LightGBM cell, in the same session."""
def run_history_experiment():
    import gc
    import json
    import re
    from functools import lru_cache
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import lightgbm as lgb
    import tiktoken
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    required = ('features', 'train', 'valid', 'labels', 'main', 'prob')
    missing = [k for k in required if k not in globals()]
    assert not missing, 'Run the original LightGBM cell first; missing: ' + str(missing)
    base = globals()['features']
    tr, va = globals()['train'], globals()['valid']
    target = globals()['labels']
    baseline = globals()['prob'].copy()
    ids = globals()['main'].sample_id.to_numpy()
    assert base.shape == (len(ids), 814), 'Expected original 814-column LightGBM features.'
    assert baseline.shape == (len(va), 3)
    out = Path('/kaggle/working/model_b_history')
    out.mkdir(exist_ok=True)
    source = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks/examples.parquet')
    tokenizer = tiktoken.get_encoding('cl100k_base')

    @lru_cache(maxsize=4096)
    def count(text):
        return len(tokenizer.encode_ordinary(text))

    patterns = [re.compile(p, re.I) for p in (
        r'\b(continue|keep going|go on|carry on|next part)\b',
        r'\b(expand|elaborate|more detail|explain further|longer)\b',
        r'\b(shorten|summarize|summarise|shorter|more concise|briefly)\b')]
    columns = ['has_previous_answer', 'previous_answer_tokens',
               'mean_previous_answer_tokens', 'max_previous_answer_tokens',
               'previous_answer_count', 'continue_cue', 'expand_cue', 'shorten_cue']
    extra = np.zeros((len(ids), len(columns)), dtype=np.float32)
    cursor = 0
    print('HISTORY_FEATURES_START', len(ids), flush=True)
    for batch in pq.ParquetFile(source).iter_batches(batch_size=2048, columns=[
            'sample_id', 'history_messages', 'current_prompt']):
        records = batch.to_pylist()
        assert np.array_equal([r['sample_id'] for r in records], ids[cursor:cursor+len(records)])
        for offset, row in enumerate(records):
            # Only preceding assistant messages; target response is never read.
            lengths = [count(m['content'] or '') for m in (row['history_messages'] or [])
                       if m['role'] == 'assistant']
            extra[cursor+offset] = [bool(lengths), lengths[-1] if lengths else 0,
                np.mean(lengths) if lengths else 0, max(lengths, default=0), len(lengths),
                *[bool(p.search(row['current_prompt'] or '')) for p in patterns]]
        cursor += len(records)
        if cursor % 102400 == 0:
            print('HISTORY_FEATURES', cursor, '/', len(ids), flush=True)
    assert cursor == len(ids) and np.isfinite(extra).all()
    count.cache_clear()
    np.save(out/'history_features.npy', extra)
    (out/'feature_spec.json').write_text(json.dumps({
        'base_columns': 814, 'added_columns': columns, 'tokenizer': 'cl100k_base',
        'source': 'preceding assistant messages and current prompt only'}, indent=2))
    x = np.concatenate([base, extra], axis=1)
    del extra
    gc.collect()
    def metrics(y, pred):
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0,1,2], zero_division=0)
        return dict(accuracy=float(accuracy_score(y, pred)), macro_f1=float(f.mean()),
                    precision=p.tolist(), recall=r.tolist(), class_f1=f.tolist())
    def evaluate(pred, data):
        return 'macro_f1', metrics(data.get_label(), pred.argmax(1))['macro_f1'], True
    settings = dict(objective='multiclass', num_class=3, metric='None', learning_rate=.05,
        num_leaves=63, max_bin=127, min_data_in_leaf=100, feature_fraction=.8,
        bagging_fraction=.8, bagging_freq=1, lambda_l2=1., num_threads=4, seed=42, verbosity=-1)
    ds = lgb.Dataset(x[tr], label=target[tr])
    dv = lgb.Dataset(x[va], label=target[va], reference=ds)
    best = [-1.]
    def save_best(env):
        score = env.evaluation_result_list[0][2]
        if score > best[0]:
            best[0] = score
            env.model.save_model(str(out/'best.txt'))
    save_best.order = 20
    print('HISTORY_TRAINING_START', x.shape, flush=True)
    model = lgb.train(settings, ds, num_boost_round=600, valid_sets=[dv], feval=evaluate,
        callbacks=[save_best, lgb.early_stopping(50), lgb.log_evaluation(25)])
    model.save_model(str(out/'best.txt'), num_iteration=model.best_iteration)
    probabilities = model.predict(x[va], num_iteration=model.best_iteration)
    np.savez_compressed(out/'validation_predictions.npz', sample_ids=ids[va].astype(str),
                        labels=target[va], probabilities=probabilities)
    cal, hold = np.array_split(np.random.default_rng(42).permutation(len(va)), 2)
    def adjusted(p, t):
        pred = p[:,:2].argmax(1)
        pred[p[:,2] >= t] = 2
        return pred
    grid = np.round(np.arange(.02, .505, .005), 3)
    threshold = max(grid, key=lambda t: metrics(target[va][cal],
                    adjusted(probabilities[cal], t))['macro_f1'])
    results = {'best_iteration': model.best_iteration, 'threshold': float(threshold),
        'full_validation_default': metrics(target[va], probabilities.argmax(1)),
        'same_half_baseline_default': metrics(target[va][hold], baseline[hold].argmax(1)),
        'same_half_baseline_adjusted': metrics(target[va][hold], adjusted(baseline[hold], .2)),
        'same_half_history_default': metrics(target[va][hold], probabilities[hold].argmax(1)),
        'same_half_history_adjusted': metrics(target[va][hold], adjusted(probabilities[hold], threshold)),
        'note': 'Validation is reused for model development; this is not a final independent test.'}
    (out/'metrics.json').write_text(json.dumps(results, indent=2))
    print('HISTORY_COMPLETE', json.dumps(results), flush=True)

run_history_experiment()
