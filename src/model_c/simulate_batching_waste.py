"""Offline static output-padding simulation; not a GPU speed benchmark.

Fixed before inspecting outcomes: 256-request pools per target LLM; batch sizes
8, 16 and 32 (32 primary); five random queue seeds; all 213,156 test examples.
No fitting, cutoff tuning, example filtering, or token-length clipping.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--output-cap', type=int, default=None,
                    help='Explicit hypothetical output cap for a sensitivity scenario; keeps all rows.')
args = parser.parse_args()
if args.output_cap is not None:
    assert args.output_cap > 0
OUT = ROOT / 'reports/model_c_evaluation/batching_simulation'
if args.output_cap is not None:
    OUT = OUT / f'cap_{args.output_cap}'
OUT.mkdir(parents=True, exist_ok=True)
POOL = 256
BATCH_SIZES = (8, 16, 32)
SEEDS = (11, 29, 47, 71, 97)
METHODS = ('FIFO', 'Input length', 'Model B', 'Model C', 'B+C blend', 'Oracle length')

frame = pd.read_parquet(ROOT / 'data/processed/examples.parquet', columns=[
    'sample_id', 'model_id', 'split', 'prompt_tokens', 'history_tokens', 'response_tokens'])
frame = frame.loc[frame.split.eq('test')].reset_index(drop=True)
with np.load(ROOT / 'model C/model_b_c_test_predictions.npz') as z:
    assert np.array_equal(frame.sample_id.to_numpy(dtype=str), z['sample_ids'])
    b, c, blend = z['b_probabilities'], z['c_probabilities'], z['blend_probabilities']
assert len(frame) == 213156
raw_lengths = frame.response_tokens.to_numpy(dtype=np.int64)
assert (raw_lengths >= 0).all()
lengths = raw_lengths if args.output_cap is None else np.minimum(raw_lengths, args.output_cap)
scores = {
    'Input length': frame.prompt_tokens.to_numpy(dtype=np.float64) + frame.history_tokens.to_numpy(dtype=np.float64),
    'Model B': b[:, 1] + 2 * b[:, 2],
    'Model C': c[:, 1] + 2 * c[:, 2],
    'B+C blend': blend[:, 1] + 2 * blend[:, 2],
    'Oracle length': lengths,
}
assert all(np.isfinite(s).all() for s in scores.values())
model_ids = frame.model_id.to_numpy()
groups = {name: np.flatnonzero(model_ids == name) for name in sorted(frame.model_id.unique())}
total_useful = int(lengths.sum())


def slots_for(order, batch_size):
    values = lengths[order]
    complete = len(values) // batch_size * batch_size
    slots = int(values[:complete].reshape(-1, batch_size).max(axis=1).sum() * batch_size) if complete else 0
    if complete < len(values):
        slots += int(values[complete:].max()) * (len(values) - complete)
    return slots


per_model = []
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    for name, idx in groups.items():
        queue = rng.permutation(idx)
        totals = {(batch, method): 0 for batch in BATCH_SIZES for method in METHODS}
        for start in range(0, len(queue), POOL):
            pool = queue[start:start + POOL]
            orders = {'FIFO': pool}
            for method, score in scores.items():
                orders[method] = pool[np.argsort(score[pool], kind='stable')]
            for batch in BATCH_SIZES:
                for method, order in orders.items():
                    totals[batch, method] += slots_for(order, batch)
        useful = int(lengths[idx].sum())
        for (batch, method), slots in totals.items():
            per_model.append({'seed': seed, 'model_id': name, 'rows': len(idx),
                              'batch_size': batch, 'method': method,
                              'useful_tokens': useful, 'allocated_token_slots': slots,
                              'wasted_slots': slots - useful})

details = pd.DataFrame(per_model)
details.to_csv(OUT / 'per_model_results.csv', index=False)
totals = details.groupby(['seed', 'batch_size', 'method'], sort=False)[
    ['rows', 'useful_tokens', 'allocated_token_slots', 'wasted_slots']].sum().reset_index()
assert totals.rows.eq(len(frame)).all() and totals.useful_tokens.eq(total_useful).all()
assert totals.allocated_token_slots.ge(totals.useful_tokens).all()
totals['waste_fraction'] = totals.wasted_slots / totals.allocated_token_slots
fifo = totals.loc[totals.method.eq('FIFO')].set_index(['seed', 'batch_size'])
totals['saved_slots_vs_fifo'] = [
    1 - row.allocated_token_slots / fifo.loc[(row.seed, row.batch_size), 'allocated_token_slots']
    for row in totals.itertuples()]
totals['reduced_waste_vs_fifo'] = [
    1 - row.wasted_slots / fifo.loc[(row.seed, row.batch_size), 'wasted_slots']
    for row in totals.itertuples()]
totals.to_csv(OUT / 'all_runs.csv', index=False)
summary = []
for batch in BATCH_SIZES:
    for method in METHODS:
        values = totals.loc[totals.batch_size.eq(batch) & totals.method.eq(method)]
        summary.append({
            'batch_size': batch, 'method': method,
            'mean_allocated_token_slots': float(values.allocated_token_slots.mean()),
            'mean_wasted_slots': float(values.wasted_slots.mean()),
            'mean_waste_fraction': float(values.waste_fraction.mean()),
            'mean_saved_slots_vs_fifo': float(values.saved_slots_vs_fifo.mean()),
            'min_saved_slots_vs_fifo': float(values.saved_slots_vs_fifo.min()),
            'max_saved_slots_vs_fifo': float(values.saved_slots_vs_fifo.max()),
            'mean_reduced_waste_vs_fifo': float(values.reduced_waste_vs_fifo.mean()),
        })
pd.DataFrame(summary).to_csv(OUT / 'summary.csv', index=False)

result = {
    'rows': len(frame), 'target_model_count': len(groups), 'pool_size': POOL,
    'batch_sizes': BATCH_SIZES, 'primary_batch_size': 32, 'seeds': SEEDS,
    'useful_response_tokens': total_useful, 'output_cap': args.output_cap,
    'raw_rows_over_8192': int((raw_lengths > 8192).sum()),
    'raw_token_share_from_rows_over_8192': float(raw_lengths[raw_lengths > 8192].sum() / raw_lengths.sum()),
    'scenario_note': 'Original labels retained' if args.output_cap is None else 'Post-audit sensitivity scenario: simulate an output cap, retaining every row. Does not modify source labels or model scores.',
    'length_distribution': {'min': int(lengths.min()), 'median': float(np.median(lengths)),
                            'p99': float(np.quantile(lengths, .99)),
                            'p999': float(np.quantile(lengths, .999)), 'max': int(lengths.max())},
    'method': 'Shuffle queues separately per target model; sort only within identical 256-request pools. Score is P(medium)+2*P(long). Allocate each static batch len(batch)*max(actual response length) token slots.',
    'limitations': [
        'A synthetic output-padding proxy, not measured throughput, wall-clock time, memory use or GPU cost.',
        'No continuous batching, arrival-time constraints, waiting latency, predictor runtime, or conversation dependencies are modeled.',
        'Response lengths use the project tokenizer; different target LLM tokenizers can change the cost relationship.',
        'Primary analysis retains all raw lengths. Explicitly named output-cap scenarios are hypothetical sensitivity checks, not repaired data.',
        'Oracle uses unavailable actual response lengths only as a within-pool reference.',
        'Five seeds measure sensitivity to synthetic queue order, not a confidence interval for deployment benefit.',
        'Classifiers and settings were fixed before this simulation; this does not justify tuning against the previously opened test set.',
    ], 'summary': summary,
}
(OUT / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
colors = ['#8A9199', '#C6A15B', '#3973AC', '#E6902E', '#279382', '#665D9B']
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
primary = [r for r in summary if r['batch_size'] == 32]
values = np.array([r['mean_saved_slots_vs_fifo'] for r in primary]) * 100
low = values - np.array([r['min_saved_slots_vs_fifo'] for r in primary]) * 100
high = np.array([r['max_saved_slots_vs_fifo'] for r in primary]) * 100 - values
ax = axes[0]
bars = ax.barh(np.arange(len(METHODS)), values, color=colors,
               xerr=np.maximum(np.array([low, high]), 0), capsize=3)
ax.bar_label(bars, fmt='%.1f%%', padding=6, fontsize=9)
ax.set(yticks=range(len(METHODS)), yticklabels=METHODS,
       xlabel='Allocated output-token slots saved vs FIFO (%)',
       title='Batch size 32: mean and range across 5 queues')
ax.invert_yaxis()
ax.grid(axis='x', alpha=.2)
ax.set_axisbelow(True)
ax.set_xlim(min(-3, values.min() - 5), max(10, values.max() + 10))
ax = axes[1]
for i, method in enumerate(METHODS[1:]):
    r = [r for r in summary if r['method'] == method]
    ax.plot(BATCH_SIZES, [x['mean_saved_slots_vs_fifo'] * 100 for x in r],
            marker='o', label=method, color=colors[i + 1])
ax.set(xticks=BATCH_SIZES, xlabel='Static batch size', ylabel='Token slots saved vs FIFO (%)',
       title='Sensitivity to batch size')
ax.grid(alpha=.2)
ax.legend(frameon=False, fontsize=8)
fig.text(.5, .015, f'Offline static-padding simulation; 256-request pools per LLM. Output cap: {args.output_cap or "none"}. Not GPU speedup.',
         ha='center', fontsize=9, color='#555555')
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(OUT / 'batching_simulation.png', dpi=180, bbox_inches='tight')
fig.savefig(OUT / 'batching_simulation.pdf', bbox_inches='tight')
plt.close(fig)
print(json.dumps({'length_distribution': result['length_distribution'], 'primary_batch_32': primary}, indent=2))
