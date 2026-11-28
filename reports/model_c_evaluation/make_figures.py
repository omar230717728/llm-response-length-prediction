"""Build honest Model C validation figures from saved Kaggle measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
earlier = json.loads((ROOT / 'epoch2' / 'metrics.json').read_text())
latest = json.loads((HERE / 'epoch3_metrics.json').read_text())
assert [r['epoch'] for r in earlier] == [1, 2]
assert [r['epoch'] for r in latest] == [3]
rows = earlier + latest
epochs = np.array([r['epoch'] for r in rows])
baseline = rows[-1]['baseline']['macro_f1']
assert all(r['model']['class_support'] == [148605, 59047, 856] for r in rows)

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=180)
ax = axes[0]
for i, (name, color) in enumerate([('Short', '#277DA1'), ('Medium', '#F8961E'),
                                    ('Long', '#C23B22')]):
    values = [r['model']['class_f1'][i] for r in rows]
    ax.plot(epochs, values, marker='o', linewidth=2.2, color=color, label=name)
    for x, y in zip(epochs, values):
        ax.annotate(f'{y:.3f}', (x, y), xytext=(0, 8), textcoords='offset points',
                    ha='center', fontsize=8, color=color)
ax.set(xlabel='Completed epoch', ylabel='Validation F1', title='Model C by response-length class',
       xticks=epochs, ylim=(0, 1))
ax.legend(frameon=False, loc='center right')
ax.grid(alpha=.2)

ax = axes[1]
macro = [r['model']['macro_f1'] for r in rows]
ax.plot(epochs, macro, marker='o', linewidth=2.2, color='#4D6CFA', label='Model C')
ax.axhline(baseline, color='#333333', linestyle='--', linewidth=1.7,
           label=f'Model B reference ({baseline:.3f})')
for x, y in zip(epochs, macro):
    ax.annotate(f'{y:.3f}', (x, y), xytext=(0, 8), textcoords='offset points',
                ha='center', fontsize=9)
ax.set(xlabel='Completed epoch', ylabel='Validation macro F1',
       title='Model C remains below Model B', xticks=epochs, ylim=(.48, .68))
ax.legend(frameon=False, loc='lower right')
ax.grid(alpha=.2)
fig.suptitle('Same 208,508-row validation split for every epoch', y=1.02, fontsize=13)
fig.tight_layout()
fig.savefig(HERE / 'validation_f1_epochs_1_to_3.png', bbox_inches='tight')
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=180)
ax = axes[0]
train = [r['train_loss_10k_probe'] for r in rows]
valid = [r['validation_loss_10k_probe'] for r in rows]
ax.plot(epochs, train, marker='o', linewidth=2.2, color='#277DA1', label='Train')
ax.plot(epochs, valid, marker='o', linewidth=2.2, color='#C23B22', label='Validation')
for values, color, dy in [(train, '#277DA1', -15), (valid, '#C23B22', 8)]:
    for x, y in zip(epochs, values):
        ax.annotate(f'{y:.3f}', (x, y), xytext=(0, dy), textcoords='offset points',
                    ha='center', fontsize=8, color=color)
ax.set(xlabel='Completed epoch', ylabel='Cross-entropy',
       title='Fixed 10,000-row loss probes', xticks=epochs, ylim=(.19, .41))
ax.legend(frameon=False)
ax.grid(alpha=.2)

logs = [json.loads(line) for line in (HERE / 'batch_loss.jsonl').read_text().splitlines()]
t = [r for r in logs if r['kind'] == 'train']
v = [r for r in logs if r['kind'] == 'validation']
assert t and v
x = np.array([r['batch_since_resume'] for r in t])
y = np.array([r['loss'] for r in t])
window = 15
smoothed = np.convolve(y, np.ones(window) / window, mode='valid')
smooth_x = x[window - 1:]
ax = axes[1]
ax.plot(smooth_x, smoothed, color='#277DA1', linewidth=2,
        label='Online training, 15-point rolling mean')
ax.scatter([r['batch_since_resume'] for r in v], [r['loss'] for r in v],
           color='#C23B22', s=27, label='Validation, fixed 2,048 rows', zorder=3)
ax.set(xlabel='Batch since logging began', ylabel='Cross-entropy',
       title='Detailed loss measurements during continuation')
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=.2)
fig.text(.5, -.03,
         'Left: fixed probes in evaluation mode. Right: training with dropout versus a smaller validation sample; logging began after epoch 2.',
         ha='center', fontsize=9, color='#555555')
fig.tight_layout()
fig.savefig(HERE / 'training_validation_loss.png', bbox_inches='tight')
plt.close(fig)

print('Saved validation_f1_epochs_1_to_3.png and training_validation_loss.png')
