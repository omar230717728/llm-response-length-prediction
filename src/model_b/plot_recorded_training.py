"""Plot only metrics recorded during the completed Model B neural training."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
history=json.loads((root/'model_b_checkpoint/resumed_20261125/model_b_neural_history/history.json').read_text())
out=root/'reports/model_b_evaluation'
out.mkdir(exist_ok=True)
epochs=[row['epoch'] for row in history]
fig,axes=plt.subplots(1,2,figsize=(10,4),dpi=160)
axes[0].plot(epochs,[row['macro_f1'] for row in history],marker='o',label='Validation macro F1')
axes[0].axvline(8,color='gray',linestyle='--',label='Selected epoch')
axes[0].set(xlabel='Epoch',ylabel='Macro F1',title='Model B validation classification')
axes[0].legend();axes[0].grid(alpha=.2)
axes[1].plot(epochs,[row['token_mae'] for row in history],marker='o',color='#d97721',label='Validation token MAE')
axes[1].axvline(8,color='gray',linestyle='--',label='Selected epoch')
axes[1].set(xlabel='Epoch',ylabel='Tokens',title='Model B validation token error')
axes[1].legend();axes[1].grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'model_b_recorded_validation_epochs.png');plt.close(fig)

# The optimizer used a constant rate; show its actual schedule rather than inventing decay.
fig,ax=plt.subplots(figsize=(7,3.7),dpi=160)
ax.plot(epochs,[3e-4]*len(epochs),marker='o',label='AdamW learning rate')
ax.set(xlabel='Epoch',ylabel='Learning rate',title='Model B learning rate (constant)')
ax.set_ylim(0,4e-4);ax.grid(alpha=.2);ax.legend()
fig.tight_layout();fig.savefig(out/'model_b_learning_rate.png');plt.close(fig)
print('RECORDED_TRAINING_GRAPHS_COMPLETE',len(history),'epochs')
