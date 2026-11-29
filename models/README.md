# Model map

The model folders explain how each result was produced. The original historical scripts remain under `src/` so file moves do not change the runs they document.

| Model | Role | Training / evaluation entry points | Selected checkpoint |
|---|---|---|---|
| [A](model_a/README.md) | Engineered features, LightGBM/XGBoost classifiers and token regressors | `models/model_a/train.py`, `validate.py`, `test.py` | Native boosters to add under `artifacts/model_a/` |
| [B](model_b/README.md) | Frozen DistilBERT plus history tree/head | `src/model_b/` | `model_b_today_backup.zip` |
| [C](model_c/README.md) | Fine-tuned DistilBERT | `src/model_c/kaggle_finetune_distilbert.py` | `epoch2/best.pt` |
| [D](model_d/README.md) | Weighted continuation of C | `src/model_c/kaggle_moderate_classweights.py` | `model D/best.pt` |

The selected published rule is B+C. `src/model_c/report_fixed_blend.py` rebuilds its metrics and plots from saved predictions; see [reproduction instructions](../docs/reproduce.md). The existing Kaggle scripts are research records with historical input paths, not a single new-prompt prediction interface.
