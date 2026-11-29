# Predicting the length of an LLM's next response

Before an LLM generates its next answer, this project predicts whether that answer will be **short (1–256 tokens)**, **medium (257–768)**, or **long (769+)**. Inputs are the current user prompt, preceding conversation, and target LLM identity. We count labels with `cl100k_base` consistently across models; these are project length classes, not native billing-token counts. Length is uncertain even for repeated prompts. [Robust Length Prediction](https://arxiv.org/abs/2604.07931) studies prompt-conditioned length distributions, while [Scout Before You Route](https://arxiv.org/abs/2611.09028) studies frozen-model representations for routing. Our task, class boundaries, and methods are our own; we do not claim to reproduce either paper.

## Dataset and evaluation

We processed [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), revision `200748d9d3cddcc9d782887541057aca0b18c5da`, into **1,480,803 English response examples** from 1,000,000 source conversations. Features are available before the target response. Conversation/duplicate grouping defines the splits and avoids splitting related examples. [Preparation code](src/data/prepare_data.py), [data report](reports/data_report.md), and [manifest](data/processed/manifest.json) give exclusions, tokenizer, counts, and checks.

| Split | Rows | Short | Medium | Long |
|---|---:|---:|---:|---:|
| Train | 1,059,139 | 769,945 | 284,355 | 4,839 |
| Validation | 208,508 | 148,605 | 59,047 | 856 |
| Test | 213,156 | 153,266 | 58,970 | 920 |

Long examples are rare. The largest counted response is 738,447 tokens; we did not quietly delete long outliers. **Macro F1** is the principal classification measure because accuracy alone can hide weak medium and long recognition. We also report class precision/recall/F1/support, balanced and weighted F1, confusion matrices, and available loss and token-error metrics.

### What the 2026 literature tells us

The [ICLR 2026 paper *Predicting LLM Output Length via Entropy-Guided Representations*](https://openreview.net/pdf/62f6d908276be0e9c92640f90b3d762ef1f873ea.pdf) describes stochastic one-to-many generation and uses the target model's prefill information and progressive predictions. [*Robust Length Prediction*](https://arxiv.org/abs/2604.07931) reports that even a fixed model and decoding setup can produce a distribution of lengths for one prompt, motivating repeated generations and distribution-aware targets. [*On the Fundamental Limits of Prefill-Based Decoding Length Prediction*](https://arxiv.org/abs/2610.40541) derives bounds for prefill-based methods under its assumptions and finds that model, data, and sampling changes can change benchmark difficulty. The [ICML 2026 paper *Beyond Prediction*](https://proceedings.mlr.press/v306/li26n.html) shows why length-driven scheduling can be fragile under workload shifts and motivates our separate batching analysis. These results explain why the task deserves careful evaluation; **none proves an F1 ceiling for our particular 25-model, three-class dataset**.

[*Scout Before You Route*](https://arxiv.org/abs/2611.09028) predicts candidate-model length using a small frozen model's prefill representations. It motivated our frozen-representation probes, including Qwen3. Our selected B uses a frozen DistilBERT encoder and history features instead; we did not reproduce Scout's architecture, benchmarks, or routing savings.

## Models and training

## Model A — Classical Feature-Engineered Predictors

Model A predicts LLM output length **without text vectors or neural embeddings** (no TF-IDF, no DistilBERT). Instead, it relies on 41 deterministic pre-response engineered features plus target `model_id` metadata, evaluated on the exact shared `lmsys/lmsys-chat-1m` split ([data manifest](data/processed/manifest.json)) and `cl100k_base` length boundaries: **short (1–256)**, **medium (257–768)**, and **long (769+)**.

All feature transformations, scalers, PCA projections, early stopping, and post-hoc class multipliers were selected strictly on `train` and `validation` (`1,059,139` / `208,508` rows). The held-out `test` split (`213,156` rows) was evaluated after these configurations were fixed.

### 1. Feature Engineering (Zero Leakage)

Starting from the 15 shared base features in `numeric_features.parquet` (dropping the duplicate `previous_turn_count == turn_index` column), `models/model_a/features.py` extracts 26 additional pre-response features from `current_prompt` in memory-safe batches:

* **Explicit length constraints (regex):** `has_exp_len`, `exp_len_val` (capped at 10,000), `exp_len_words`, `exp_len_paras` (e.g., *"in 500 words"*, *"3 paragraphs"*).
* **Prompt task-intent counts:** `intent_code`, `intent_creative`, `intent_explain`, `intent_list`, `intent_short_qa`, `intent_summarize`, `intent_math`, `intent_roleplay`.
* **Prompt-level structure & ratios:** `p_char_len`, `p_word_cnt`, `p_line_cnt`, `p_qmark_cnt`, `p_upper_ratio`, `p_digit_ratio`, `p_has_code_fence`, `p_has_url`, `p_starts_wh`, `p_starts_imp`, `total_input_tokens`, `hist_to_prompt_ratio`, `is_first_turn`, `prompt_tokens_per_word`.
* **Target LLM identity:** `model_id` (25 LLMs; one-hot encoded for linear/bagging models, native categorical for LightGBM/XGBoost).

Adding these domain features immediately lifted linear models without changing the algorithm: Logistic Regression validation Macro F1 rose from **0.3995 $\rightarrow$ 0.4763**, and log-target Ridge MAE dropped from **116.87 $\rightarrow$ 106.89** tokens.

### 2. Experimental Progression

To test course methods systematically, we progressed from constant baselines to linear models, SVM, PCA dimensionality reduction, Bagging (Random Forest), AdaBoost, Gradient Boosted Trees (XGBoost / LightGBM), and calibrated blending with validation multiplier tuning.

#### 2.1 Classification Progression

![Model A Classification Progression](models/model_a/figures/progression_classification_val.png)

| Stage / Model | Features | Imbalance Strategy | Val Accuracy | Val Macro F1 | Long Recall | Fit Time (s) |
|---|---|---|---:|---:|---:|---:|
| A0: Majority Baseline | None | None | 0.7127 | 0.2774 | 0.0000 | 0.2 |
| A1: Logistic Regression | 15 base + `model_id` | Unweighted | 0.7303 | 0.3888 | 0.0000 | 71.3 |
| A1: Logistic Regression | 15 base + `model_id` | `balanced` | 0.5588 | 0.3995 | 0.6776 | 137.2 |
| A1+: Linear SVM (`LinearSVC`) | 41 eng + `model_id` | Unweighted | 0.7632 | 0.4341 | 0.0023 | 66.8 |
| A4: Random Forest (Bagging) | 41 eng + `model_id` | Unweighted | 0.7773 | 0.4369 | 0.0000 | 97.1 |
| A4: AdaBoost (`max_depth=3`, 250k) | 41 eng + `model_id` | None | 0.7624 | 0.4604 | 0.0093 | 132.8 |
| A1+: Logistic Regression | 41 eng + `model_id` | Unweighted | 0.7685 | 0.4763 | 0.0456 | 187.7 |
| A1+: Linear SVM (`LinearSVC`) | 41 eng + `model_id` | `balanced` | 0.7476 | 0.4897 | 0.2769 | 107.0 |
| A4: Random Forest (Bagging) | 41 eng + `model_id` | `balanced_subsample` | 0.6931 | 0.4912 | 0.5923 | 103.9 |
| A4: XGBoost (`hist`) | 41 eng + `model_id` | Unweighted | 0.8008 | 0.5473 | 0.0970 | 1215.3 |
| A4: LightGBM | 41 eng + `model_id` | Unweighted | 0.8022 | 0.5608 | 0.1215 | 1055.1 |
| **A5: LGB + XGB Blend (Selected)** | **41 eng + `model_id`** | **Val multipliers `[1.0, 1.5307, 5.981]`** | **0.7932** | **0.5981** | **0.2582** | **—** |

**Key takeaways:**
* **Accuracy is misleading under severe imbalance:** The majority baseline reaches `71.27%` accuracy while scoring `0.00` recall on medium and long classes (`Macro F1 = 0.2774`).
* **Nonlinear feature interactions dominate:** Jumping from the best linear classifier (`LinearSVC balanced`, `0.4897`) to gradient boosted trees (`LightGBM`, `0.5608`) added `+0.071` Macro F1 because verbosity depends on interactions between `model_id`, prompt intent, and context length.

#### 2.2 Regression Progression (Token Count)

![Model A Regression Progression](models/model_a/figures/progression_regression_val.png)

| Stage / Model | Target / Objective | Val MAE | Val RMSE | Fit Time (s) |
|---|---|---:|---:|---:|
| A1: Ridge (15 base feats) | Raw tokens (L2) | 139.00 | 609.69 | 2.6 |
| A4: AdaBoost (`max_depth=4`, 250k) | `log1p` target | 133.30 | 412.27 | 136.9 |
| A0: Median Baseline | Constant (126 tokens) | 129.48 | 610.66 | 0.0 |
| A1: Ridge (15 base feats) | `log1p` target | 116.87 | 608.71 | 0.9 |
| A1+: Ridge (41 eng feats) | `log1p` target | 106.89 | 607.69 | 0.8 |
| A4: Random Forest (Bagging) | `log1p` target | 97.37 | 602.15 | 626.9 |
| A4: XGBoost | `log1p` target (L2) | 86.63 | 555.54 | 369.1 |
| A4: XGBoost | Direct L1 (`reg:absoluteerror`) | 84.72 | 585.84 | 438.5 |
| A4: LightGBM | Direct L1 (`regression_l1`) | 83.20 | 480.55 | 397.9 |
| **A5: All-4 LGB+XGB Blend (Selected)** | **0.35 LGB_L1 + 0.35 XGB_L1 + 0.15 LGB_log + 0.15 XGB_log** | **83.02** | **501.10** | **—** |

**Key takeaways:**
* **Outlier sensitivity of raw L2 loss:** Degenerate responses up to 730,428 tokens in `train` pull raw-target Ridge (`MAE 139.00`) worse than predicting the constant median (`129.48`). Switching to `log1p(y)` or direct L1 loss resolves this immediately.
* **AdaBoost weakness:** AdaBoost focuses exponentially on high-error samples, making it vulnerable to extreme token-length outliers (`MAE 133.30`).

#### 2.3 PCA (95% Variance) Analysis

We fitted `StandardScaler` + `PCA` strictly on `train` (66 scaled numeric + one-hot `model_id` features $\rightarrow$ **28 principal components** retaining **95.26%** variance in `3.3s`).

![PCA Before vs After Comparison](models/model_a/figures/pca_before_after_comparison.png)

| Model | Full Features (66) Val Macro F1 | PCA 95% (28 comps) Val Macro F1 | Full Fit (s) | PCA Fit (s) |
|---|---:|---:|---:|---:|
| Logistic Regression (unweighted) | 0.4763 | 0.3996 | 187.7 | 4.6 |
| Logistic Regression (`balanced`) | 0.4494 | 0.3948 | 195.8 | 3.3 |
| Linear SVM (`balanced`) | 0.4897 | 0.4372 | 107.0 | 9.7 |
| LightGBM (unweighted) | 0.5608 | 0.4935 | 1055.1 | 65.8 |

PCA sped up training by 10x–30x, but **degraded every model family** (and caused `PCA95_Ridge_log1p` to blow up under `expm1` to `MAE 159.75`). Because PCA maximizes global variance, it compresses low-variance but high-signal binary indicators (rare `model_id` dummies, `has_exp_len`, `p_has_code_fence`) and destroys axis-aligned splits for trees. PCA was therefore rejected for the final model.

#### 2.4 Imbalance Handling Trade-Off

![Imbalance Strategy Trade-Off](models/model_a/figures/imbalance_strategy_tradeoff.png)

Training GBDTs with `class_weight='balanced'` boosted `long` recall to `0.44–0.57`, but flooded the rare `0.41%` long class with false positives, dropping validation Macro F1 (`0.5608 -> 0.5487` for LGBM; `0.5473 -> 0.5270` for XGB) and accuracy (`~80% -> ~74%`). Training **unweighted calibrated models** and tuning class multipliers `[1.0, 1.5307, 5.981]` on validation probabilities improved Macro F1 to **0.5981** while keeping accuracy at **0.7932**.

### 3. Final Test Results (`213,156` Rows)

Verified via `src/shared/evaluate.py` (`models/model_a/results/model_a_verified_summary.json`).

#### Classification Metrics

| Split | Accuracy | Macro F1 | Short F1 | Medium F1 | Long F1 | Latency (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|
| Validation (`208,508`) | 0.7932 | 0.5981 | 0.8559 | 0.6484 | 0.2902 | 0.0356 |
| **Test (`213,156`)** | **0.7962** | **0.6025** | **0.8595** | **0.6448** | **0.3033** | **0.0303** |

The saved timing measurements differ between Model A result files, so we do not use latency to rank models. The values above come from the detailed test metrics file.

**Per-class Test Report:**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Short (0: 1–256) | 0.8692 | 0.8500 | 0.8595 | 153,266 |
| Medium (1: 257–768) | 0.6260 | 0.6647 | 0.6448 | 58,970 |
| Long (2: 769+) | 0.3602 | 0.2620 | 0.3033 | 920 |

**Test Confusion Matrix (rows = Actual, cols = Predicted):**

| Actual \ Predicted | Short | Medium | Long |
|---|---:|---:|---:|
| **Short** | 130,270 | 22,877 | 119 |
| **Medium** | 19,464 | 39,197 | 309 |
| **Long** | 138 | 541 | 241 |

![Model A Test Confusion Matrix](models/model_a/figures/confusion_matrix_test.png)

#### Regression Metrics & Clipping Convention

* **Clipping convention:** Ground-truth token counts (`response_tokens`, max `738,447` in test) are **never clipped**. Predicted token counts are lower-bounded at `1.0` with no upper clip.

| Evaluation Slice | Rows | MAE | RMSE | $R^2$ | Median AE |
|---|---:|---:|---:|---:|---:|
| Validation (full unclipped) | 208,508 | 83.02 | 501.10 | 0.3203 | 53.66 |
| **Test (full unclipped)** | **213,156** | **91.66** | **2224.09** | **0.1592** | **52.56** |
| Test diagnostic ($\le 2,048$ tokens, 99.94% of test) | 213,028 | 77.98 | 116.29 | 0.4382 | — |

The jump in unclipped test RMSE (`2224.09`) is driven by just 128 extreme outputs above 2,048 tokens (up to 738,447 tokens); on the remaining 99.94% of test examples, Model A reaches `RMSE 116.29` and `$R^2 = 0.4382$`.

![Feature Importance](models/model_a/figures/feature_importance_model_a.png)

![Regression Diagnostics](models/model_a/figures/regression_diagnostics_test.png)

### 4. Comparison Against Neural Models (A vs. B, C, B+C)

On the identical 213,156-row test set, vector-free **Model A (`0.6025` Macro F1)** outperforms standalone fine-tuned DistilBERT **Model C (`0.5735`)** by `+2.90` Macro F1 points and trails **Model B (`0.6511`)** and the **B+C Ensemble (`0.6759`)**, which leverage contextual embeddings and prior-answer history.

![Model A vs B, C, B+C Test Comparison](models/model_a/figures/model_a_vs_bcd_test_comparison.png)

![Per-Class Test F1: A vs B vs B+C](models/model_a/figures/model_a_vs_bc_class_f1.png)

### 5. Reproduction, Environment & Artifacts

#### Environment
* Verified locally on Python 3.14 (Windows) and trained on Google Colab (Python 3.13) with `lightgbm`, `xgboost`, `scikit-learn`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, and `seaborn`.
* Models are saved in native cross-version portable formats (`.txt` for LightGBM, `.json` for XGBoost) under `artifacts/model_a/` (excluded from Git). The uploaded Drive filenames have not yet been verified as the six native boosters used by this run.

#### Exact Commands (run from repository root)

```bash
# 1. Train all 6 portable LightGBM + XGBoost boosters (train/val only)
python models/model_a/train.py

# 2. Tune validation multipliers and export artifacts/model_a/val_preds_model_a.parquet
python models/model_a/validate.py

# 3. Evaluate selected checkpoints on test split and export test_preds_model_a.parquet
python models/model_a/test.py

# 4. Run SVM + PCA course experiments and generate progression figures
python models/model_a/experiments_course_methods.py

# 5. Verify metrics via src/shared/evaluate.py and generate A vs B/C/B+C comparison plots
python models/model_a/make_comparison_figures.py
```

**B — frozen DistilBERT plus history.** A frozen `distilbert/distilbert-base-uncased` encoder produced 768-dimensional representations for the entire dataset, saved as **30 checked, resumable chunks**. Numeric prompt features, target-model identity, and eight features from *preceding* answers were added. A history LightGBM model (best iteration 369) and a neural head were trained. The head uses hidden widths 512/256, GELU, dropout, class-weighted cross-entropy plus an auxiliary log-token loss, AdamW learning rate `3e-4`, and batch size 2,048. Its best recorded validation macro F1 was **0.6244 at epoch 8** of 12. At inference B averages tree/head probabilities 50/50, chooses long at long probability ≥0.35, otherwise the higher short/medium probability. See [B report](reports/model_b_evaluation/README.md) and [code](src/model_b/).

**C — fine-tuned DistilBERT.** Unlike B, C updates the encoder and classifier on all 1,059,139 training examples. Its 512-token inputs include prompt/history and model identity. It uses cross-entropy, AdamW `2e-5`, microbatch 16, accumulation 4 (effective batch 64). Epoch 2 was selected with validation macro F1 **0.5695**. Epoch 3 fell to **0.5643**, with higher validation loss, so more epochs were not selected. [C report](reports/model_c_evaluation/README.md) and [training code](src/model_c/kaggle_finetune_distilbert.py) record the run.

**D — moderate class weights.** D continues C's epoch-2 checkpoint for one epoch with weights `[1, 1.6455, 3]`, otherwise the same batch and learning rate. It achieved validation macro F1 **0.5837** versus C's **0.5695**, while accuracy fell from **0.8454** to **0.8392**. Long recall rose from **0.0467** to **0.0806**. B+D did not consistently beat B+C; D remains an experiment. There is no measured C+D ensemble. See [D report](reports/model_d_evaluation/README.md) and [code](src/model_c/kaggle_moderate_classweights.py).

**Selected B+C ensemble.** C has complementary signal despite weaker standalone macro F1. We average B and C probabilities 50/50; long probability ≥**0.275** selects long, otherwise choose short or medium by higher score. Weight and threshold were selected on validation. The ensemble has **no jointly trained epoch or loss curve**. [Full B+C evaluation](reports/model_c_evaluation/fixed_blend/README.md).

## Measured results

| Model / rule | Split | Accuracy | Macro F1 | Short F1 | Medium F1 | Long F1 |
|---|---|---:|---:|---:|---:|---:|
| A | Validation | 0.7932 | 0.5981 | 0.8559 | 0.6484 | 0.2902 |
| A | Test | 0.7962 | 0.6025 | 0.8595 | 0.6448 | 0.3033 |
| B | Validation | 0.8222 | 0.6379 | 0.8800 | 0.6740 | 0.3597 |
| B | Test | 0.8272 | 0.6511 | 0.8843 | 0.6751 | 0.3938 |
| C, argmax | Validation | 0.8454 | 0.5695 | 0.8942 | 0.7276 | 0.0867 |
| D, argmax | Validation | 0.8392 | 0.5837 | 0.8881 | 0.7283 | 0.1346 |
| B+D, fixed rule | Validation | 0.8446 | 0.6602 | 0.8939 | 0.7267 | 0.3600 |
| **B+C** | **Validation** | **0.8461** | **0.6618** | **0.8959** | **0.7210** | **0.3685** |
| **B+C** | **Test** | **0.8497** | **0.6759** | **0.8992** | **0.7211** | **0.4073** |

B+C test long precision is **0.5394** and recall **0.3272**: 301 of 920 long cases were identified. It improved test accuracy over B by 2.26 percentage points and macro F1 by 2.48 points. The rare long class remains the main weakness. [Full machine-readable metrics](reports/model_c_evaluation/fixed_blend/metrics.json) include precision, recall, support, confusion matrices, average precision, ROC AUC, and log loss. C alone reached test macro F1 0.5735; its contribution is in the ensemble.

## Selected figures

These plots use recorded validation and test predictions. Each caption states what decision the graph supports.

**B versus C versus the blend.** C alone is weaker by macro F1, but combining its probabilities with B improves the test macro F1 to 0.6759. The gain does not mean all long responses are caught.

![Test comparison of B, C, and B+C](reports/model_c_evaluation/fixed_blend/test_model_comparison.png)

**Validation versus test.** The selected B+C rule performs similarly on both splits, with test macro F1 0.6759 versus validation 0.6618. These are different examples, so the higher test value is not a training improvement.

![B+C validation and test results](reports/model_c_evaluation/fixed_blend/validation_vs_test.png)

**Per-class precision and recall.** Long precision (0.5394) exceeds long recall (0.3272); the model misses most genuinely long answers despite its stronger overall accuracy.

![B+C precision, recall, and F1 by class](reports/model_c_evaluation/fixed_blend/test_class_metrics.png)

**Confusion matrix.** Of 920 long test answers, 301 are correctly called long and 510 are called medium. The matrix shows why class-specific scores matter more than accuracy alone.

![B+C test confusion matrix](reports/model_c_evaluation/fixed_blend/test_confusion_matrix.png)

**Precision–recall curves.** These show how detecting each class changes as its score threshold varies; the long curve is weaker because long cases are rare and overlap with medium predictions. The deployed threshold was chosen on validation, not from these test curves.

![B+C precision–recall curves](reports/model_c_evaluation/fixed_blend/test_precision_recall.png)

**Model B learning.** The neural head's best validation macro F1 occurs at epoch 8, while token MAE follows a different trajectory. The original run did not log a training-loss curve.

![B recorded validation epochs](reports/model_b_evaluation/model_b_recorded_validation_epochs.png)

**B+D versus B+C.** Moderate class weighting helped D alone, but B+D did not consistently improve the blend. On full validation, B+C has slightly higher macro F1 (0.6618 versus 0.6602) and long F1 (0.3685 versus 0.3600).

![B+C compared with B+D on validation](reports/model_d_evaluation/b_d_vs_b_c_validation.png)

The detailed [model reports](reports/model_c_evaluation/fixed_blend/README.md) retain the other figures and full metrics for inspection.

## Experiments and decisions

| Attempt | Result and interpretation |
|---|---|
| History features | Improved B's development score; preceding-answer length was informative and retained. |
| Frozen Qwen3/BGE probes | Did not demonstrate a benefit sufficient to replace the selected DistilBERT pathway. |
| Strong rare-class emphasis / oversampling trial | Validation macro F1 dropped from 0.5972 baseline to at most 0.4413. Long recall rose, but precision and overall performance collapsed. That setting was rejected. |
| First-turn specialist | Validation selected specialist weight zero; the original ensemble remained stronger. |
| Ordinal, lexical, and threshold trials | No consistent improvement over selected B+C. |
| D class weights | Improved C alone; B+D full-validation macro F1 0.6602 versus B+C 0.6618. |
| C input-prefix repair at inference | Changed 40,658 validation inputs; C macro F1 fell to 0.5650 and repaired B+C to 0.6610. Retraining from the beginning with the repair was not tested. |
| Long-threshold diagnostic | Even the best threshold selected and measured on full validation yielded only 0.3693 long F1 for fixed B+C scores. This is not a theoretical ceiling. |
| WildChat/Arena audits | No sufficiently large exact-model, verified external set was added. Arena yielded 65 unique nonoverlapping long candidates in its audit. |

**Prompt augmentation was not run.** Rewriting a prompt does not preserve a verified response-length label for the original target model; assigning the old label could corrupt training. Focal loss was discussed but no completed successful focal-loss run is recorded. The [full research log](reports/model_b_research_log.md) records each method, setting, outcome, and reason for stopping; the [experiment index](docs/experiments.md) is a compact companion. Unsuccessful experiments remain documented.

## Offline batching study

Using all 213,156 saved test predictions, separate queues for each target LLM, five queue seeds, and batch sizes 8/16/32, we simulated static output-slot allocation. At batch size 32, B+C ordering saved **18.98%** of allocated slots against FIFO; input-length ordering saved **8.52%**. This is an offline proxy, **not measured GPU throughput, cost, or latency**. The [simulation report](reports/model_c_evaluation/batching_simulation/README.md) contains assumptions and an explicitly separate 8,192-token-cap sensitivity analysis.

**Batching figure.** The left panel compares allocated output-slot savings against FIFO; B+C saves more slots than ordering by input length. The right panel shows how much slot allocation is wasted at different batch sizes. These estimates do not include prediction overhead, queue waiting time, or continuous batching.

![Offline batching simulation across five queue seeds](reports/model_c_evaluation/batching_simulation/batching_simulation.png)

## Reproduce and obtain artifacts

The [model map](models/README.md) groups A, B, C, and D with their training code, selected checkpoints, validation/test reports, and experiment status. We keep the original scripts under `src/` so the recorded Kaggle runs remain traceable. The root page gives the results; the model pages provide the file-level run order.

The quickest exact B+C result check restores saved validation/test prediction arrays at the paths in the [artifact guide](docs/reproduce.md), then runs from the repository root:

```bash
python -m pip install -r requirements-eval.txt
python src/model_c/report_fixed_blend.py
```

The script checks IDs, labels, probability arithmetic, and the fixed prediction rule, then writes figures and metrics. It reproduced test accuracy `0.849701626977425` and macro F1 `0.6758529309665894` locally. Full retraining starts with [data preparation](src/data/prepare_data.py), then the 30 frozen-embedding chunks and [Model B programs](src/model_b/), followed by [Model C training](src/model_c/kaggle_finetune_distilbert.py). It requires the pinned source dataset and larger saved artifacts; Kaggle scripts retain their historical Input paths. `requirements-lock.txt` covers data preparation, `requirements-eval.txt` covers the verified report script, and a fresh full-training environment has not yet been verified.

Data, chunks, checkpoints, and prediction arrays are excluded from Git. The [artifact guide](docs/reproduce.md) gives the expected local locations and restoration steps; empty artifact directories mark files to add later. The [shared Drive folder](https://drive.google.com/drive/folders/1qHozYEaw3RPskPGFOBoFsloBohBqtQMd) holds some large files, but its contents should be checked before relying on it. [This script](scripts/artifact_manifest.py) generates sizes and SHA-256 hashes. **Direct inference on a new prompt is not yet a verified command.** Saved predictions support metric reproduction after restoration.

## Limitations

The prediction is a length **range**, not a guaranteed exact count. Long responses make up only 0.43% of test rows, and model generation settings were not available for every source answer. We report the rare-class result rather than claim 98–99% performance. Full evaluation provenance is in the linked reports.
