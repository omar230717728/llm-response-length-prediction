# Model A — Classical Feature-Engineered Predictors

Model A predicts LLM output length **without text vectors or neural embeddings** (no TF-IDF, no DistilBERT). Instead, it relies on 41 deterministic pre-response engineered features plus target `model_id` metadata, evaluated on the exact shared `lmsys/lmsys-chat-1m` split ([data manifest](../../data/processed/manifest.json)) and `cl100k_base` length boundaries: **short (1–256)**, **medium (257–768)**, and **long (769+)**.

All feature transformations, scalers, PCA projections, early stopping, and post-hoc class multipliers were selected strictly on `train` and `validation` (`1,059,139` / `208,508` rows). The held-out `test` split (`213,156` rows) was evaluated after these configurations were fixed.

## 1. Feature Engineering (Zero Leakage)

Starting from the 15 shared base features in `numeric_features.parquet` (dropping the duplicate `previous_turn_count == turn_index` column), `models/model_a/features.py` extracts 26 additional pre-response features from `current_prompt` in memory-safe batches:

* **Explicit length constraints (regex):** `has_exp_len`, `exp_len_val` (capped at 10,000), `exp_len_words`, `exp_len_paras` (e.g., *"in 500 words"*, *"3 paragraphs"*).
* **Prompt task-intent counts:** `intent_code`, `intent_creative`, `intent_explain`, `intent_list`, `intent_short_qa`, `intent_summarize`, `intent_math`, `intent_roleplay`.
* **Prompt-level structure & ratios:** `p_char_len`, `p_word_cnt`, `p_line_cnt`, `p_qmark_cnt`, `p_upper_ratio`, `p_digit_ratio`, `p_has_code_fence`, `p_has_url`, `p_starts_wh`, `p_starts_imp`, `total_input_tokens`, `hist_to_prompt_ratio`, `is_first_turn`, `prompt_tokens_per_word`.
* **Target LLM identity:** `model_id` (25 LLMs; one-hot encoded for linear/bagging models, native categorical for LightGBM/XGBoost).

Adding these domain features immediately lifted linear models without changing the algorithm: Logistic Regression validation Macro F1 rose from **0.3995 $\rightarrow$ 0.4763**, and log-target Ridge MAE dropped from **116.87 $\rightarrow$ 106.89** tokens.

## 2. Experimental Progression

To test course methods systematically, we progressed from constant baselines to linear models, SVM, PCA dimensionality reduction, Bagging (Random Forest), AdaBoost, Gradient Boosted Trees (XGBoost / LightGBM), and calibrated blending with validation multiplier tuning.

### 2.1 Classification Progression

![Model A Classification Progression](figures/progression_classification_val.png)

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

### 2.2 Regression Progression (Token Count)

![Model A Regression Progression](figures/progression_regression_val.png)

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

### 2.3 PCA (95% Variance) Analysis

We fitted `StandardScaler` + `PCA` strictly on `train` (66 scaled numeric + one-hot `model_id` features $\rightarrow$ **28 principal components** retaining **95.26%** variance in `3.3s`).

![PCA Before vs After Comparison](figures/pca_before_after_comparison.png)

| Model | Full Features (66) Val Macro F1 | PCA 95% (28 comps) Val Macro F1 | Full Fit (s) | PCA Fit (s) |
|---|---:|---:|---:|---:|
| Logistic Regression (unweighted) | 0.4763 | 0.3996 | 187.7 | 4.6 |
| Logistic Regression (`balanced`) | 0.4494 | 0.3948 | 195.8 | 3.3 |
| Linear SVM (`balanced`) | 0.4897 | 0.4372 | 107.0 | 9.7 |
| LightGBM (unweighted) | 0.5608 | 0.4935 | 1055.1 | 65.8 |

PCA sped up training by 10x–30x, but **degraded every model family** (and caused `PCA95_Ridge_log1p` to blow up under `expm1` to `MAE 159.75`). Because PCA maximizes global variance, it compresses low-variance but high-signal binary indicators (rare `model_id` dummies, `has_exp_len`, `p_has_code_fence`) and destroys axis-aligned splits for trees. PCA was therefore rejected for the final model.

### 2.4 Imbalance Handling Trade-Off

![Imbalance Strategy Trade-Off](figures/imbalance_strategy_tradeoff.png)

Training GBDTs with `class_weight='balanced'` boosted `long` recall to `0.44–0.57`, but flooded the rare `0.41%` long class with false positives, dropping validation Macro F1 (`0.5608 -> 0.5487` for LGBM; `0.5473 -> 0.5270` for XGB) and accuracy (`~80% -> ~74%`). Training **unweighted calibrated models** and tuning class multipliers `[1.0, 1.5307, 5.981]` on validation probabilities improved Macro F1 to **0.5981** while keeping accuracy at **0.7932**.

## 3. Final Test Results (`213,156` Rows)

Verified via `src/shared/evaluate.py` (`models/model_a/results/model_a_verified_summary.json`).

### Classification Metrics

| Split | Accuracy | Macro F1 | Short F1 | Medium F1 | Long F1 | Latency (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|
| Validation (`208,508`) | 0.7932 | 0.5981 | 0.8559 | 0.6484 | 0.2902 | 0.0356 |
| **Test (`213,156`)** | **0.7962** | **0.6025** | **0.8595** | **0.6448** | **0.3033** | **0.0303** |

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

![Model A Test Confusion Matrix](figures/confusion_matrix_test.png)

### Regression Metrics & Clipping Convention

* **Clipping convention:** Ground-truth token counts (`response_tokens`, max `738,447` in test) are **never clipped**. Predicted token counts are lower-bounded at `1.0` with no upper clip.

| Evaluation Slice | Rows | MAE | RMSE | $R^2$ | Median AE |
|---|---:|---:|---:|---:|---:|
| Validation (full unclipped) | 208,508 | 83.02 | 501.10 | 0.3203 | 53.66 |
| **Test (full unclipped)** | **213,156** | **91.66** | **2224.09** | **0.1592** | **52.56** |
| Test diagnostic ($\le 2,048$ tokens, 99.94% of test) | 213,028 | 77.98 | 116.29 | 0.4382 | — |

The jump in unclipped test RMSE (`2224.09`) is driven by just 128 extreme outputs above 2,048 tokens (up to 738,447 tokens); on the remaining 99.94% of test examples, Model A reaches `RMSE 116.29` and `$R^2 = 0.4382$`.

![Feature Importance](figures/feature_importance_model_a.png)

![Regression Diagnostics](figures/regression_diagnostics_test.png)

## 4. Comparison Against Neural Models (A vs. B, C, B+C)

On the identical 213,156-row test set, vector-free **Model A (`0.6025` Macro F1)** outperforms standalone fine-tuned DistilBERT **Model C (`0.5735`)** by `+2.90` Macro F1 points while running in `0.03 ms/example` on CPU, and trails **Model B (`0.6511`)** and the **B+C Ensemble (`0.6759`)**, which leverage contextual embeddings and prior-answer history.

![Model A vs B, C, B+C Test Comparison](figures/model_a_vs_bcd_test_comparison.png)

![Per-Class Test F1: A vs B vs B+C](figures/model_a_vs_bc_class_f1.png)

## 5. Reproduction, Environment & Artifacts

### Environment
* Verified locally on Python 3.14 (Windows) and trained on Google Colab (Python 3.13) with `lightgbm`, `xgboost`, `scikit-learn`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, and `seaborn`.
* Models are saved in native cross-version portable formats (`.txt` for LightGBM, `.json` for XGBoost) under `artifacts/model_a/` (excluded from Git). The uploaded Drive filenames have not yet been verified as the six native boosters used by this run.

### Exact Commands (run from repository root)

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
