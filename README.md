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

**A — engineered features and boosted trees.** The teammates used 15 shared numeric features, 26 additional prompt features, and target-model identity, with no text embeddings. They compared majority and median baselines, logistic and Ridge regression, linear SVM, PCA, Random Forest, AdaBoost, XGBoost, and LightGBM. The selected classifier blends LightGBM and XGBoost probabilities equally, then applies class multipliers `[1, 1.5307, 5.981]` selected on validation. A separate four-model regression blend predicts token counts. [Methods, settings, individual results, figures, and runnable code](models/model_a/README.md) are together under `models/model_a/`; native booster checkpoint files still need to be supplied by the team.

| Model A result | Validation | Test |
|---|---:|---:|
| Classification accuracy | 0.7932 | 0.7962 |
| Classification macro F1 | 0.5981 | 0.6025 |
| Long-class F1 | 0.2902 | 0.3033 |
| Token-count MAE | 83.02 | 91.66 |
| Token-count RMSE | 501.10 | 2224.09 |
| Token-count R² | 0.3203 | 0.1592 |

The test regression error is dominated by an extreme tail: the teammate report gives MAE 77.98 and RMSE 116.29 on the 213,028 test rows whose actual length is at most 2,048 tokens. Those restricted-row values are diagnostics, not the full-test result. The saved classification confusion matrices were checked against the reported accuracy and macro F1.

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

**Model A method progression.** Boosted trees improved validation macro F1 over the linear, bagging, and AdaBoost approaches; the selected probability blend and class adjustment reached 0.5981. The plotted values are validation results, not training curves.

![Model A classification method progression](models/model_a/figures/progression_classification_val.png)

**Model A imbalance tradeoff.** Weighting rare examples raised long recall in several methods but did not consistently raise macro F1. The final class multipliers were chosen using validation results.

![Model A imbalance strategy comparison](models/model_a/figures/imbalance_strategy_tradeoff.png)

**Model A versus the later models.** On the same test split, Model A reached macro F1 0.6025, while the selected B+C rule reached 0.6759. This compares saved outcomes, not training time or deployment cost.

![Test comparison including Model A](models/model_a/figures/model_a_vs_bcd_test_comparison.png)

**Model A token error.** The full test set contains a small extreme tail that makes RMSE much larger than MAE. The diagnostic figure separates that tail from the common response lengths; the full-test numbers remain the primary reported result.

![Model A regression diagnostics on test](models/model_a/figures/regression_diagnostics_test.png)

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
