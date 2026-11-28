# Model D — moderate class weights (CELL C09)

Model D continues Model C's epoch-2 DistilBERT checkpoint for one full training epoch with class weights [1, 1.6455058, 3]. It inherits C's first two epochs; the epoch-1 and epoch-2 entries in C09_FULL_COMPLETE are the historical Model C baseline, not separate Model D experiments. Model D is distinct from the B+C probability ensemble. The C09 experiment identifier and Kaggle output directory `model_c_classweights` remain unchanged for checkpoint compatibility.

The user reported successful completion on 2026-11-28 and downloaded all C09 files into `model D/`. Recalculation from the saved validation predictions reproduced the reported metrics. Sample IDs, their order, labels and probability validity were checked against the saved B and C predictions. The downloaded `best.pt` identifies epoch 3 with macro F1 0.5836979; `last.pt` identifies the completed-epoch state (next epoch 4, row 0). The exact metrics are in `c09_reported_metrics.json`.

| Full-validation metric | Model C epoch 2 | Model C unweighted epoch 3 | Model D |
|---|---:|---:|---:|
| Accuracy | 84.54% | 84.37% | 83.92% |
| Macro F1 | 56.95% | 56.43% | 58.37% |
| Long F1 | 8.67% | 8.38% | 13.46% |
| Long recall | 4.67% | 4.56% | 8.06% |
| Fixed-probe validation cross-entropy | 0.3455 | 0.3677 | 0.3688 |

The weighting trial improves default macro F1 and long recognition over C, including the same-epoch unweighted continuation, but lowers accuracy. Correct long predictions increase from 40/856 at C epoch 2 to 69/856 for D; false long predictions increase from 27 to 100, so long precision falls from 59.70% to 40.83%. Long average precision is 0.1749 versus C epoch 2's 0.1789, and validation loss is worse. Thus this is a modest class-decision tradeoff, not proof of better probability ranking or justification for unlimited further epochs.

Model B and the B+C blend remain stronger on full-validation macro F1 (63.79% and 66.18%). No Model D test score exists. The B+D validation comparison below does not justify replacing B+C.

Save all C09 outputs into a separate local `model D` folder, especially `best.pt`, `last.pt`, `validation_epoch_3.npz`, `metrics.json`, `experiment.json`, `batch_loss.jsonl`, and PNG figures. Do not overwrite Model C's epoch-2 files.

## B+D versus B+C — verified 2026-11-28

For both candidates, use equal B/second-model probabilities and the existing long threshold 0.275; otherwise choose the higher short/medium score. No weights, thresholds or model settings were tuned in this comparison. Each model uses the same 208,508 validation examples.

| Full-validation metric | B+C | B+D |
|---|---:|---:|
| Accuracy | **84.61%** | 84.46% |
| Macro F1 | **66.18%** | 66.02% |
| Short F1 | **89.59%** | 89.39% |
| Medium F1 | 72.10% | **72.67%** |
| Long F1 | **36.85%** | 36.00% |
| Long precision | **46.29%** | 41.53% |
| Long recall | 30.61% | **31.78%** |

B+D correctly identifies 272 long examples versus 262 for B+C, but false long predictions rise from 304 to 383. It corrects 4,128 errors and loses 4,431 previously correct predictions overall, leaving 303 more errors. The full-validation macro-F1 difference is −0.159 percentage points.

On the original 104,254-row comparison half (seed 114), B+D macro F1 is 66.093% versus B+C 66.027%, a small +0.067-point reversal. Accuracy and long F1 still decrease there. This mixed outcome does not establish a consistent benefit or statistical significance. **Retain B+C as the selected model.** D improved the standalone default classifier, but that improvement did not consistently carry into this fixed blend.

This is repeatedly used development validation. The inherited blend rule was originally selected for B+C, so this comparison does not establish the best achievable separately calibrated B+D model. Test predictions were not accessed and no new test score is claimed.

- `b_d_vs_b_c_validation.json`: verified metrics, confusion matrices, changed predictions, provenance hashes and limitations.
- `b_d_vs_b_c_validation.csv`: compact full/half validation comparison.
- `b_d_vs_b_c_validation.png` and `.pdf`: presentation figure.
- Reproduce with `python src/model_c/compare_model_d_blend.py`; no GPU is required.

## Separate B+D calibration check

On 2026-11-28, repeated the same grid used for B+C: second-model weight 0 to 0.5 in steps of 0.05, and long threshold 0.20 to 0.45 in steps of 0.025, selecting solely on the original seed-114 calibration half. B+D again selected weight 0.5 and threshold 0.275, so its comparison results are unchanged. Calibration macro F1 was 0.659531 for B+D versus 0.663289 for B+C; comparison-half macro F1 was 0.660932 versus 0.660266. This limited recalibration supplies no additional gain. Keep B+C selected. Search traces and metrics: `calibrated_b_d_comparison.json`; script: `src/model_c/calibrate_model_d_blend.py`.

## C/D input-budget flaw identified

Inspection of the C/D formatter revealed that the target-model prefix could be discarded by left truncation after it was prepended to budgeted prompt/history text. A bounded audit of the first 1,024 training examples found 152 complete prefix losses and 34 partial prefix losses; this is a diagnostic sample, not a full-data prevalence estimate. It establishes an input loss, not its causal effect on model accuracy. The corrected formatter reserves the prefix within the same 512-token limit and passed checks on all 1,024 examples, leaving previously fitting inputs unchanged. C10 used the original Model C epoch-2 weights to evaluate corrected inputs on all 208,508 validation examples: 40,658 inputs changed (19.50%), but macro F1 fell from 0.569512 to 0.564952, and long F1 fell from 0.086674 to 0.072131. Accuracy rose slightly from 0.845402 to 0.845876; 33 rather than 40 long examples were correctly identified. This is evidence against deploying the input repair with the existing checkpoint. It does not tell us whether a model trained from the beginning with this formatter would perform better. The user-reported C10 result is stored in `reports/model_c_evaluation/c10_reported_metrics.json`; the prediction NPZ is still needed to verify it and assess the effect in B+C. No test evaluation has been run with repaired inputs. See `input_budget_audit.json` and `src/model_c/C10_INSTRUCTIONS.md`.

The downloaded C10 prediction NPZ now reproduces the reported metrics, with aligned IDs and labels. Using the fixed B+C rule, the repaired-input blend has full-validation macro F1 **0.660953**, compared with **0.661809** for the original input. Accuracy rises slightly from 0.846078 to 0.846404, but long F1 falls from 0.368495 to 0.365303. On the earlier comparison half, macro F1 falls from 0.660266 to 0.657789. Keep the original B+C input. Verified results: `reports/model_c_evaluation/c10_blend_comparison.json`; reproduction: `src/model_c/compare_input_repair_blend.py`. The earlier sentence above about pending prediction verification is superseded by this completed comparison. No repaired-input test evaluation has been run.
