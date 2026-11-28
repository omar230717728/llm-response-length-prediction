# Fixed Model B + Model C blend: validation and test evaluation

CELL C08 completed all 213,156 test examples. Local recalculation from `model C/model_b_c_test_predictions.npz` reproduced the Kaggle blend result and the previously reported Model B test result. The report checks probability shapes, finiteness, sample-ID alignment across validation sources, disjoint validation/test IDs, and the fixed prediction rule.

The candidate uses 0.5 × Model B probabilities + 0.5 × Model C epoch-2 probabilities. Model B itself uses equal tree/neural probabilities. Predict long when the blended long probability is at least 0.275; otherwise choose the higher short/medium probability. These settings were selected on validation before the C08 run.

| Test metric | Fixed Model B | B+C blend | Change, percentage points |
|---|---:|---:|---:|
| Accuracy | 82.72% | 84.97% | +2.26 |
| Macro F1 | 65.11% | 67.59% | +2.48 |
| Short F1 | 88.43% | 89.92% | +1.49 |
| Medium F1 | 67.51% | 72.11% | +4.60 |
| Long F1 | 39.38% | 40.73% | +1.35 |
| Long precision | 48.95% | 53.94% | +4.99 |
| Long recall | 32.93% | 32.72% | −0.22 |

The blend improves all three class F1 values, particularly medium. It correctly identifies 301 of the 920 actual long responses, compared with 303 for Model B, while making fewer false long predictions. The rare class remains a substantial limitation. Do not claim that the blend has solved rare-class recall or established statistical significance from this one run.

Full-validation blend accuracy/macro F1 is 84.61%/66.18%; test is 84.97%/67.59%. Validation and test are different samples, so the slightly higher test score is not a training improvement. Model C alone (epoch 2, argmax) has test macro F1 57.35%; its value here is complementary information in the blend.

## Figures

- `test_model_comparison.png` / `.pdf`: Model B, Model C epoch 2, and the blend on the same test examples.
- `validation_vs_test.png` / `.pdf`: blend accuracy, macro F1, balanced accuracy, and class F1.
- `test_class_metrics.png` / `.pdf`: blend precision, recall, F1 by class.
- `test_confusion_matrix.png` / `.pdf`: counts and row-normalized percentages.
- `test_precision_recall.png` / `.pdf`: one-versus-rest precision–recall curves with average precision and class prevalence.
- `metrics.json`: full metrics, including supports, confusion matrices, average precision, ROC AUC, and log loss.
- `metrics.csv`: compact numeric comparison table.

These are evaluation plots. The ensemble has no jointly trained epoch history; its component learning curves are in the earlier reports. Do not invent a loss curve for the blend.

## Confidence filtering did not solve the long class

The confidence cutoff was derived from the 20th percentile of the chosen-class probability on validation (0.666613), then applied unchanged to test. It retained 80.49% of test examples with 90.96% accuracy. However, macro F1 on retained examples was 61.01%, and long-class recall on retained examples was only 5.05% (25 of 495). Many long examples were confidently misclassified. This supports reporting coverage and per-class performance together and rules out presenting the filtered accuracy as an overall solution. These probability scores are not calibrated guarantees.

## Evaluation provenance

Both components and blend settings were developed using validation. The test set had already been opened for Model B before developing this blend. This is a fixed-rule evaluation on a previously opened test set, not an untouched independent replication. No weights or thresholds were selected using the C08 test predictions. No more test-driven changes should be called a fresh final test.

To reproduce: run `python src/model_c/report_fixed_blend.py` from the project directory. It requires the original saved validation prediction files and the downloaded C08 outputs; it does not require a GPU or train a model.
