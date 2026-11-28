# Model C evaluation after three epochs

**Latest result (2026-11-27):** C08 completed and its saved test predictions were verified locally. The fixed B+C blend achieved 84.97% accuracy and 67.59% macro F1 on 213,156 test examples. See [the fixed-blend report and figures](fixed_blend/README.md). Earlier sections below describe the preceding development stages.

The original Kaggle C07 epoch plots contained only epoch 3 because `epoch2/metrics.json` was not attached beside its input checkpoint. The figures here join the saved epoch 1–2 metrics with the downloaded epoch 3 metrics. No values were interpolated or inferred.

- `validation_f1_epochs_1_to_3.png`: full-validation F1 for each response-length class, plus macro F1 against Model B's fixed validation result.
- `training_validation_loss.png`: left, fixed 10,000-row train and validation cross-entropy probes after each epoch; right, the batch log collected during epoch 3 only. The online training loss on the right uses training mode and changing batches, while validation uses a fixed 2,048-row sample, so only the left panel is a like-for-like train/validation loss comparison.
- `make_figures.py`: rebuilds both PNGs from `epoch2/metrics.json`, `epoch3_metrics.json`, and `batch_loss.jsonl`.

**Decision:** stop this fine-tuning run. Epoch 2 is Model C's best saved epoch by validation macro F1 (0.5695); epoch 3 fell to 0.5643 while validation loss rose. Model B remains the stronger classifier on validation (0.6379 macro F1). Model C has no independent test score. The visual evidence should be shown with these limitations, alongside Model B's validation/test results in `reports/model_b_evaluation/`.

## Development checks after stopping C07

`check_epoch2_thresholds.py` used one seeded half of the 208,508-row validation split to select decision thresholds for Model C epoch 2, then measured the other half. The comparison-half macro F1 rose from 0.5740 at default argmax to 0.6223 with medium threshold 0.425 and long threshold 0.20. Long F1 rose from 0.1013 to 0.2483 while accuracy fell from 0.8450 to 0.8391. Model C epoch 2 had already been selected using full validation, so this is a development check, not an independent test.

`check_model_b_c_blend.py` aligned sample IDs and labels for saved Model B tree, Model B neural, and Model C epoch-2 validation probabilities. It selected blend weight and long threshold on the same seeded calibration half, then checked the other half. Fixed B scored 0.6331 macro F1 and 0.8215 accuracy; the candidate (half B probabilities, half C probabilities, long threshold 0.275) scored 0.6603 macro F1 and 0.8455 accuracy. Class F1 was [0.8954, 0.7202, 0.3652], versus fixed B [0.8794, 0.6728, 0.3471]. This is the first evidence that C may add complementary signal despite being weaker alone. Both component models were developed on the full validation set, and Model B's test set was opened earlier. Treat these as promising development results; no test score or deployment claim for the candidate exists yet.

`check_confidence.py` describes the fixed blend on the full development validation set, ranking examples by the probability assigned to the chosen class. All-row accuracy is 0.8461; at 80% coverage, selective accuracy is 0.9078. This is **not** 90.78% accuracy on the full task. Coverage filtering changes the case mix and excludes many rare long cases (only 460 of 856 remain at 80% coverage); macro F1 on the retained subset is 0.6059. The probabilities have not been calibrated. Use this only to motivate an uncertainty-aware demo, with explicit coverage and class support, after independent test verification.

## Related work for the presentation

- [Robust Length Prediction: A Perspective from Heavy-Tailed Prompt-Conditioned Distributions](https://arxiv.org/abs/2604.07931): repeated generations of the same prompt yield a distribution of response lengths; ProD-M and ProD-D use multiple samples and target-model hidden states. This motivates uncertainty-aware range predictions. Our one-response-per-prompt data and model access do not reproduce their method.
- [Scout Before You Route](https://arxiv.org/abs/2611.09028): a frozen small-LLM prefill estimates candidate-model length and task success for routing. Its reported savings are routing cost savings, not three-class accuracy on LMSYS-Chat-1M. Our frozen Qwen3 probe was weaker than DistilBERT on its selected-row comparison; do not claim the paper was replicated or that its results guarantee ours.
