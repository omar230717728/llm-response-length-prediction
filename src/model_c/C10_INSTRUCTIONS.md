# CELL C10 — Model C input-budget repair validation

This is an inference-only diagnostic using the existing Model C epoch-2 weights. It is not a newly trained model and does not alter Model B's embeddings, the dataset labels, or previously recorded model results.

The original C/D input code prepended `Target model: ...` and then applied left truncation at 512 tokens. The prefix could be removed on long inputs. A bounded diagnostic inspected the first 1,024 training examples: the prefix disappeared completely in 152 and partially in 34. This is not a population estimate. The corrected formatter reserves space for the complete prefix and trims only the oldest remaining body tokens, preserving the original current-prompt head/tail policy. All 1,024 diagnostic cases passed the repaired length/prefix checks; the 838 inputs that already fit were unchanged.

In Kaggle Input, attach:

- The original `examples.parquet` (the current `filess` attachment is sufficient).
- **Model C epoch-2 `best.pt`**, from the local `epoch2` folder. Model D's `best.pt` is epoch 3 and is not the checkpoint for this check.

Enable GPU and Internet, paste `kaggle_validate_input_repair.py` into one new code cell, and run it. Expected start: `C10_START 208508 validation rows`. The final line is `C10_INPUT_REPAIR_COMPLETE`.

Download `metrics.json`, `validation_predictions.npz`, and `input_repair_manifest.json` from `/kaggle/working/model_c_input_repair_validation`. The cell saves prediction parts every 4,096 rows. If interrupted, preserve the manifest and all part NPZs together in a Kaggle Input dataset; rerunning C10 can reuse matching parts. Session Output still needs downloading or saving to survive a session ending.

The validation result will determine whether reserving the prefix helps this already-trained checkpoint. A lack of improvement would not prove that the input repair cannot help a separately trained model, because the existing weights were learned under the original formatting. No performance improvement is claimed yet. No test data or test predictions are used.
