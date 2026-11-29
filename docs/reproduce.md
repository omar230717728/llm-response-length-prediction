# Reproduction and large artifacts

## Model A

Model A code, configuration, reported metrics, and figures are in [`models/model_a/`](../models/model_a/README.md). From the repository root, restore the processed data files listed below, install the Model A dependencies named in its README, and run `python models/model_a/train.py`, then `python models/model_a/validate.py`, then `python models/model_a/test.py`. The saved native LightGBM/XGBoost boosters belong in the empty `artifacts/model_a/` directory. They are not currently included in Git, and the similarly named Drive files have not been verified as these exact boosters. The recorded test summary can be inspected without them at [`models/model_a/results/model_a_verified_summary.json`](../models/model_a/results/model_a_verified_summary.json). Full retraining has not been rerun in this merged checkout.

## Models B, C, and D

Run commands from the repository root. For the quick B+C evaluation, install `python -m pip install -r requirements-eval.txt`, then run `python src/model_c/report_fixed_blend.py`. The script's assertions check sample-ID uniqueness, probability sums, the fixed blend rule, and validation/test separation. Expected test accuracy is 0.849701626977425 and macro F1 is 0.6758529309665894 (rounding may differ slightly by library version).

Restore these files at the **exact relative paths** before running it:

| Path | Purpose |
|---|---|
| `model C/model_b_c_test_predictions.npz` | Test IDs, labels, and B/C/blend probabilities |
| `epoch2/validation_epoch_2.npz` | Model C validation probabilities |
| `model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz` | Model B tree validation probabilities |
| `model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz` | Model B neural validation probabilities |

The shared [machine_learning dataset Drive folder](https://drive.google.com/drive/folders/1qHozYEaw3RPskPGFOBoFsloBohBqtQMd) contains processed data and some model files. Check the exact filenames and hashes before relying on it; the Model A booster files have not been verified. This repository includes empty artifact directories for files to add before the school submission. The project itself is not packaged here.

| Upload into `project_models_and_predictions/` | Local source | Why |
|---|---|---|
| `model_b_today_backup.zip` | project root | Selected B tree/head checkpoints, scaler, history features, and validation predictions (~30 MB) |
| `model_c_epoch2_best.pt` | `epoch2/best.pt` | Selected fine-tuned C weights (~256 MB); rename the uploaded copy only |
| `model_b_c_test_predictions.npz` | `model C/model_b_c_test_predictions.npz` | Recompute the selected test result quickly (~10 MB) |
| `model_c_validation_epoch2.npz` | `epoch2/validation_epoch_2.npz` | Recompute validation and verify alignment |

For **full B retraining**, additionally upload the 30 files in `model_b_checkpoint/model_b_corrected_chunks/` (~4.6 GB total), or regenerate them using the pinned dataset and extraction code. The existing Drive folder already contains the processed data files. For Model D reproduction, its `model D/best.pt`, metrics, and validation predictions can be uploaded in a clearly labeled optional experiment area; D is not needed to run the selected B+C result. Avoid uploading the larger `last.pt` optimizer-state files unless resuming training is specifically needed.

Generate a size and SHA-256 inventory with `python scripts/artifact_manifest.py` before upload. Keep that manifest beside the artifacts and verify it after download. The quick report script expects the four prediction files at the exact relative paths in the table above; after download, extract the B ZIP into `model_b_checkpoint/resumed_20261125/` and place the C/test arrays at the listed local paths.

For full retraining, also retain `data/processed/examples.parquet`, `numeric_features.parquet`, `splits.csv`, `manifest.json`, all 30 corrected embedding chunks, the selected B checkpoints, and Model C epoch-2 checkpoint. The original source is `lmsys/lmsys-chat-1m` at revision `200748d9d3cddcc9d782887541057aca0b18c5da`; access may require accepting the dataset terms. Data preparation starts at `src/data/prepare_data.py`. The original Kaggle training and evaluation programs are preserved in `src/model_b/` and `src/model_c/`; some use Kaggle Input/Working paths and must be run with the inputs specified in their code. `requirements-lock.txt` covers data preparation only; it is **not** a complete training lockfile. Exact full-environment recreation across the historical Colab/Kaggle sessions has not been verified. Do not claim a one-command retrain until it has been tested.

Only small result JSON/CSV and selected figures belong in Git. Keep raw/processed data, embeddings, checkpoints, prediction arrays, and archives in the linked artifact store. Do not commit access tokens or personal source conversations to Git. To reproduce Model B figures use `python src/model_b/build_evaluation_report.py`; to reproduce the B+C evaluation use the command above. Model-specific reports describe additional requirements.

**Direct testing on a new prompt is not yet a verified one-command workflow.** The saved `best.pt` and B checkpoint are deployable ingredients, but B also needs the same feature extraction and history formatting used in training. The existing C08 test program evaluates rows from the processed dataset in Kaggle; it does not provide a standalone prompt UI. The professor can immediately recalculate the published result from saved predictions after the uploads; a new-prompt inference command must be implemented and checked against saved examples before being advertised.
