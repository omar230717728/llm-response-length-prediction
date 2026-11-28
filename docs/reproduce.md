# Reproduction and large artifacts

Run commands from the repository root. For the quick B+C evaluation, install `python -m pip install -r requirements-eval.txt`, then run `python src/model_c/report_fixed_blend.py`. The script's assertions check sample-ID uniqueness, probability sums, the fixed blend rule, and validation/test separation. Expected test accuracy is 0.849701626977425 and macro F1 is 0.6758529309665894 (rounding may differ slightly by library version).

Restore these files at the **exact relative paths** before running it:

| Path | Purpose |
|---|---|
| `model C/model_b_c_test_predictions.npz` | Test IDs, labels, and B/C/blend probabilities |
| `epoch2/validation_epoch_2.npz` | Model C validation probabilities |
| `model_b_checkpoint/resumed_20261125/model_b_history/validation_predictions.npz` | Model B tree validation probabilities |
| `model_b_checkpoint/resumed_20261125/model_b_neural_history/validation_predictions.npz` | Model B neural validation probabilities |

The complete local artifact inventory, sizes, and SHA-256 hashes should be generated with `python scripts/artifact_manifest.py` before copying files to a shared Drive folder. Add the accessible Drive folder URL and its final manifest to this guide **after the upload is verified**. No Drive link is claimed yet.

For full retraining, also retain `data/processed/examples.parquet`, `numeric_features.parquet`, `splits.csv`, `manifest.json`, all 30 corrected embedding chunks, the selected B checkpoints, and Model C epoch-2 checkpoint. The original source is `lmsys/lmsys-chat-1m` at revision `200748d9d3cddcc9d782887541057aca0b18c5da`; access may require accepting the dataset terms. Data preparation starts at `src/data/prepare_data.py`. The original Kaggle training and evaluation programs are preserved in `src/model_b/` and `src/model_c/`; some use Kaggle Input/Working paths and must be run with the inputs specified in their code. `requirements-lock.txt` covers data preparation only; it is **not** a complete training lockfile. Exact full-environment recreation across the historical Colab/Kaggle sessions has not been verified. Do not claim a one-command retrain until it has been tested.

Only small result JSON/CSV and selected figures belong in Git. Keep raw/processed data, embeddings, checkpoints, prediction arrays, and archives in the linked artifact store. Do not commit access tokens or personal source conversations to Git. To reproduce Model B figures use `python src/model_b/build_evaluation_report.py`; to reproduce the B+C evaluation use the command above. Model-specific reports describe additional requirements.
