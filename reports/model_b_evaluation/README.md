# Model B evaluation: fixed history ensemble

The final rule averages the history LightGBM and neural class probabilities (50% each). It predicts long when the averaged long probability is at least 0.35; otherwise it chooses the more likely short or medium class. This rule was selected using validation before test was opened.

| Split | Rows | Accuracy | Macro F1 | Short F1 | Medium F1 | Long F1 |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 208,508 | 0.8222 | 0.6379 | 0.8800 | 0.6740 | 0.3597 |
| Test | 213,156 | 0.8272 | 0.6511 | 0.8843 | 0.6751 | 0.3938 |

The validation values were recomputed from saved, sample-ID-aligned probability files. Test values come from the user-reported output of Kaggle CELL B12; test probabilities and a test confusion matrix are not available locally. The CSV and JSON in this folder contain exact values. The plots compare the same fixed rule across validation and test; they do not imply that test was used to select or tune it.

The long class is rare: 856 validation and 920 test examples. Accuracy therefore emphasizes the short class, while macro F1 gives each class equal weight. The validation confusion matrix shows that short/medium confusion contributes most individual errors. These figures describe Model B's observed performance and limitations; they do not establish a ceiling or guarantee performance on a new deployment population.

Rebuild the figures with `python src/model_b/build_evaluation_report.py` from the project root after restoring the saved validation probability files.

The original neural Model B history saved validation F1, accuracy, token MAE, and token RMSE for each epoch, but **did not save training or validation loss**. Its AdamW learning rate was constant at 0.0003. The recorded validation and learning-rate graphs use only those available values. A separate reproducibility rerun (CELL B19) is needed for an epoch-by-epoch train/validation loss curve; that curve must be labeled as a rerun, not the original training trace. Full test token regression metrics were not produced by the fixed ensemble test cell and should not be claimed.
