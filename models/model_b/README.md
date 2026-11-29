# Model B

Frozen DistilBERT embeddings, numeric/model metadata, and preceding-answer history feed a LightGBM classifier and neural head. The final rule averages their probabilities and uses a 0.35 long threshold. [Training code](../../src/model_b/) includes extraction, history tree and neural training, plus the historical test program. [Measured validation/test results and plots](../../reports/model_b_evaluation/README.md) are in the report. The selected checkpoint collection is `model_b_today_backup.zip`, stored outside Git.

Model B is a component of the selected B+C ensemble. For reproducible metric checking, use the [artifact guide](../../docs/reproduce.md). Running B on a fresh prompt requires reproducing its feature extraction and history representation, which has not yet been packaged as a single command.
