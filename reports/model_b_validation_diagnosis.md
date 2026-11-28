# Model B validation diagnosis

Training completed on all 1,480,803 prepared examples using frozen DistilBERT input embeddings. The held-out test set has not been used.

| Model | Accuracy | Macro F1 | Short F1 | Medium F1 | Long F1 | Token MAE | Token RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 embedding | 0.7396 | 0.4595 | 0.8249 | 0.5077 | 0.0459 | 100.14 | 602.79 |
| B2 embedding and metadata | 0.7617 | 0.4809 | 0.8398 | 0.5514 | 0.0517 | 220.40 | 33236.04 |

The long class has 4,839 of 1,059,139 training examples (0.46%). A 90% overall accuracy target does not establish useful long-class performance. The current long-class F1 near 0.05 is the chief classification failure.

B2 has seven validation token predictions above 10,000. Its regression code exponentiates a linear log-token prediction and clips the log value at 16, permitting about 8.9 million tokens. Several predictions hit this ceiling. B1 has no predictions above 10,000. The observed response-token distribution is also heavy-tailed: the validation maximum is 152,694 and the full-data maximum is 738,447.

The current trainer is three passes of linear SGD models on frozen embeddings. Stronger classification and a bounded or robust token-count estimator should be evaluated on validation before touching the test set. Report macro F1 and every class F1 alongside accuracy; report token MAE, RMSE, and quantiles of absolute error. A 90% target is an aspiration, not a measured or guaranteed outcome.
