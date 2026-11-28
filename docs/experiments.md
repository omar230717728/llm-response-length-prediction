# Completed experiments and decisions

The [chronological research log](../reports/model_b_research_log.md) contains settings and measured results. This page is a short index, with model reports carrying the graphs and full metrics.

| Attempt | Measured outcome | Decision |
|---|---|---|
| B: frozen embeddings, history features, tree/neural ensemble | Test macro F1 0.6511; long F1 0.3938 | Keep as component |
| C: DistilBERT fine-tuning, epoch 2 | Standalone test macro F1 0.5735; contributes to blend | Keep epoch 2 |
| B+C, equal probability blend | Test macro F1 0.6759; long F1 0.4073 | Selected result |
| Rare-class-focused training/oversampling trial | Validation macro F1 fell from 0.5972 baseline to at most 0.4413 in that trial | Rejected; rare recall rose while precision and overall F1 fell |
| D: moderate class weights, one extra epoch | Standalone validation macro F1 0.5837 versus C epoch-2 0.5695 | Retain experiment, not selected |
| B+D | Full-validation macro F1 0.6602 versus B+C 0.6618 under the same rule | No consistent gain |
| C input-budget repair at inference | Full-validation macro F1 0.5650 versus original C 0.5695 | Did not replace trained input format |
| Ordinal, lexical, threshold and first-turn specialist experiments | See research log and `reports/model_d_evaluation/` | No demonstrated improvement over selected blend |

**Augmentation was not run.** A rewritten prompt has no verified response-length label for the original target model; copying the old label would create questionable supervision. External-data audits found only limited exact-model, nonoverlapping candidates. These were audits, not additional training data. Focal loss was discussed but not established as a completed successful experiment.

The ensemble has no jointly trained loss curve. Component graphs use only recorded measurements; Model B's original per-epoch loss was not logged. See [B](../reports/model_b_evaluation/README.md), [C and blend](../reports/model_c_evaluation/fixed_blend/README.md), and [D](../reports/model_d_evaluation/README.md) for valid graphs and class-level metrics. A C+D blend has not been evaluated. The historical test set was viewed during development; the detailed [B+C evaluation provenance](../reports/model_c_evaluation/fixed_blend/README.md#evaluation-provenance) states its scope.
