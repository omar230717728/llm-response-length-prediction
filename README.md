# Predicting LLM response length before generation

Given the current prompt, preceding conversation, and target model identity, we predict whether the next assistant response will be **short** (1–256), **medium** (257–768), or **long** (769+ tokens). Length is measured with `cl100k_base`, a common project tokenizer rather than each model's native tokenizer. The task is difficult because the same request can lead to different lengths, and long responses are rare. Work on [prompt-conditioned output-length distributions](https://arxiv.org/abs/2604.07931) motivates treating length as uncertain; our class boundaries and architecture are project choices.

We processed [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) into 1,480,803 response examples. Conversation/duplicate groups determine the train (1,059,139), validation (208,508), and test (213,156) splits. The source revision, rules, and counts are in [the data manifest](data/processed/manifest.json).

## Selected result

Model B combines a frozen text embedding with conversation-history features. Model C fine-tunes DistilBERT on the same task. Their selected ensemble averages probabilities equally and predicts long when its long probability reaches 0.275. Settings were selected on validation.

| Model | Test accuracy | Test macro F1 | Short F1 | Medium F1 | Long F1 |
|---|---:|---:|---:|---:|---:|
| B | 0.8272 | 0.6511 | 0.8843 | 0.6751 | 0.3938 |
| C, epoch 2 | — | 0.5735 | — | — | — |
| **B+C** | **0.8497** | **0.6759** | **0.8992** | **0.7211** | **0.4073** |

The long class remains difficult (920 test examples). Full precision, recall, confusion matrices, and figures are in the [B+C evaluation](reports/model_c_evaluation/fixed_blend/README.md). [Model B](reports/model_b_evaluation/README.md), [Model C](reports/model_c_evaluation/README.md), and [Model D](reports/model_d_evaluation/README.md) have separate reports. Model A is being completed by teammates; its reserved area is [here](model_a/README.md).

## Reproduce

1. Follow the [artifact and environment guide](docs/reproduce.md) to restore saved prediction files.
2. Install the evaluation dependencies listed there.
3. Run `python src/model_c/report_fixed_blend.py` from this directory. This checks sample IDs and probability arithmetic, recomputes metrics, and writes the figures in `reports/model_c_evaluation/fixed_blend/`.

Full data preparation, feature extraction, and training require the source dataset and the larger artifacts described in the guide. Code is under `src/data/`, `src/model_b/`, and `src/model_c/`. The [experiment record](docs/experiments.md) explains the methods tried, including unsuccessful ones. The [batching simulation](reports/model_c_evaluation/batching_simulation/README.md) is an offline allocation analysis, not a measured serving speedup.
