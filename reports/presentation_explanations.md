# Model B presentation explanations

**Canonical ongoing project record:** [Model B research and decision log](model_b_research_log.md). Use that log for the professor presentation and update it after every material experiment.

## Current measured result and presentation message

The fixed blend combines Model B's frozen-embedding/history predictors with fine-tuned Model C epoch 2. Model C alone did not outperform B in macro F1, but their probability blend improved test macro F1 from 65.11% to 67.59% and accuracy from 82.72% to 84.97%. The greatest class-F1 improvement was medium (67.51% to 72.11%). Long F1 reached 40.73%, but long recall remains 32.72%; do not present the rare-class problem as solved. The fixed rule was chosen on validation, and Model B's test results had already been seen before the blend was developed. Disclose that evaluation history. [Verified report and presentation figures](model_c_evaluation/fixed_blend/README.md).

Explain the complementary result as an observation: the two approaches made sufficiently different errors for the blend to help on these data. It is not proof that every ensemble improves a model. Explain why epoch 3 was rejected: train loss improved while validation loss and macro F1 worsened. Show the fixed-probe loss graph, not an invented smooth training history. The blend has no jointly trained epoch loss curve.

The confidence experiment is a limitation to discuss: a cutoff fixed on validation produces 90.96% accuracy on 80.49% of test rows, but long recall on retained cases is only 5.05%. Therefore selective accuracy must always be reported with coverage, class support and per-class metrics; it is not 90.96% accuracy for the complete task.

[Robust Length Prediction](https://arxiv.org/abs/2604.07931) motivates modeling output-length uncertainty using repeated generations of a prompt. Its ProD methods use additional target-model information and repeated responses that our current data setup does not provide. This supports a research discussion, not a claim that we reproduced its scores or proved a ceiling for this dataset.

## Practical-value simulation completed on 2026-11-27–28

In a static output-padding simulation using 213,156 requests, queues were kept separate by target LLM and reordering was limited to 256-request pools. For batches of 32, the blend reduced allocated output-token slots by 18.98% versus FIFO, compared with 8.52% for input-length sorting. This corresponds to 23.00% less wasted padding. These percentages are allocation proxies, not measured GPU speedups; the simulation excludes model-prediction overhead, continuous batching and arrival latency. Extreme recorded response lengths prompted a separate hypothetical 8,192-token-cap scenario, where blend slot saving was 24.94%. Both scenarios and the large-label caveat must be disclosed. [Simulation report and figures](model_c_evaluation/batching_simulation/README.md).

## Why compare a frozen Qwen3-0.6B representation?

Our first Model B predictor used mean-pooled DistilBERT prompt embeddings. Its best nonlinear predictor reached 0.5972 validation macro F1, with weak recognition of the rare long-response class. This result motivates testing whether the input representation limits performance.

Qwen3-0.6B is a small generative language model. We use it as a **frozen feature extractor**: it reads each prompt, and a separate predictor learns from its internal representation to estimate response length. We do not fine-tune Qwen3, and it does not generate the target responses. Features from a generative model might carry length-related information that the DistilBERT averages miss, but this is a hypothesis to test, not an established result on our dataset.

We chose the 0.6B size to keep the comparison feasible on Kaggle GPU. We first extract features for a controlled set of about 65,000 rows, including all rare long-class examples, and compare both representations on the same rows. We will compute features for all 1,480,803 examples only if the measured improvement justifies the cost.

Explain to the professor: the project objective is accurate, useful prediction of the next response's token length before generation. The encoder, loss function, and classifier are methods chosen by evidence. Report the dataset, split, baselines, accuracy, macro F1, each class's precision/recall/F1, token-count errors, and practical token-budget coverage. Do not imply that research results from other datasets guarantee results on ours.

Relevant prior work: [Scout Before You Route](https://arxiv.org/html/2611.09028v1) uses frozen small-LLM prefill activations to predict other models' token counts; [Predicting LLM Output Length via Entropy-Guided Representations](https://arxiv.org/html/2602.11812v1) investigates length prediction from model activations. Our experiment differs in data, representation, and evaluation, so scores are not directly comparable.
