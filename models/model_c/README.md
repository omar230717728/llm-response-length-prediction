# Model C

The full DistilBERT encoder was fine-tuned on the shared train split. Epoch 2 is selected; [training code](../../src/model_c/kaggle_finetune_distilbert.py) records the 512-token format, batch and optimizer settings. [Validation history and figures](../../reports/model_c_evaluation/README.md) explain why epoch 3 was rejected. `epoch2/best.pt` is the selected checkpoint outside Git.

C contributes to the selected B+C blend. The [evaluation script](../../src/model_c/report_fixed_blend.py) verifies saved B/C probabilities and rebuilds test metrics; its required artifacts are listed in the [guide](../../docs/reproduce.md).
