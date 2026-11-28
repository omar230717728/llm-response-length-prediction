# Model C: DistilBERT fine tuning, first two epochs

**Task:** Predict short (1–256), medium (257–768), or long (769+) response length from the prompt and target model. The DistilBERT backbone and classification head were fine tuned on all 1,059,139 training rows. Metrics below use all 208,508 validation rows. Model B is the previously selected fixed ensemble on the same validation set.

| Validation metric | Model B | Model C, epoch 1 | Model C, epoch 2 |
|---|---:|---:|---:|
| Accuracy | 82.22% | 84.15% | **84.54%** |
| Macro F1 | **63.79%** | 54.21% | 56.95% |
| Short F1 | 88.00% | 89.19% | **89.42%** |
| Medium F1 | 67.40% | 71.80% | **72.76%** |
| Long F1 | **35.97%** | 1.62% | 8.67% |
| Long recall | — | 0.82% (7/856) | 4.67% (40/856) |
| Balanced accuracy | — | 53.87% | 55.66% |
| Train cross-entropy, fixed 10k sample | — | 0.3149 | 0.2735 |
| Validation cross-entropy, fixed 10k sample | — | 0.3512 | 0.3455 |

Epoch 2 improves accuracy, macro F1, and validation loss over epoch 1. Training loss falls faster than validation loss, so the gap increases; two observations are insufficient to establish an overfitting trend. The long class remains the main weakness: 40 correct long predictions out of 856 actual long responses. The 84.54% accuracy should therefore not be presented alone.

The original training and loss plots contain **one point per completed epoch**. They cannot show within-epoch learning behavior because batch losses were not logged. The learning rate was constant at 2×10⁻⁵, so a learning-rate curve is flat by design. Batch-level loss plots require logging in a future run; the missing history cannot be reconstructed from these checkpoints.

These are development-validation results, not an independent final test for Model C. Model B's test result was previously measured separately. No Model C test score is claimed here. Keep both `epoch2/last.pt` (resume state) and `epoch2/best.pt` (best validation macro F1 among these two epochs).

Source: `epoch2/metrics.json`. See `epoch2/training_curves.png` and `epoch2/class_f1_curves.png` for the original plots.
