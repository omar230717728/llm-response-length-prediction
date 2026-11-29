"""Verify Model A metrics (including R^2) via src/shared/evaluate.py and plot A vs. B/C/B+C comparisons."""

import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Allow importing src.shared.evaluate from repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.shared.evaluate import classification_metrics, regression_metrics


def main():
    with open(os.path.join(REPO_ROOT, "models", "model_a", "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    data_dir = os.path.join(REPO_ROOT, cfg["data_dir"])
    art_dir = os.path.join(REPO_ROOT, cfg["artifacts_dir"])
    res_dir = os.path.join(REPO_ROOT, cfg["results_dir"])
    fig_dir = os.path.join(REPO_ROOT, cfg["figures_dir"])
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Load ground truth columns only
    df_gt = pd.read_parquet(
        os.path.join(data_dir, "examples.parquet"),
        columns=["sample_id", "split", "response_tokens", "length_class"],
    )

    summary = {}
    for split_name, fname in [("validation", "val_preds_model_a.parquet"), ("test", "test_preds_model_a.parquet")]:
        pred_path = os.path.join(art_dir, fname)
        df_pred = pd.read_parquet(pred_path)
        df_split = df_gt[df_gt["split"] == split_name].reset_index(drop=True)

        assert len(df_pred) == len(df_split), f"Row count mismatch on {split_name}"
        assert (df_pred["sample_id"].values == df_split["sample_id"].values).all(), f"sample_id mismatch on {split_name}"

        y_cls = df_split["length_class"].to_numpy(dtype=np.int32)
        p_cls = df_pred["predicted_class"].to_numpy(dtype=np.int32)
        y_reg = df_split["response_tokens"].to_numpy(dtype=np.float64)
        p_reg = np.clip(df_pred["predicted_tokens"].to_numpy(dtype=np.float64), 1.0, None)

        clf_m = classification_metrics(y_cls, p_cls)
        reg_m = regression_metrics(y_reg, p_reg)
        cm = confusion_matrix(y_cls, p_cls, labels=[0, 1, 2]).tolist()

        # Diagnostic regression slice excluding extreme >2048-token degenerate outputs
        cap_mask = y_reg <= 2048
        reg_cap_m = regression_metrics(y_reg[cap_mask], p_reg[cap_mask])

        summary[split_name] = {
            "n_rows": int(len(df_split)),
            "accuracy": round(float(clf_m["report"]["accuracy"]), 4),
            "macro_f1": round(float(clf_m["macro_f1"]), 4),
            "per_class": {
                "short": {k: round(float(v), 4) if k != "support" else int(v) for k, v in clf_m["report"]["0"].items()},
                "medium": {k: round(float(v), 4) if k != "support" else int(v) for k, v in clf_m["report"]["1"].items()},
                "long": {k: round(float(v), 4) if k != "support" else int(v) for k, v in clf_m["report"]["2"].items()},
            },
            "confusion_matrix_0_1_2": cm,
            "regression_unclipped_target": {
                "mae": round(float(reg_m["mae"]), 2),
                "rmse": round(float(reg_m["rmse"]), 2),
                "r2": round(float(reg_m["r2"]), 4),
                "median_ae": round(float(np.median(np.abs(y_reg - p_reg))), 2),
                "prediction_clipping": "lower bound 1.0, no upper clip; ground truth unclipped",
            },
            "regression_diagnostic_le_2048": {
                "n_rows": int(cap_mask.sum()),
                "mae": round(float(reg_cap_m["mae"]), 2),
                "rmse": round(float(reg_cap_m["rmse"]), 2),
                "r2": round(float(reg_cap_m["r2"]), 4),
            },
        }

    out_json = os.path.join(res_dir, "model_a_verified_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Verified Model A Summary:")
    print(json.dumps(summary, indent=2))

    # --- Comparison Figures: Model A vs. B, C, B+C (Test Set) ---
    # Reference B, C, B+C test metrics from root README.md
    sns.set_theme(style="whitegrid")

    a_test = summary["test"]
    models_overall = ["Model C\n(Fine-tuned\nDistilBERT)", "Model A\n(Features only,\nLGB+XGB)", "Model B\n(Frozen DistilBERT\n+ History)", "B+C Ensemble\n(Selected\nNeural Blend)"]
    macro_f1_vals = [0.5735, a_test["macro_f1"], 0.6511, 0.6759]
    acc_vals = [None, a_test["accuracy"], 0.8272, 0.8497]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#7f8c8d", "#e67e22", "#2980b9", "#1f4e78"]
    bars1 = axes[0].bar(models_overall, macro_f1_vals, color=colors, width=0.58)
    axes[0].set_ylim(0, 0.80)
    axes[0].set_ylabel("Macro F1 (Test)")
    axes[0].set_title("Test Macro F1 Comparison (213,156 rows)")
    for b, val in zip(bars1, macro_f1_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.4f}", ha="center", fontweight="bold")

    # Accuracy bar chart (models with reported test accuracy)
    acc_labels = ["Model A\n(Features only)", "Model B\n(Frozen + History)", "B+C Ensemble"]
    acc_plot_vals = [a_test["accuracy"], 0.8272, 0.8497]
    bars2 = axes[1].bar(acc_labels, acc_plot_vals, color=["#e67e22", "#2980b9", "#1f4e78"], width=0.5)
    axes[1].set_ylim(0.65, 0.92)
    axes[1].set_ylabel("Accuracy (Test)")
    axes[1].set_title("Test Accuracy Comparison (213,156 rows)")
    for b, val in zip(bars2, acc_plot_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.008, f"{val:.4f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "model_a_vs_bcd_test_comparison.png"), dpi=200)
    plt.close()

    # Figure 2: Per-class Test F1 (Model A vs Model B vs B+C)
    classes = ["Short (1-256)", "Medium (257-768)", "Long (769+)"]
    a_cls_f1 = [
        a_test["per_class"]["short"]["f1-score"],
        a_test["per_class"]["medium"]["f1-score"],
        a_test["per_class"]["long"]["f1-score"],
    ]
    b_cls_f1 = [0.8843, 0.6751, 0.3938]
    bc_cls_f1 = [0.8992, 0.7211, 0.4073]

    x = np.arange(len(classes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5))
    r1 = ax.bar(x - w, a_cls_f1, width=w, label="Model A (Features only)", color="#e67e22")
    r2 = ax.bar(x, b_cls_f1, width=w, label="Model B (Frozen DistilBERT + History)", color="#2980b9")
    r3 = ax.bar(x + w, bc_cls_f1, width=w, label="B+C Ensemble", color="#1f4e78")

    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1-Score (Test)")
    ax.set_title("Per-Class Test F1: Model A vs. Model B vs. B+C Ensemble")
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "model_a_vs_bc_class_f1.png"), dpi=200)
    plt.close()

    print(f"Saved comparison figures to {fig_dir}")


if __name__ == "__main__":
    main()