"""Evaluate frozen Model A boosters on the sealed test split, export predictions, and generate figures."""

import gc
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.model_a.features import build_or_load_engineered_features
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

    cache_path = os.path.join(art_dir, "engineered_features_model_a.parquet")
    df_eng = build_or_load_engineered_features(data_dir, cache_path)

    meta_cols = [
        "sample_id", "model_id", "split", "turn_index",
        "input_truncated", "response_tokens", "length_class",
    ]
    df_meta = pd.read_parquet(os.path.join(data_dir, "examples.parquet"), columns=meta_cols)
    assert (df_meta["sample_id"].values == df_eng["sample_id"].values).all(), "Row alignment mismatch"

    feat_cols = [c for c in df_eng.columns if c != "sample_id"]
    model_categories = sorted(df_meta["model_id"].unique().tolist())

    test_mask = (df_meta["split"] == "test").values
    X_te = df_eng.loc[test_mask, feat_cols].reset_index(drop=True)
    X_te["model_id"] = pd.Categorical(df_meta.loc[test_mask, "model_id"].values, categories=model_categories)

    meta_te = df_meta.loc[test_mask].reset_index(drop=True)
    y_te_cls = meta_te["length_class"].to_numpy(dtype=np.int32)
    y_te_reg = meta_te["response_tokens"].to_numpy(dtype=np.float64)

    del df_eng, df_meta
    gc.collect()

    mult = np.array(cfg["selected_classification"]["class_multipliers"], dtype=np.float32)
    w_reg = cfg["selected_regression"]["weights"]

    lgb_clf = lgb.Booster(model_file=os.path.join(art_dir, "lgb_clf_unw.txt"))
    xgb_clf = xgb.Booster(model_file=os.path.join(art_dir, "xgb_clf_unw.json"))
    lgb_reg_l1 = lgb.Booster(model_file=os.path.join(art_dir, "lgb_reg_l1.txt"))
    xgb_reg_l1 = xgb.Booster(model_file=os.path.join(art_dir, "xgb_reg_l1.json"))
    lgb_reg_log = lgb.Booster(model_file=os.path.join(art_dir, "lgb_reg_log.txt"))
    xgb_reg_log = xgb.Booster(model_file=os.path.join(art_dir, "xgb_reg_log.json"))

    dmat_te = xgb.DMatrix(X_te, enable_categorical=True)

    t0 = time.perf_counter()
    probs = 0.5 * lgb_clf.predict(X_te).astype(np.float32) + 0.5 * xgb_clf.predict(dmat_te).astype(np.float32)
    pred_cls = (probs * mult).argmax(axis=1).astype(np.int32)
    clf_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred_tok = (
        w_reg[0] * np.clip(lgb_reg_l1.predict(X_te), 1.0, None)
        + w_reg[1] * np.clip(xgb_reg_l1.predict(dmat_te), 1.0, None)
        + w_reg[2] * np.clip(np.expm1(lgb_reg_log.predict(X_te)), 1.0, None)
        + w_reg[3] * np.clip(np.expm1(xgb_reg_log.predict(dmat_te)), 1.0, None)
    ).astype(np.float32)
    reg_sec = time.perf_counter() - t1

    clf_m = classification_metrics(y_te_cls, pred_cls)
    reg_m = regression_metrics(y_te_reg, pred_tok)
    cm = confusion_matrix(y_te_cls, pred_cls, labels=[0, 1, 2])

    cap_mask = y_te_reg <= 2048
    reg_cap = regression_metrics(y_te_reg[cap_mask], pred_tok[cap_mask])

    test_summary = {
        "split": "test",
        "n_rows": int(len(X_te)),
        "frozen_multipliers": mult.tolist(),
        "accuracy": round(float(clf_m["report"]["accuracy"]), 4),
        "macro_f1": round(float(clf_m["macro_f1"]), 4),
        "per_class": {
            "short": {k: round(float(v), 4) if k != "support" else int(v) for k, v in clf_m["report"]["0"].items()},
            "medium": {k: round(float(v), 4) if k != "support" else int(v) for k, v in clf_m["report"]["1"].items()},
            "long": {k: round(float(v), 4) if k != "support" else int(v) for k, v in clf_m["report"]["2"].items()},
        },
        "confusion_matrix_0_1_2": cm.tolist(),
        "regression_unclipped_target": {
            "mae": round(float(reg_m["mae"]), 2),
            "rmse": round(float(reg_m["rmse"]), 2),
            "r2": round(float(reg_m["r2"]), 4),
            "median_ae": round(float(np.median(np.abs(y_te_reg - pred_tok))), 2),
            "clipping": cfg["regression_clipping_convention"]["note"],
        },
        "regression_diagnostic_le_2048": {
            "n_rows": int(cap_mask.sum()),
            "mae": round(float(reg_cap["mae"]), 2),
            "rmse": round(float(reg_cap["rmse"]), 2),
            "r2": round(float(reg_cap["r2"]), 4),
        },
        "latency_ms_per_example": {
            "clf": round(float(clf_sec / len(X_te) * 1000), 4),
            "reg": round(float(reg_sec / len(X_te) * 1000), 4),
        },
    }

    with open(os.path.join(res_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)

    df_test_out = pd.DataFrame({
        "sample_id": meta_te["sample_id"].values,
        "predicted_class": pred_cls,
        "p_short": probs[:, 0],
        "p_medium": probs[:, 1],
        "p_long": probs[:, 2],
        "predicted_tokens": pred_tok,
    })
    assert df_test_out["sample_id"].is_unique
    assert np.allclose(df_test_out[["p_short", "p_medium", "p_long"]].sum(axis=1), 1.0, atol=1e-4)
    df_test_out.to_parquet(os.path.join(art_dir, "test_preds_model_a.parquet"), index=False)

    sns.set_theme(style="whitegrid")
    labels = ["short", "medium", "long"]
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(cm, annot=True, fmt=",", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Model A Test Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title("Model A Test Confusion Matrix (Row-Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "confusion_matrix_test.png"), dpi=200)
    plt.close()

    fnames = list(X_te.columns)
    imp_clf = pd.Series(lgb_clf.feature_importance(importance_type="gain"), index=fnames).sort_values(ascending=False).head(15)
    imp_reg = pd.Series(lgb_reg_l1.feature_importance(importance_type="gain"), index=fnames).sort_values(ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    imp_clf[::-1].plot(kind="barh", ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Top 15 Features - Classification (LGBM Gain)")
    axes[0].set_xlabel("Total Gain")

    imp_reg[::-1].plot(kind="barh", ax=axes[1], color="#d96b27")
    axes[1].set_title("Top 15 Features - Regression L1 (LGBM Gain)")
    axes[1].set_xlabel("Total Gain")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "feature_importance_model_a.png"), dpi=200)
    plt.close()

    print("Test summary:")
    print(json.dumps(test_summary, indent=2))


if __name__ == "__main__":
    main()