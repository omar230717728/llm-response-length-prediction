"""Run validation inference, tune classification multipliers on validation only, and export val predictions."""

import gc
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import f1_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.model_a.features import build_or_load_engineered_features
from src.shared.evaluate import classification_metrics, regression_metrics


def tune_class_multipliers(probs: np.ndarray, y_true: np.ndarray):
    """Find class multipliers [1.0, w_med, w_long] maximizing Macro F1 on validation."""
    best_f1 = -1.0
    best_w = (1.0, 1.0, 1.0)

    for w1 in [0.9, 1.1, 1.3, 1.5, 1.8]:
        for w2 in [2.0, 4.0, 6.0, 10.0, 15.0, 25.0, 40.0]:
            preds = (probs * np.array([1.0, w1, w2], dtype=np.float32)).argmax(axis=1)
            score = f1_score(y_true, preds, average="macro", zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_w = (1.0, w1, w2)

    def loss_fn(params):
        w = np.array([1.0, max(0.2, params[0]), max(0.5, params[1])], dtype=np.float32)
        preds = (probs * w).argmax(axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    opt = minimize(loss_fn, x0=[best_w[1], best_w[2]], method="Nelder-Mead", options={"maxiter": 80})
    final_w = [1.0, round(float(max(0.2, opt.x[0])), 4), round(float(max(0.5, opt.x[1])), 4)]
    final_preds = (probs * np.array(final_w, dtype=np.float32)).argmax(axis=1).astype(np.int32)
    return final_w, final_preds


def main():
    with open(os.path.join(REPO_ROOT, "models", "model_a", "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    data_dir = os.path.join(REPO_ROOT, cfg["data_dir"])
    art_dir = os.path.join(REPO_ROOT, cfg["artifacts_dir"])
    res_dir = os.path.join(REPO_ROOT, cfg["results_dir"])
    os.makedirs(res_dir, exist_ok=True)

    cache_path = os.path.join(art_dir, "engineered_features_model_a.parquet")
    df_eng = build_or_load_engineered_features(data_dir, cache_path)

    meta_cols = ["sample_id", "model_id", "split", "response_tokens", "length_class"]
    df_meta = pd.read_parquet(os.path.join(data_dir, "examples.parquet"), columns=meta_cols)
    assert (df_meta["sample_id"].values == df_eng["sample_id"].values).all(), "Row alignment mismatch"

    feat_cols = [c for c in df_eng.columns if c != "sample_id"]
    model_categories = sorted(df_meta["model_id"].unique().tolist())

    val_mask = (df_meta["split"] == "validation").values
    X_va = df_eng.loc[val_mask, feat_cols].reset_index(drop=True)
    X_va["model_id"] = pd.Categorical(df_meta.loc[val_mask, "model_id"].values, categories=model_categories)

    meta_va = df_meta.loc[val_mask].reset_index(drop=True)
    y_va_cls = meta_va["length_class"].to_numpy(dtype=np.int32)
    y_va_reg = meta_va["response_tokens"].to_numpy(dtype=np.float64)

    del df_eng, df_meta
    gc.collect()

    # Load native boosters (cross-version safe)
    lgb_clf = lgb.Booster(model_file=os.path.join(art_dir, "lgb_clf_unw.txt"))
    xgb_clf = xgb.Booster(model_file=os.path.join(art_dir, "xgb_clf_unw.json"))
    lgb_reg_l1 = lgb.Booster(model_file=os.path.join(art_dir, "lgb_reg_l1.txt"))
    xgb_reg_l1 = xgb.Booster(model_file=os.path.join(art_dir, "xgb_reg_l1.json"))
    lgb_reg_log = lgb.Booster(model_file=os.path.join(art_dir, "lgb_reg_log.txt"))
    xgb_reg_log = xgb.Booster(model_file=os.path.join(art_dir, "xgb_reg_log.json"))

    dmat_va = xgb.DMatrix(X_va, enable_categorical=True)

    t0 = time.perf_counter()
    p_lgb = lgb_clf.predict(X_va).astype(np.float32)
    p_xgb = xgb_clf.predict(dmat_va).astype(np.float32)
    blend_probs = 0.5 * p_lgb + 0.5 * p_xgb
    tuned_mult, pred_cls = tune_class_multipliers(blend_probs, y_va_cls)
    clf_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    w_reg = cfg["selected_regression"]["weights"]
    pred_tok = (
        w_reg[0] * np.clip(lgb_reg_l1.predict(X_va), 1.0, None)
        + w_reg[1] * np.clip(xgb_reg_l1.predict(dmat_va), 1.0, None)
        + w_reg[2] * np.clip(np.expm1(lgb_reg_log.predict(X_va)), 1.0, None)
        + w_reg[3] * np.clip(np.expm1(xgb_reg_log.predict(dmat_va)), 1.0, None)
    ).astype(np.float32)
    reg_sec = time.perf_counter() - t1

    clf_m = classification_metrics(y_va_cls, pred_cls)
    reg_m = regression_metrics(y_va_reg, pred_tok)

    val_summary = {
        "split": "validation",
        "n_rows": int(len(X_va)),
        "tuned_class_multipliers": tuned_mult,
        "accuracy": round(float(clf_m["report"]["accuracy"]), 4),
        "macro_f1": round(float(clf_m["macro_f1"]), 4),
        "regression_unclipped_target": {
            "mae": round(float(reg_m["mae"]), 2),
            "rmse": round(float(reg_m["rmse"]), 2),
            "r2": round(float(reg_m["r2"]), 4),
        },
        "inference_sec": {"clf": round(clf_sec, 2), "reg": round(reg_sec, 2)},
    }

    with open(os.path.join(res_dir, "validation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    df_val_out = pd.DataFrame({
        "sample_id": meta_va["sample_id"].values,
        "predicted_class": pred_cls,
        "p_short": blend_probs[:, 0],
        "p_medium": blend_probs[:, 1],
        "p_long": blend_probs[:, 2],
        "predicted_tokens": pred_tok,
    })
    assert np.allclose(df_val_out[["p_short", "p_medium", "p_long"]].sum(axis=1), 1.0, atol=1e-4)
    df_val_out.to_parquet(os.path.join(art_dir, "val_preds_model_a.parquet"), index=False)

    print("Validation summary:")
    print(json.dumps(val_summary, indent=2))


if __name__ == "__main__":
    main()