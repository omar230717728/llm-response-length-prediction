"""Train Model A ensemble members (LightGBM + XGBoost) using train/validation splits only."""

import gc
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.model_a.features import build_or_load_engineered_features


def load_config():
    with open(os.path.join(REPO_ROOT, "models", "model_a", "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    cfg = load_config()
    seed = cfg["seed"]
    data_dir = os.path.join(REPO_ROOT, cfg["data_dir"])
    art_dir = os.path.join(REPO_ROOT, cfg["artifacts_dir"])
    os.makedirs(art_dir, exist_ok=True)

    cache_path = os.path.join(art_dir, "engineered_features_model_a.parquet")
    df_eng = build_or_load_engineered_features(data_dir, cache_path)

    meta_cols = ["sample_id", "model_id", "split", "response_tokens", "length_class"]
    df_meta = pd.read_parquet(os.path.join(data_dir, "examples.parquet"), columns=meta_cols)
    assert (df_meta["sample_id"].values == df_eng["sample_id"].values).all(), "Row alignment mismatch"

    feat_cols = [c for c in df_eng.columns if c != "sample_id"]
    model_categories = sorted(df_meta["model_id"].unique().tolist())

    train_mask = (df_meta["split"] == "train").values
    val_mask = (df_meta["split"] == "validation").values

    X_tr = df_eng.loc[train_mask, feat_cols].reset_index(drop=True)
    X_va = df_eng.loc[val_mask, feat_cols].reset_index(drop=True)
    X_tr["model_id"] = pd.Categorical(df_meta.loc[train_mask, "model_id"].values, categories=model_categories)
    X_va["model_id"] = pd.Categorical(df_meta.loc[val_mask, "model_id"].values, categories=model_categories)

    y_tr_clf = df_meta.loc[train_mask, "length_class"].to_numpy(dtype=np.int32)
    y_va_clf = df_meta.loc[val_mask, "length_class"].to_numpy(dtype=np.int32)

    y_tr_reg = df_meta.loc[train_mask, "response_tokens"].to_numpy(dtype=np.float32)
    y_va_reg = df_meta.loc[val_mask, "response_tokens"].to_numpy(dtype=np.float32)
    y_tr_log = np.log1p(y_tr_reg)
    y_va_log = np.log1p(y_va_reg)

    del df_eng, df_meta
    gc.collect()

    print(f"Training Model A on {len(X_tr):,} rows (early stopping on {len(X_va):,} validation rows)")

    lgb_p = cfg["lightgbm_params"]
    xgb_p = cfg["xgboost_params"]

    # 1. LightGBM classifier
    t0 = time.time()
    lgb_clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=lgb_p["n_estimators"],
        learning_rate=lgb_p["learning_rate"],
        num_leaves=lgb_p["num_leaves"],
        min_child_samples=lgb_p["min_child_samples"],
        subsample=lgb_p["subsample"],
        subsample_freq=lgb_p["subsample_freq"],
        colsample_bytree=lgb_p["colsample_bytree"],
        reg_alpha=lgb_p["reg_alpha"],
        reg_lambda=lgb_p["reg_lambda"],
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_clf.fit(
        X_tr, y_tr_clf,
        eval_set=[(X_va, y_va_clf)],
        callbacks=[lgb.early_stopping(lgb_p["early_stopping_rounds"], verbose=False)],
    )
    lgb_clf.booster_.save_model(os.path.join(art_dir, "lgb_clf_unw.txt"))
    print(f"Saved lgb_clf_unw.txt (best_iter={lgb_clf.best_iteration_}) in {time.time() - t0:.1f}s")
    del lgb_clf
    gc.collect()

    # 2. XGBoost classifier
    t0 = time.time()
    xgb_clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method=xgb_p["tree_method"],
        enable_categorical=True,
        n_estimators=xgb_p["n_estimators"],
        learning_rate=xgb_p["learning_rate"],
        max_depth=xgb_p["max_depth"],
        min_child_weight=xgb_p["min_child_weight"],
        subsample=xgb_p["subsample"],
        colsample_bytree=xgb_p["colsample_bytree"],
        reg_alpha=xgb_p["reg_alpha"],
        reg_lambda=xgb_p["reg_lambda"],
        early_stopping_rounds=xgb_p["early_stopping_rounds"],
        random_state=seed,
        n_jobs=-1,
    )
    xgb_clf.fit(X_tr, y_tr_clf, eval_set=[(X_va, y_va_clf)], verbose=False)
    xgb_clf.get_booster().save_model(os.path.join(art_dir, "xgb_clf_unw.json"))
    print(f"Saved xgb_clf_unw.json (best_iter={xgb_clf.best_iteration}) in {time.time() - t0:.1f}s")
    del xgb_clf
    gc.collect()

    # 3. LightGBM regressors
    for name, obj, y_tr_t, y_va_t in [
        ("lgb_reg_l1", "regression_l1", y_tr_reg, y_va_reg),
        ("lgb_reg_log", "regression", y_tr_log, y_va_log),
    ]:
        t0 = time.time()
        reg = lgb.LGBMRegressor(
            objective=obj,
            n_estimators=lgb_p["n_estimators"],
            learning_rate=lgb_p["learning_rate"],
            num_leaves=lgb_p["num_leaves"],
            min_child_samples=lgb_p["min_child_samples"],
            subsample=lgb_p["subsample"],
            subsample_freq=lgb_p["subsample_freq"],
            colsample_bytree=lgb_p["colsample_bytree"],
            reg_alpha=lgb_p["reg_alpha"],
            reg_lambda=lgb_p["reg_lambda"],
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            X_tr, y_tr_t,
            eval_set=[(X_va, y_va_t)],
            callbacks=[lgb.early_stopping(lgb_p["early_stopping_rounds"], verbose=False)],
        )
        reg.booster_.save_model(os.path.join(art_dir, f"{name}.txt"))
        print(f"Saved {name}.txt (best_iter={reg.best_iteration_}) in {time.time() - t0:.1f}s")
        del reg
        gc.collect()

    # 4. XGBoost regressors
    for name, obj, metric, y_tr_t, y_va_t in [
        ("xgb_reg_l1", "reg:absoluteerror", "mae", y_tr_reg, y_va_reg),
        ("xgb_reg_log", "reg:squarederror", "rmse", y_tr_log, y_va_log),
    ]:
        t0 = time.time()
        reg = xgb.XGBRegressor(
            objective=obj,
            eval_metric=metric,
            tree_method=xgb_p["tree_method"],
            enable_categorical=True,
            n_estimators=xgb_p["n_estimators"],
            learning_rate=xgb_p["learning_rate"],
            max_depth=xgb_p["max_depth"],
            min_child_weight=xgb_p["min_child_weight"],
            subsample=xgb_p["subsample"],
            colsample_bytree=xgb_p["colsample_bytree"],
            reg_alpha=xgb_p["reg_alpha"],
            reg_lambda=xgb_p["reg_lambda"],
            early_stopping_rounds=xgb_p["early_stopping_rounds"],
            random_state=seed,
            n_jobs=-1,
        )
        reg.fit(X_tr, y_tr_t, eval_set=[(X_va, y_va_t)], verbose=False)
        reg.get_booster().save_model(os.path.join(art_dir, f"{name}.json"))
        print(f"Saved {name}.json (best_iter={reg.best_iteration}) in {time.time() - t0:.1f}s")
        del reg
        gc.collect()

    print("All 6 portable Model A boosters saved to:", art_dir)


if __name__ == "__main__":
    main()