"""Run SVM and PCA (95% variance) course-method experiments on validation and build progression plots."""

import gc
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    root_mean_squared_error,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.model_a.features import build_or_load_engineered_features

SKEWED_COLS = [
    "char_count", "word_count", "line_count", "question_count",
    "exclamation_count", "code_marker_count", "colon_count",
    "avg_word_length", "turn_index", "prompt_tokens", "history_tokens",
    "p_char_len", "p_word_cnt", "p_line_cnt", "exp_len_val", "total_input_tokens",
]


def eval_clf(y_true, y_pred, run_name, fit_sec):
    rec = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    prec = precision_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    f1_per = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "run": run_name,
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "short_rec": round(float(rec[0]), 4),
        "medium_rec": round(float(rec[1]), 4),
        "long_rec": round(float(rec[2]), 4),
        "long_prec": round(float(prec[2]), 4),
        "long_f1": round(float(f1_per[2]), 4),
        "fit_sec": round(float(fit_sec), 1),
    }


def eval_reg(y_true, y_pred, run_name, fit_sec):
    y_hat = np.clip(y_pred, 1.0, None)
    return {
        "run": run_name,
        "mae": round(float(mean_absolute_error(y_true, y_hat)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_hat)), 2),
        "fit_sec": round(float(fit_sec), 1),
    }


def build_scaled_matrices(df_eng, df_meta, feat_cols, train_mask, val_mask):
    tr_num = df_eng.loc[train_mask, feat_cols].astype(np.float32).copy()
    va_num = df_eng.loc[val_mask, feat_cols].astype(np.float32).copy()
    for col in SKEWED_COLS:
        if col in tr_num.columns:
            tr_num[col] = np.log1p(np.clip(tr_num[col].to_numpy(), 0.0, None))
            va_num[col] = np.log1p(np.clip(va_num[col].to_numpy(), 0.0, None))

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(tr_num.to_numpy(dtype=np.float32)).astype(np.float32)
    X_va_s = scaler.transform(va_num.to_numpy(dtype=np.float32)).astype(np.float32)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    X_tr_m = ohe.fit_transform(df_meta.loc[train_mask, ["model_id"]])
    X_va_m = ohe.transform(df_meta.loc[val_mask, ["model_id"]])

    return np.hstack([X_tr_s, X_tr_m]), np.hstack([X_va_s, X_va_m])


def make_progression_and_analysis_plots(res_dir, fig_dir, df_extra_clf, df_extra_reg, pca_meta):
    sns.set_theme(style="whitegrid")

    df_s2_clf = pd.read_csv(os.path.join(res_dir, "step2_a0_a1_clf_val.csv"))
    df_s2_reg = pd.read_csv(os.path.join(res_dir, "step2_a0_a1_reg_val.csv"))
    df_s4_clf = pd.read_csv(os.path.join(res_dir, "step4_model_a_clf_val.csv"))
    df_s4_reg = pd.read_csv(os.path.join(res_dir, "step4_model_a_reg_val.csv"))

    def pick_row(df, prefix):
        m = df[df["run"].str.startswith(prefix)]
        return m.iloc[0] if len(m) else None

    # --- Plot 1: Worst-to-Best Classification Progression (Validation) ---
    clf_ladder = [
        ("A0: Majority\nBaseline", pick_row(df_s2_clf, "A0_Majority_Baseline")),
        ("A1: LogReg\n(15 base feats)", pick_row(df_s2_clf, "A1_LogReg_C1.0_cwbalanced")),
        ("A4: AdaBoost\n(d=3, 250k)", pick_row(df_s4_clf, "A4_AdaBoost_d3")),
        ("A1+: Linear SVM\n(41 feats, bal)", pick_row(df_extra_clf, "A1plus_LinearSVC_cwbalanced")),
        ("A1+: LogReg\n(41 feats)", pick_row(df_s4_clf, "A1plus_LogReg_cwNone")),
        ("A4: Random Forest\n(Bagging, bal)", pick_row(df_s4_clf, "A4_RandomForest_cwbalanced")),
        ("A4: XGBoost\n(41 feats)", pick_row(df_s4_clf, "A4_XGB_unweighted")),
        ("A4: LightGBM\n(41 feats)", pick_row(df_s4_clf, "A4_LGBM_unweighted")),
        ("A5: LGB+XGB\nTuned Blend", pick_row(df_s4_clf, "A5_Blend_LGB_XGB_tuned")),
    ]
    clf_ladder = [(lbl, r) for lbl, r in clf_ladder if r is not None]
    clf_ladder.sort(key=lambda item: float(item[1]["macro_f1"]))

    labels = [x[0] for x in clf_ladder]
    f1_vals = [float(x[1]["macro_f1"]) for x in clf_ladder]
    acc_vals = [float(x[1]["accuracy"]) for x in clf_ladder]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    b1 = ax.bar(x - w / 2, f1_vals, width=w, label="Macro F1 (Primary)", color="#1f4e78")
    b2 = ax.bar(x + w / 2, acc_vals, width=w, label="Accuracy", color="#95a5a6")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 0.94)
    ax.set_ylabel("Validation Score")
    ax.set_title("Model A Classification Progression: Worst to Best (Validation, 208,508 rows)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "progression_classification_val.png"), dpi=200)
    plt.close()

    # --- Plot 2: Worst-to-Best Regression Progression (Validation MAE) ---
    reg_ladder = [
        ("A1: Ridge\n(Raw target)", pick_row(df_s2_reg, "A1_Ridge_raw_a100")),
        ("A4: AdaBoost\n(log1p, 250k)", pick_row(df_s4_reg, "A4_AdaBoost_log1p")),
        ("A0: Median\nBaseline", pick_row(df_s2_reg, "A0_Median_Baseline")),
        ("A1: Ridge\n(15 feats, log1p)", pick_row(df_s2_reg, "A1_Ridge_log1p_a100")),
        ("A1+: Ridge\n(41 feats, log1p)", pick_row(df_s4_reg, "A1plus_Ridge_log1p")),
        ("A4: Random Forest\n(Bagging, log1p)", pick_row(df_s4_reg, "A4_RandomForest_log1p")),
        ("A4: XGBoost\n(L1 MAE)", pick_row(df_s4_reg, "A4_XGB_Reg_L1")),
        ("A4: LightGBM\n(L1 MAE)", pick_row(df_s4_reg, "A4_LGBM_Reg_L1")),
        ("A5: LGB+XGB\nAll-4 Blend", pick_row(df_s4_reg, "A5_Blend_All4")),
    ]
    reg_ladder = [(lbl, r) for lbl, r in reg_ladder if r is not None]
    reg_ladder.sort(key=lambda item: float(item[1]["mae"]), reverse=True)

    r_labels = [x[0] for x in reg_ladder]
    mae_vals = [float(x[1]["mae"]) for x in reg_ladder]
    colors = ["#c0392b" if v > 129.0 else ("#d96b27" if v > 90.0 else "#1f7a5c") for v in mae_vals]

    fig, ax = plt.subplots(figsize=(13, 5.2))
    bars = ax.bar(r_labels, mae_vals, color=colors, width=0.58)
    for bar, v in zip(bars, mae_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    ax.axhline(129.48, color="black", linestyle="--", linewidth=1.1, label="Median Baseline (129.48)")
    ax.set_ylim(0, max(mae_vals) + 18)
    ax.set_ylabel("Validation MAE (Tokens, Lower is Better)")
    ax.set_title("Model A Regression Progression: Worst to Best (Validation, Unclipped Targets)")
    ax.legend()
    plt.xticks(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "progression_regression_val.png"), dpi=200)
    plt.close()

    # --- Plot 3: PCA (95% Variance) Before vs. After Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cum_var = np.array(pca_meta["cumulative_explained_variance"])
    axes[0].plot(np.arange(1, len(cum_var) + 1), cum_var, marker="o", markersize=3, color="#2980b9")
    axes[0].axhline(0.95, color="#c0392b", linestyle="--", label="95% Variance Threshold")
    axes[0].axvline(pca_meta["n_components_95"], color="#1f7a5c", linestyle="--", label=f"Selected: {pca_meta['n_components_95']} / {pca_meta['n_features_original']} comps")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Explained Variance")
    axes[0].set_title("PCA Cumulative Explained Variance (Train Split)")
    axes[0].legend(loc="lower right")

    # Compare Full vs PCA Macro-F1 for LogReg, LinearSVC, LightGBM
    pairs = [
        ("LogReg\n(unweighted)", float(pick_row(df_s4_clf, "A1plus_LogReg_cwNone")["macro_f1"]), float(pick_row(df_extra_clf, "PCA95_LogReg_cwNone")["macro_f1"])),
        ("LogReg\n(balanced)", float(pick_row(df_s4_clf, "A1plus_LogReg_cwbalanced")["macro_f1"]), float(pick_row(df_extra_clf, "PCA95_LogReg_cwbalanced")["macro_f1"])),
        ("Linear SVM\n(balanced)", float(pick_row(df_extra_clf, "A1plus_LinearSVC_cwbalanced")["macro_f1"]), float(pick_row(df_extra_clf, "PCA95_LinearSVC_cwbalanced")["macro_f1"])),
        ("LightGBM\n(unweighted)", float(pick_row(df_s4_clf, "A4_LGBM_unweighted")["macro_f1"]), float(pick_row(df_extra_clf, "PCA95_LGBM_unweighted")["macro_f1"])),
    ]
    p_lbls = [p[0] for p in pairs]
    full_scores = [p[1] for p in pairs]
    pca_scores = [p[2] for p in pairs]

    px = np.arange(len(p_lbls))
    pw = 0.34
    pb1 = axes[1].bar(px - pw / 2, full_scores, width=pw, label=f"Full Features ({pca_meta['n_features_original']})", color="#2b5c8f")
    pb2 = axes[1].bar(px + pw / 2, pca_scores, width=pw, label=f"PCA 95% ({pca_meta['n_components_95']} comps)", color="#e67e22")
    for bars in (pb1, pb2):
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(px)
    axes[1].set_xticklabels(p_lbls)
    axes[1].set_ylim(0, 0.70)
    axes[1].set_ylabel("Validation Macro F1")
    axes[1].set_title("Effect of PCA (95% Variance) Across Model Families")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "pca_before_after_comparison.png"), dpi=200)
    plt.close()

    # --- Plot 4: Imbalance Handling Trade-off (Unweighted vs Balanced vs Multiplier Tuning) ---
    imb_rows = [
        ("LGBM\nUnweighted", pick_row(df_s4_clf, "A4_LGBM_unweighted")),
        ("LGBM\nBalanced", pick_row(df_s4_clf, "A4_LGBM_balanced")),
        ("XGB\nUnweighted", pick_row(df_s4_clf, "A4_XGB_unweighted")),
        ("XGB\nBalanced", pick_row(df_s4_clf, "A4_XGB_balanced")),
        ("LGB+XGB Blend\nTuned Multipliers", pick_row(df_s4_clf, "A5_Blend_LGB_XGB_tuned")),
    ]
    i_lbls = [r[0] for r in imb_rows]
    i_f1 = [float(r[1]["macro_f1"]) for r in imb_rows]
    i_acc = [float(r[1]["accuracy"]) for r in imb_rows]
    i_lrec = [float(r[1]["long_rec"]) for r in imb_rows]

    ix = np.arange(len(i_lbls))
    iw = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ib1 = ax.bar(ix - iw, i_f1, width=iw, label="Macro F1", color="#1f4e78")
    ib2 = ax.bar(ix, i_acc, width=iw, label="Accuracy", color="#27ae60")
    ib3 = ax.bar(ix + iw, i_lrec, width=iw, label="Long-Class Recall", color="#e67e22")
    for bars in (ib1, ib2, ib3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(ix)
    ax.set_xticklabels(i_lbls)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("Validation Score")
    ax.set_title("Class-Imbalance Strategy Trade-off: Unweighted vs. Balanced Weights vs. Multiplier Tuning")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "imbalance_strategy_tradeoff.png"), dpi=200)
    plt.close()


def main():
    with open(os.path.join(REPO_ROOT, "models", "model_a", "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = cfg["seed"]
    data_dir = os.path.join(REPO_ROOT, cfg["data_dir"])
    art_dir = os.path.join(REPO_ROOT, cfg["artifacts_dir"])
    res_dir = os.path.join(REPO_ROOT, cfg["results_dir"])
    fig_dir = os.path.join(REPO_ROOT, cfg["figures_dir"])
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    cache_path = os.path.join(art_dir, "engineered_features_model_a.parquet")
    df_eng = build_or_load_engineered_features(data_dir, cache_path)
    df_meta = pd.read_parquet(
        os.path.join(data_dir, "examples.parquet"),
        columns=["sample_id", "model_id", "split", "response_tokens", "length_class"],
    )
    assert (df_meta["sample_id"].values == df_eng["sample_id"].values).all()

    feat_cols = [c for c in df_eng.columns if c != "sample_id"]
    train_mask = (df_meta["split"] == "train").values
    val_mask = (df_meta["split"] == "validation").values

    y_tr_clf = df_meta.loc[train_mask, "length_class"].to_numpy(dtype=np.int32)
    y_va_clf = df_meta.loc[val_mask, "length_class"].to_numpy(dtype=np.int32)
    y_tr_reg = df_meta.loc[train_mask, "response_tokens"].to_numpy(dtype=np.float32)
    y_va_reg = df_meta.loc[val_mask, "response_tokens"].to_numpy(dtype=np.float32)
    y_tr_log = np.log1p(y_tr_reg)

    print("Building scaled feature matrices (fit strictly on train)...")
    X_tr_full, X_va_full = build_scaled_matrices(df_eng, df_meta, feat_cols, train_mask, val_mask)
    n_orig = X_tr_full.shape[1]
    print(f"Full scaled matrix: train={X_tr_full.shape}, val={X_va_full.shape}")

    del df_eng, df_meta
    gc.collect()

    extra_clf = []
    extra_reg = []

    # --- 1. Linear SVM (LinearSVC, primal dual=False for fast convergence on 1M rows) ---
    for cw in [None, "balanced"]:
        run_name = f"A1plus_LinearSVC_cw{cw}"
        t0 = time.time()
        svm = LinearSVC(C=1.0, class_weight=cw, dual=False, max_iter=1000, tol=1e-3, random_state=seed)
        svm.fit(X_tr_full, y_tr_clf)
        preds = svm.predict(X_va_full)
        res = eval_clf(y_va_clf, preds, run_name, time.time() - t0)
        extra_clf.append(res)
        print(f"{run_name:<30} | Macro-F1={res['macro_f1']:.4f} | Acc={res['accuracy']:.4f} | Long-Rec={res['long_rec']:.4f} ({res['fit_sec']}s)")
        del svm

    # --- 2. PCA (95% Variance Retention, fit strictly on train) ---
    t0 = time.time()
    pca_full = PCA(svd_solver="full", random_state=seed).fit(X_tr_full)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    pca = PCA(n_components=n_comp_95, svd_solver="full", random_state=seed)
    X_tr_pca = pca.fit_transform(X_tr_full).astype(np.float32)
    X_va_pca = pca.transform(X_va_full).astype(np.float32)
    pca_fit_sec = time.time() - t0
    print(f"\nPCA fitted in {pca_fit_sec:.1f}s: {n_orig} -> {n_comp_95} components ({cum_var[n_comp_95 - 1]*100:.2f}% variance)")

    # Free full matrices before running PCA models
    del X_tr_full, X_va_full, pca_full
    gc.collect()

    pca_meta = {
        "n_features_original": int(n_orig),
        "n_components_95": int(n_comp_95),
        "explained_variance_95": round(float(cum_var[n_comp_95 - 1]), 4),
        "pca_fit_sec": round(float(pca_fit_sec), 2),
        "cumulative_explained_variance": [round(float(v), 5) for v in cum_var],
    }

    # --- 3. Models on PCA-Reduced Features ---
    for cw in [None, "balanced"]:
        run_name = f"PCA95_LogReg_cw{cw}"
        t0 = time.time()
        clf = LogisticRegression(C=1.0, class_weight=cw, solver="lbfgs", max_iter=300, random_state=seed)
        clf.fit(X_tr_pca, y_tr_clf)
        preds = clf.predict(X_va_pca)
        res = eval_clf(y_va_clf, preds, run_name, time.time() - t0)
        extra_clf.append(res)
        print(f"{run_name:<30} | Macro-F1={res['macro_f1']:.4f} | Acc={res['accuracy']:.4f} | Long-Rec={res['long_rec']:.4f} ({res['fit_sec']}s)")
        del clf

    for cw in [None, "balanced"]:
        run_name = f"PCA95_LinearSVC_cw{cw}"
        t0 = time.time()
        svm = LinearSVC(C=1.0, class_weight=cw, dual=False, max_iter=1000, tol=1e-3, random_state=seed)
        svm.fit(X_tr_pca, y_tr_clf)
        preds = svm.predict(X_va_pca)
        res = eval_clf(y_va_clf, preds, run_name, time.time() - t0)
        extra_clf.append(res)
        print(f"{run_name:<30} | Macro-F1={res['macro_f1']:.4f} | Acc={res['accuracy']:.4f} | Long-Rec={res['long_rec']:.4f} ({res['fit_sec']}s)")
        del svm

    # LightGBM on PCA features (same hyperparameters as full LightGBM for fair comparison)
    lgb_p = cfg["lightgbm_params"]
    t0 = time.time()
    lgb_pca = lgb.LGBMClassifier(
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
    lgb_pca.fit(
        X_tr_pca, y_tr_clf,
        eval_set=[(X_va_pca, y_va_clf)],
        callbacks=[lgb.early_stopping(lgb_p["early_stopping_rounds"], verbose=False)],
    )
    preds = lgb_pca.predict(X_va_pca)
    res = eval_clf(y_va_clf, preds, f"PCA95_LGBM_unweighted_it{lgb_pca.best_iteration_}", time.time() - t0)
    extra_clf.append(res)
    print(f"{res['run']:<30} | Macro-F1={res['macro_f1']:.4f} | Acc={res['accuracy']:.4f} | Long-Rec={res['long_rec']:.4f} ({res['fit_sec']}s)")
    del lgb_pca

    # Ridge Regression on PCA features
    t0 = time.time()
    reg = Ridge(alpha=10.0, random_state=seed)
    reg.fit(X_tr_pca, y_tr_log)
    preds = np.expm1(reg.predict(X_va_pca))
    res = eval_reg(y_va_reg, preds, "PCA95_Ridge_log1p_a10", time.time() - t0)
    extra_reg.append(res)
    print(f"{res['run']:<30} | MAE={res['mae']:6.2f} | RMSE={res['rmse']:6.2f} ({res['fit_sec']}s)")

    df_extra_clf = pd.DataFrame(extra_clf)
    df_extra_reg = pd.DataFrame(extra_reg)

    df_extra_clf.to_csv(os.path.join(res_dir, "step4_svm_pca_clf_val.csv"), index=False)
    df_extra_reg.to_csv(os.path.join(res_dir, "step4_svm_pca_reg_val.csv"), index=False)
    with open(os.path.join(res_dir, "pca_summary.json"), "w", encoding="utf-8") as f:
        json.dump(pca_meta, f, indent=2)

    print("\nGenerating progression, PCA, and imbalance trade-off figures...")
    make_progression_and_analysis_plots(res_dir, fig_dir, df_extra_clf, df_extra_reg, pca_meta)

    print("\n=== EXTRA COURSE EXPERIMENTS (SVM & PCA, Validation) ===")
    print(df_extra_clf.to_string(index=False))
    print("\n=== EXTRA REGRESSION (PCA Ridge, Validation) ===")
    print(df_extra_reg.to_string(index=False))
    print(f"\nSaved CSVs and 4 new figures to {fig_dir}")


if __name__ == "__main__":
    main()