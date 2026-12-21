"""
10_train_ml_and_ensembles.py
=============================
STEP 10 -- Random Forest + XGBoost (Optuna-tuned), the Step-5 MLP, and ensembles E1-E4,
all on the SAME permanent 70/15/15 split, SAME train-only preprocessing and SAME targets as
Steps 5 and 8 (so every number is directly comparable with the baselines).

Targets: standardized 30-day CHANGE in BMI and weight; reported as predicted 30-day BMI / weight
(= pre-op + predicted change) and as the change itself (the harder, more honest number).

Models      : Ridge (Step 8 alpha re-fit here for the side-by-side), Random Forest, XGBoost, MLP
Tuning      : Optuna TPE on a training subsample (DTWIN_TUNE_TRAIN_ROWS) scored on a validation
              subsample (DTWIN_TUNE_VAL_ROWS); the TEST set is never used for any choice.
Ensembles   : consume member PREDICTIONS only (no raw features), weights fit on VALIDATION only
              E1 simple average of RF, XGB, MLP
              E2 inverse-validation-MSE weighted RF, XGB, MLP
              E3 non-negative stacking (NNLS on validation predictions) of RF, XGB, MLP
              E4 NNLS stacking of Ridge, RF, XGB, MLP
Uncertainty : patient-level bootstrap 95% CIs on test (DTWIN_N_BOOT, default 200); paired bootstrap
              difference vs carry-forward and vs the best single model.
Temporal    : with --temporal the same pipeline is re-run training only on years < the held-out
              year and testing on every held-out-year patient.

INPUT : outputs/04_final_scored.parquet or 03_scored.parquet, models/train_val_test_indices.json
OUTPUT: models/rf_*.joblib, xgb_*.json, ensemble_weights.json, model_params.json
        outputs/10_test_predictions.parquet
        outputs/excel/10_model_comparison.xlsx
        outputs/figures/10_model_comparison_4tile.png, 10_best_model_trend_all_years.png
Env   : DTWIN_OPTUNA_TRIALS (25), DTWIN_TUNE_TRAIN_ROWS (60000), DTWIN_TUNE_VAL_ROWS (20000),
        DTWIN_RF_MAX_TRAIN (300000), DTWIN_N_BOOT (200), DTWIN_N_JOBS
"""
import argparse
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import model_utils as mu
import utils

warnings.filterwarnings("ignore")
N_TRIALS = int(os.environ.get("DTWIN_OPTUNA_TRIALS", 25))
TUNE_TR = int(os.environ.get("DTWIN_TUNE_TRAIN_ROWS", 60000))
TUNE_VA = int(os.environ.get("DTWIN_TUNE_VAL_ROWS", 20000))
RF_MAX_TRAIN = int(os.environ.get("DTWIN_RF_MAX_TRAIN", 300000))
N_BOOT = int(os.environ.get("DTWIN_N_BOOT", 200))
N_JOBS = int(os.environ.get("DTWIN_N_JOBS", os.cpu_count() or 2))
SEED = config.RANDOM_SEED
T = mu.TARGET_NAMES


# ---------------------------------------------------------------------------
def make_xy(parts):
    Xtr, f2v, f2d = mu.build_feature_matrix(parts["train"])
    prep = mu.Preprocessor().fit(Xtr, mu.change_targets(parts["train"]))
    X = {k: prep.transform_X(mu.build_feature_matrix(v)[0]).values for k, v in parts.items()}
    Y = {k: prep.transform_Y(mu.change_targets(v)).values for k, v in parts.items()}
    return prep, X, Y, f2v, f2d


def to_outcomes(prep, parts, change_std):
    """standardized change predictions -> predicted 30-day BMI/weight and change in real units"""
    ch = prep.inverse_Y(change_std)
    out = {}
    for j, t in enumerate(T):
        out[f"PRED_{t}_CHANGE"] = ch[:, j]
        out[f"PRED_{t}_30D"] = parts[mu.TARGETS[t]["baseline"]].values + ch[:, j]
    return pd.DataFrame(out)


def val_rmse_std(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


# ---------------------------------------------------------------------------
# Random forest / XGBoost with Optuna
# ---------------------------------------------------------------------------
def tune_rf(Xtr, Ytr, Xva, Yva):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.RandomState(SEED)
    itr = rng.choice(len(Xtr), min(TUNE_TR, len(Xtr)), replace=False)
    iva = rng.choice(len(Xva), min(TUNE_VA, len(Xva)), replace=False)

    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 60, 200),
                 max_depth=trial.suggest_int("max_depth", 6, 24),
                 min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 100, log=True),
                 max_features=trial.suggest_float("max_features", 0.2, 1.0))
        m = RandomForestRegressor(**p, n_jobs=N_JOBS, random_state=SEED).fit(Xtr[itr], Ytr[itr])
        return float(np.mean((m.predict(Xva[iva]) - Yva[iva]) ** 2))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_TRIALS)
    return st.best_params, st


def tune_xgb(Xtr, Ytr, Xva, Yva):
    import optuna, xgboost as xgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.RandomState(SEED)
    itr = rng.choice(len(Xtr), min(TUNE_TR, len(Xtr)), replace=False)
    iva = rng.choice(len(Xva), min(TUNE_VA, len(Xva)), replace=False)

    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 600),
                 max_depth=trial.suggest_int("max_depth", 3, 10),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                 min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 50, log=True))
        m = xgb.XGBRegressor(**p, tree_method="hist", n_jobs=N_JOBS, random_state=SEED, early_stopping_rounds=None,
                             multi_strategy="one_output_per_tree").fit(Xtr[itr], Ytr[itr])
        return float(np.mean((m.predict(Xva[iva]) - Yva[iva]) ** 2))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_TRIALS)
    return st.best_params, st


def fit_xgb(params, Xtr, Ytr, Xva, Yva):
    import xgboost as xgb
    m = xgb.XGBRegressor(**params, tree_method="hist", n_jobs=N_JOBS, random_state=SEED,
                         early_stopping_rounds=30, multi_strategy="one_output_per_tree")
    m.fit(Xtr, Ytr, eval_set=[(Xva, Yva)], verbose=False)
    return m


# ---------------------------------------------------------------------------
# Metrics + bootstrap
# ---------------------------------------------------------------------------
def metrics_block(y, p):
    r = y - p
    return {"MAE": float(np.mean(np.abs(r))), "RMSE": float(np.sqrt(np.mean(r ** 2))),
            "R2": float(1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2)), "mean_error": float(np.mean(p - y)),
            "median_abs_error": float(np.median(np.abs(r))), "P90_abs_error": float(np.quantile(np.abs(r), .9))}


def boot_ci(y_by_model, n_boot=N_BOOT, seed=SEED):
    """y_by_model: dict name -> (y_true, y_pred) all on the same patients. Returns CI table + paired diffs."""
    names = list(y_by_model)
    n = len(next(iter(y_by_model.values()))[0])
    rng = np.random.RandomState(seed)
    stats = {k: {"MAE": [], "RMSE": []} for k in names}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        for k in names:
            y, p = y_by_model[k]
            r = y[idx] - p[idx]
            stats[k]["MAE"].append(np.mean(np.abs(r)))
            stats[k]["RMSE"].append(np.sqrt(np.mean(r ** 2)))
    ci = {k: {f"{m}_CI_low": float(np.quantile(v, .025)) for m, v in d.items()} |
             {f"{m}_CI_high": float(np.quantile(v, .975)) for m, v in d.items()} for k, d in stats.items()}
    return ci, stats


# ---------------------------------------------------------------------------
def run(parts, label):
    utils.log(f"[{label}] train {len(parts['train']):,} / val {len(parts['validation']):,} / test {len(parts['test']):,}")
    prep, X, Y, f2v, f2d = make_xy(parts)
    models, pred_std, info = {}, {k: {} for k in X}, {"n_features": X["train"].shape[1]}

    # Ridge ------------------------------------------------------------
    best = min(config.BASELINE_RIDGE_ALPHAS,
               key=lambda a: val_rmse_std(Y["validation"], Ridge(alpha=a).fit(X["train"], Y["train"]).predict(X["validation"])))
    ridge = Ridge(alpha=best).fit(X["train"], Y["train"]); models["Ridge"] = ridge
    info["ridge_alpha"] = best
    for k in X:
        pred_std[k]["Ridge"] = ridge.predict(X[k])

    # Random forest ------------------------------------------------------
    t0 = time.time(); rf_p, rf_study = tune_rf(X["train"], Y["train"], X["validation"], Y["validation"])
    rng = np.random.RandomState(SEED)
    sel = rng.choice(len(X["train"]), min(RF_MAX_TRAIN, len(X["train"])), replace=False)
    rf = RandomForestRegressor(**rf_p, n_jobs=N_JOBS, random_state=SEED).fit(X["train"][sel], Y["train"][sel])
    models["RandomForest"] = rf; info["rf_params"] = rf_p; info["rf_train_rows"] = int(len(sel))
    info["rf_seconds"] = round(time.time() - t0, 1)
    for k in X:
        pred_std[k]["RandomForest"] = rf.predict(X[k])
    utils.log(f"  RF tuned+fit in {info['rf_seconds']}s: {rf_p}")

    # XGBoost ------------------------------------------------------------
    t0 = time.time(); xg_p, xg_study = tune_xgb(X["train"], Y["train"], X["validation"], Y["validation"])
    xgm = fit_xgb(xg_p, X["train"], Y["train"], X["validation"], Y["validation"])
    models["XGBoost"] = xgm; info["xgb_params"] = xg_p; info["xgb_seconds"] = round(time.time() - t0, 1)
    for k in X:
        pred_std[k]["XGBoost"] = xgm.predict(X[k])
    utils.log(f"  XGB tuned+fit in {info['xgb_seconds']}s: {xg_p}")

    # MLP (params from Step 4 study if present else config default) ---------
    params, psrc = mu.load_best_mlp_params()
    t0 = time.time()
    mlp, hist, best_ep = mu.train_mlp(X["train"], Y["train"], X["validation"], Y["validation"], params,
                                      max_epochs=config.MLP_MAX_EPOCHS, patience=config.MLP_EARLY_STOPPING_PATIENCE)
    models["MLP"] = mlp; info["mlp_params"] = params; info["mlp_param_source"] = psrc; info["mlp_best_epoch"] = best_ep
    info["mlp_seconds"] = round(time.time() - t0, 1)
    for k in X:
        pred_std[k]["MLP"] = mu.predict(mlp, X[k])
    utils.log(f"  MLP trained in {info['mlp_seconds']}s ({psrc})")

    # Ensembles: weights on VALIDATION only --------------------------------
    members3 = ["RandomForest", "XGBoost", "MLP"]
    members4 = ["Ridge"] + members3
    ens_w = {}

    def stack(members):
        A = np.column_stack([pred_std["validation"][m].ravel() for m in members])
        w, _ = nnls(A, Y["validation"].ravel())
        return dict(zip(members, (w / w.sum()).tolist()))
    inv = {m: 1.0 / np.mean((pred_std["validation"][m] - Y["validation"]) ** 2) for m in members3}
    ens_w["E1_average"] = {m: 1 / 3 for m in members3}
    ens_w["E2_inverse_val_MSE"] = {m: v / sum(inv.values()) for m, v in inv.items()}
    ens_w["E3_NNLS_stack_RF_XGB_MLP"] = stack(members3)
    ens_w["E4_NNLS_stack_Ridge_RF_XGB_MLP"] = stack(members4)
    for e, w in ens_w.items():
        for k in X:
            pred_std[k][e] = sum(w[m] * pred_std[k][m] for m in w)

    # ---- real-unit predictions + metrics -------------------------------
    rows, preds_real = [], {}
    all_names = ["Ridge", "RandomForest", "XGBoost", "MLP"] + list(ens_w)
    for split in ("validation", "test"):
        fr = parts[split]
        for name in all_names:
            pr = to_outcomes(prep, fr, pred_std[split][name])
            if split == "test":
                preds_real[name] = pr
            for t in T:
                sp = mu.TARGETS[t]
                m30 = metrics_block(fr[sp["outcome"]].values, pr[f"PRED_{t}_30D"].values)
                mch = metrics_block(fr[sp["change"]].values, pr[f"PRED_{t}_CHANGE"].values)
                rows.append({"split": split, "model": name, "target": f"{t}_30D", **m30,
                             "R2_change": mch["R2"], "MAE_change": mch["MAE"]})
        for t in T:
            sp = mu.TARGETS[t]
            rows.append({"split": split, "model": "Carry-forward", "target": f"{t}_30D",
                         **metrics_block(fr[sp["outcome"]].values, fr[sp["baseline"]].values),
                         "R2_change": 0.0 if False else float(1 - np.sum(fr[sp["change"]] ** 2) / np.sum((fr[sp["change"]] - fr[sp["change"]].mean()) ** 2)),
                         "MAE_change": float(np.mean(np.abs(fr[sp["change"]])))})
            mean_ch = parts["train"][sp["change"]].mean()
            rows.append({"split": split, "model": "Mean-change predictor", "target": f"{t}_30D",
                         **metrics_block(fr[sp["outcome"]].values, fr[sp["baseline"]].values + mean_ch),
                         "R2_change": float(1 - np.sum((fr[sp["change"]] - mean_ch) ** 2) / np.sum((fr[sp["change"]] - fr[sp["change"]].mean()) ** 2)),
                         "MAE_change": float(np.mean(np.abs(fr[sp["change"]] - mean_ch)))})
    perf = pd.DataFrame(rows)

    # bootstrap CIs on test ---------------------------------------------
    te = parts["test"]
    ci_rows, paired = [], []
    for t in T:
        sp = mu.TARGETS[t]
        ybm = {n: (te[sp["outcome"]].values, preds_real[n][f"PRED_{t}_30D"].values) for n in all_names}
        ybm["Carry-forward"] = (te[sp["outcome"]].values, te[sp["baseline"]].values)
        ci, st = boot_ci(ybm)
        for n, d in ci.items():
            ci_rows.append({"target": f"{t}_30D", "model": n, **d})
        best_single = min(["RandomForest", "XGBoost", "MLP"], key=lambda n: np.mean(st[n]["RMSE"]))
        for n in all_names:
            for ref in ("Carry-forward", best_single):
                if n == ref:
                    continue
                dlt = np.array(st[n]["RMSE"]) - np.array(st[ref]["RMSE"])
                paired.append({"target": f"{t}_30D", "model": n, "vs": ref, "RMSE_diff_mean": float(dlt.mean()),
                               "CI_low": float(np.quantile(dlt, .025)), "CI_high": float(np.quantile(dlt, .975)),
                               "model_better_significantly": bool(np.quantile(dlt, .975) < 0)})
    ci_df, paired_df = pd.DataFrame(ci_rows), pd.DataFrame(paired)
    return dict(prep=prep, models=models, info=info, ens_w=ens_w, perf=perf, ci=ci_df, paired=paired_df,
                preds_real=preds_real, parts=parts, f2v=f2v, f2d=f2d, X=X, rf_study=rf_study, xg_study=xg_study)


# ---------------------------------------------------------------------------
def figures(res, tag=""):
    perf, parts, preds = res["perf"], res["parts"], res["preds_real"]
    te = perf[perf["split"] == "test"]
    order = ["Carry-forward", "Mean-change predictor", "Ridge", "RandomForest", "XGBoost", "MLP"] + list(res["ens_w"])
    colors = {"Carry-forward": "#999", "Mean-change predictor": "#bbb", "Ridge": "#6baed6", "RandomForest": "#74c476",
              "XGBoost": "#fd8d3c", "MLP": "#9e9ac8"}
    cols = [colors.get(m, "#d6616b") for m in order]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (t, metric, ttl) in zip(axes.ravel()[:3], [("BMI", "MAE", "(a) 30-day BMI: test MAE (kg/m$^2$)"),
                                                       ("WEIGHT", "MAE", "(b) 30-day weight: test MAE (kg)"),
                                                       ("BMI", "R2_change", "(c) R$^2$ of the predicted 30-day BMI CHANGE")]):
        s = te[te["target"] == f"{t}_30D"].set_index("model").reindex(order)
        ax.barh(order, s[metric].values, color=cols); ax.invert_yaxis(); ax.set_title(ttl, loc="left")
        for i, v in enumerate(s[metric].values):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax = axes[1, 1]
    best = te[(te["target"] == "BMI_30D") & (~te["model"].isin(["Carry-forward", "Mean-change predictor"]))].sort_values("MAE").iloc[0]["model"]
    y, p = parts["test"]["OUTCOME_BMI_30D"].values, preds[best]["PRED_BMI_30D"].values
    ax.hexbin(y, p, gridsize=60, bins="log", cmap="viridis", mincnt=1)
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]; ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("actual 30-day BMI"); ax.set_ylabel("predicted 30-day BMI"); ax.set_title(f"(d) best model on test: {best}", loc="left")
    fig.tight_layout(); utils.save_fig(fig, f"10_model_comparison_4tile{tag}")
    res["best_model"] = best

    # best model, all-year population trend (actual vs predicted mean by follow-up day, per operation year)
    te_df = parts["test"].reset_index(drop=True)
    pr = preds[best].reset_index(drop=True)
    d = pd.DataFrame({"yr": te_df["OPYEAR"], "day": te_df["FOLLOWUP_DAY"].round(), "act": te_df["OUTCOME_BMI_30D"] - te_df["BASELINE_BMI"],
                      "pred": pr["PRED_BMI_CHANGE"], "actw": te_df["WEIGHT_CHANGE_30D_KG"], "predw": pr["PRED_WEIGHT_CHANGE"]})
    d = d[(d["day"] >= 0) & (d["day"] <= 60)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cmap = plt.get_cmap("viridis", max(2, d["yr"].nunique()))
    for ax, a, b, lab in [(axes[0], "act", "pred", "BMI change (kg/m$^2$)"), (axes[1], "actw", "predw", "weight change (kg)")]:
        for i, (yr, g) in enumerate(d.groupby("yr")):
            gg = g.groupby("day")[[a, b]].mean()
            ax.plot(gg.index, gg[a], "o", ms=3, color=cmap(i), alpha=.6)
            ax.plot(gg.index, gg[b], "-", color=cmap(i), label=str(yr))
        ax.set_xlabel("follow-up day"); ax.set_ylabel(f"mean {lab}")
        ax.set_title(f"{best}: dots = observed, lines = predicted")
    axes[0].legend(title="operation year", fontsize=7, ncol=2)
    fig.tight_layout(); utils.save_fig(fig, f"10_best_model_trend_all_years{tag}")


def save_everything(res, tag=""):
    utils.ensure_dir(config.MODEL_DIR)
    joblib.dump(res["models"]["RandomForest"], os.path.join(config.MODEL_DIR, f"rf_bmi_weight_30d{tag}.joblib"), compress=3)
    res["models"]["XGBoost"].save_model(os.path.join(config.MODEL_DIR, f"xgb_bmi_weight_30d{tag}.json"))
    utils.save_json({**res["prep"].to_dict(), "feature_to_variable": res["f2v"], "feature_to_domain": res["f2d"]},
                    os.path.join(config.MODEL_DIR, f"tree_preprocessor{tag}.json"))
    utils.save_json({"ensemble_weights": res["ens_w"], "info": res["info"]}, os.path.join(config.MODEL_DIR, f"model_params{tag}.json"))
    te = res["parts"]["test"].reset_index(drop=True)
    out = te[["PATIENT_KEY", "CASEID", "OPYEAR", "FOLLOWUP_DAY", "BASELINE_BMI", "OUTCOME_BMI_30D",
              "BASELINE_WEIGHT_KG", "OUTCOME_WEIGHT_30D_KG"]].copy()
    for n, pr in res["preds_real"].items():
        out[f"PRED_BMI_30D__{n}"] = pr["PRED_BMI_30D"].values
        out[f"PRED_WEIGHT_30D__{n}"] = pr["PRED_WEIGHT_30D"].values
    out.to_parquet(os.path.join(config.OUTPUT_DIR, f"10_test_predictions{tag}.parquet"), index=False)
    perf = res["perf"]
    wide = perf[perf["split"] == "test"].pivot_table(index=["target", "model"], values=["MAE", "RMSE", "R2", "R2_change", "median_abs_error", "P90_abs_error", "mean_error"]).round(4).reset_index()
    info = pd.DataFrame([{"item": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v} for k, v in res["info"].items()])
    ew = pd.DataFrame([{"ensemble": e, "member": m, "weight": w} for e, d in res["ens_w"].items() for m, w in d.items()])
    sheets = {"1_test_summary": wide, "2_all_metrics": perf, "3_bootstrap_CI": res["ci"], "4_paired_diffs": res["paired"],
              "5_ensemble_weights": ew, "6_settings": info,
              "7_rf_optuna": res["rf_study"].trials_dataframe(), "8_xgb_optuna": res["xg_study"].trials_dataframe()}
    utils.save_excel_sheets(utils.excel_path(f"10_model_comparison{tag}.xlsx"), sheets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temporal", action="store_true", help="train on years < held-out year, test on the held-out year")
    args = ap.parse_args()
    utils.log("=" * 70); utils.log("STEP 10: RF + XGBoost + MLP + ENSEMBLES E1-E4"); utils.log("=" * 70)
    df, source = mu.load_scored_with_fallback()
    df["OPYEAR"] = df["OPYEAR"].astype(str)
    split = mu.get_or_create_split(df)
    parts = mu.split_frames(df, split)
    del df
    if args.temporal:
        hy = config.TEMPORAL_HOLDOUT_YEAR
        pool = pd.concat(parts.values(), ignore_index=True)
        older, held = pool[pool["OPYEAR"] != hy], pool[pool["OPYEAR"] == hy]
        rng = np.random.RandomState(SEED); msk = rng.rand(len(older)) < 0.85
        parts = {"train": older[msk].reset_index(drop=True), "validation": older[~msk].reset_index(drop=True),
                 "test": held.reset_index(drop=True)}
        tag = f"_temporal_{hy}"
    else:
        tag = ""
    res = run(parts, "temporal" if args.temporal else "main")
    figures(res, tag); save_everything(res, tag)
    t = res["perf"]; t = t[(t["split"] == "test")]
    utils.log("TEST (30-day BMI):\n" + t[t["target"] == "BMI_30D"][["model", "MAE", "RMSE", "R2", "R2_change"]].round(4).to_string(index=False))
    utils.log("Step 10 complete.")


if __name__ == "__main__":
    main()
