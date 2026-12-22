"""
13_publication_figures.py
==========================
Main publication Figures 3-7. Every panel is drawn from files the earlier steps wrote -- nothing is typed in.
(Figures 1 and 2 are the framework / methodology diagrams and are made by hand, not here.)

  Fig 3  Patient phenotyping, ALL years, whole population (MBSAQIP only)
         row 1: total-score UMAP + PhenoGraph clusters, cluster x domain-score heat-map
         row 2: domain-wise UMAP + PhenoGraph clusters (one panel per domain)
         reads  outputs/07_embeddings_fit_sample.parquet   (written by 07_phenograph_clustering.py)
  Fig 4  Correlation matrix grouped by domain, ALL years, whole population (every patient, 1.6M rows)
         left: variable-level Spearman matrix of the 0-100 severity scores, grouped by domain
         right: domain-score / total-score / baseline-BMI / 30-day %BMI-change matrix
         reads  outputs/03_scored.parquet (or 04_final_scored.parquet -- *_SCORE_CLINICAL columns are used when present)
  Fig 5  Model performance, 2024 HELD-OUT TEST set (models trained on 2017-2023 only)
         A baselines | B Ridge/RF/XGBoost/MLP | C ensembles; BMI (top) and weight (bottom); MAE with 95% bootstrap CI.
         Panel D (literature comparison) is NOT drawn: the cited papers have not been verified against full text.
         reads  outputs/10_test_predictions_temporal_2024.parquet  (written by `10_train_ml_and_ensembles.py --temporal`)
  Fig 6  Post-operative BMI / weight prediction, 2024 test set
         A,B population-level observed vs predicted mean by follow-up day (95% CI, n per day)
         C,D actual vs predicted
  Fig 7  SHAP for the XGBoost model, 2024 test set (exact TreeSHAP)
         A,B global importance (BMI, weight) | C beeswarm (BMI change) | D domain-level attribution
         reads  models/xgb_bmi_weight_30d_temporal_2024.json, models/tree_preprocessor_temporal_2024.json

Tables behind every figure are written next to it:  outputs/tables/fig{3..7}_*.csv

Run:  python 13_publication_figures.py [--only 3 4 5 6 7] [--best-model NAME]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config
import model_utils as mu
import scoring_engine as se
import utils

HOLDOUT = config.TEMPORAL_HOLDOUT_YEAR
TAG = f"_temporal_{HOLDOUT}"
DOMAINS = list(config.VARIABLE_RATIONALE.keys())
DOMAIN_COLOR = {"Adiposity": "#d95f02", "Metabolic": "#7570b3", "Behavioral": "#1b9e77",
                "Socio-Environmental": "#e7298a", mu.TIME_DOMAIN: "#666666"}
TABLE_DIR = os.path.join(config.OUTPUT_DIR, "tables")


def save_table(df, name):
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(os.path.join(TABLE_DIR, name), index=False)


def predictions():
    p = os.path.join(config.OUTPUT_DIR, f"10_test_predictions{TAG}.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"Missing {p} -- run `python 10_train_ml_and_ensembles.py --temporal` first.")
    return pd.read_parquet(p)


# ---------------------------------------------------------------------------------------------------------
# Figure 3 -- phenotyping
# ---------------------------------------------------------------------------------------------------------
def scatter_clusters(ax, x, y, labels, title):
    ids = sorted(set(labels) - {-1})
    cmap = plt.get_cmap("tab20")
    m = labels == -1
    if m.any():
        ax.scatter(x[m], y[m], s=1, color="lightgrey", alpha=.5, rasterized=True)
    for i, c in enumerate(ids):
        m = labels == c
        ax.scatter(x[m], y[m], s=1.5, color=cmap(i % 20), alpha=.6, rasterized=True)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])


def figure3():
    p = os.path.join(config.OUTPUT_DIR, "07_embeddings_fit_sample.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"Missing {p} -- run 07_phenograph_clustering.py first.")
    e = pd.read_parquet(p)
    score_cols = [f"{d}_SCORE" for d in DOMAINS]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.5))
    # row 1: total score
    ax = axes[0, 0]
    scatter_clusters(ax, e["TOTAL_UMAP1"].values, e["TOTAL_UMAP2"].values, e["TOTAL_CLUSTER"].values,
                     f"A  Total-score UMAP, PhenoGraph clusters\n(n={len(e):,} fit sample, all years)")
    ax = axes[0, 1]
    years = sorted(e["OPYEAR"].astype(str).unique()); cm = plt.get_cmap("viridis")
    for i, y in enumerate(years):
        m = (e["OPYEAR"].astype(str) == y).values
        ax.scatter(e.loc[m, "TOTAL_UMAP1"], e.loc[m, "TOTAL_UMAP2"], s=1, color=cm(i / max(len(years) - 1, 1)), alpha=.4, rasterized=True, label=y)
    ax.legend(markerscale=8, fontsize=7, ncol=2); ax.set_title("B  Same embedding by operation year", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    prof = e[e["TOTAL_CLUSTER"] >= 0].groupby("TOTAL_CLUSTER")[score_cols].mean()
    sizes = e["TOTAL_CLUSTER"].value_counts().sort_index()
    ax = axes[0, 2]
    z = (prof - e[score_cols].mean()) / e[score_cols].std()
    im = ax.imshow(z.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(score_cols))); ax.set_xticklabels([c.replace("_SCORE", "") for c in score_cols], rotation=30, ha="right", fontsize=8)
    step = max(1, len(z) // 18)
    ax.set_yticks(range(0, len(z), step)); ax.set_yticklabels([f"cl {c} (n={sizes[c]:,})" for c in z.index[::step]], fontsize=7)
    fig.colorbar(im, ax=ax, label="cluster mean domain score, z vs all patients"); ax.set_title("C  Cluster profile by domain score", fontsize=9)
    ax = axes[0, 3]; s = sizes[sizes.index >= 0]
    ax.bar(s.index.astype(str), s.values, color="darkcyan"); ax.set_title("D  Cluster sizes (fit sample)", fontsize=9)
    ax.set_xlabel("cluster (sorted by id)"); ax.set_ylabel("patients")
    ax.set_xticks(range(0, len(s), 5)); ax.set_xticklabels(s.index.astype(str)[::5], fontsize=7)
    # row 2: domain-wise
    for ax, d in zip(axes[1], DOMAINS):
        lab = e[f"{d}_CLUSTER"].values
        scatter_clusters(ax, e[f"{d}_UMAP1"].values, e[f"{d}_UMAP2"].values, lab,
                         f"{'EFGH'[DOMAINS.index(d)]}  {d}: {len(set(lab) - {-1})} clusters")
    fig.suptitle("Figure 3. MBSAQIP patient phenotyping, all years pooled\n"
                 "Row 1: total-score UMAP/PhenoGraph.  Row 2: domain-wise UMAP/PhenoGraph (each domain on its own variables). "
                 f"UMAP n_neighbors={config.UMAP_N_NEIGHBORS}, min_dist={config.UMAP_MIN_DIST}, PhenoGraph k={config.PHENOGRAPH_K}. "
                 "UMAP is for visualisation; clusters come from PhenoGraph.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93))
    utils.save_fig(fig, "fig3_phenotyping")
    prof.insert(0, "n_fit_sample", sizes[prof.index].values)
    save_table(prof.reset_index(), "fig3_total_cluster_profiles.csv")


# ---------------------------------------------------------------------------------------------------------
# Figure 4 -- correlation matrix
# ---------------------------------------------------------------------------------------------------------
def spearman_matrix(df):
    """Spearman = Pearson on ranks. Each column is ranked once over the whole population (NaN kept), then
    pairwise-complete Pearson on the ranks. Binary 0/100 severity columns therefore give the rank-biserial-type
    association. 1.6M rows are used -- no subsampling."""
    ranks = df.rank(method="average", na_option="keep").astype("float32")
    return ranks.corr(method="pearson", min_periods=1000)


def figure4():
    path = config.SCORED_PATH if os.path.exists(config.SCORED_PATH) else os.path.join(config.OUTPUT_DIR, "03_scored.parquet")
    import pyarrow.parquet as pq
    names = pq.read_schema(path).names
    var_cols, var_dom = [], []
    for d in DOMAINS:
        for v in se.available_variables(d):
            c = f"{v}__SEVERITY"
            if c in names:
                var_cols.append(c); var_dom.append(d)
    suffix = "_SCORE_CLINICAL" if f"{DOMAINS[0]}_SCORE_CLINICAL" in names else "_SCORE"
    score_cols = [f"{d}{suffix}" for d in DOMAINS] + [f"TOTAL_PHENOTYPE{suffix}"]
    extra = ["BASELINE_BMI", "BMI_PCT_CHANGE_30D"]
    df = pd.read_parquet(path, columns=var_cols + score_cols + extra).astype("float32")
    n = len(df)
    cv = spearman_matrix(df[var_cols]); cs = spearman_matrix(df[score_cols + extra])
    lab_v = [c.replace("__SEVERITY", "") for c in var_cols]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(21, 10), gridspec_kw={"width_ratios": [1.6, 1]})
    im = a1.imshow(cv.values, cmap="RdBu_r", vmin=-1, vmax=1)
    a1.set_xticks(range(len(lab_v))); a1.set_xticklabels(lab_v, rotation=90, fontsize=8)
    a1.set_yticks(range(len(lab_v))); a1.set_yticklabels(lab_v, fontsize=8)
    for tick, d in zip(a1.get_xticklabels(), var_dom): tick.set_color(DOMAIN_COLOR[d])
    for tick, d in zip(a1.get_yticklabels(), var_dom): tick.set_color(DOMAIN_COLOR[d])
    bounds = [i for i in range(1, len(var_dom)) if var_dom[i] != var_dom[i - 1]]
    for b in bounds:
        a1.axhline(b - .5, color="k", lw=1.2); a1.axvline(b - .5, color="k", lw=1.2)
    start = 0
    for d in DOMAINS:
        k = var_dom.count(d)
        if k:
            a1.text(-0.3, start + k / 2 - .5, d, rotation=90, va="center", ha="center", transform=a1.get_yaxis_transform(),
                    color=DOMAIN_COLOR[d], fontsize=10, fontweight="bold")
        start += k
    fig.colorbar(im, ax=a1, fraction=.04, label="Spearman rho"); a1.set_title(f"A  Variable-level severity scores (n = {n:,} patients, all years)")
    lab_s = [c.replace(suffix, "").replace("TOTAL_PHENOTYPE", "TOTAL") for c in score_cols] + ["Baseline BMI", "30-day % BMI change"]
    im = a2.imshow(cs.values, cmap="RdBu_r", vmin=-1, vmax=1)
    a2.set_xticks(range(len(lab_s))); a2.set_xticklabels(lab_s, rotation=60, ha="right", fontsize=8)
    a2.set_yticks(range(len(lab_s))); a2.set_yticklabels(lab_s, fontsize=8)
    for i in range(len(lab_s)):
        for j in range(len(lab_s)):
            a2.text(j, i, f"{cs.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    a2.set_title("B  Domain scores, total score, baseline BMI, 30-day % BMI change (pairwise-complete n; outcome n < total)")
    a2.title.set_fontsize(9)
    fig.suptitle("Figure 4. Correlation structure of the scoring variables, grouped by domain. Spearman rho on 0-100 severity scores; "
                 "MOBILITY_DEVICE and PRIORITY exist only for 2017-2019 (their correlations use those years).", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    utils.save_fig(fig, "fig4_correlation")
    out = cv.copy(); out.index = lab_v; out.columns = lab_v
    out.insert(0, "domain", var_dom); save_table(out.reset_index(names="variable"), "fig4_variable_spearman.csv")
    o2 = cs.copy(); o2.index = lab_s; o2.columns = lab_s; save_table(o2.reset_index(names="item"), "fig4_score_spearman.csv")


# ---------------------------------------------------------------------------------------------------------
# Figure 5 -- model metrics (2024 test)
# ---------------------------------------------------------------------------------------------------------
PANELS = {
    "A  Baselines": ["Carry-forward", "Mean-change", "Ridge"],
    "B  Individual ML models": ["RandomForest", "XGBoost", "MLP"],
    "C  Ensembles": ["XGB+RF", "XGB+MLP", "RF+MLP", "XGB+RF+MLP", "NNLS stack"],
}


def model_predictions(p, target):
    """{display name: predicted 30-day value} for one target ('BMI' or 'WEIGHT')."""
    t = mu.TARGETS[target]
    col = "BMI_30D" if target == "BMI" else "WEIGHT_30D"
    g = lambda m: p[f"PRED_{col}__{m}"].values
    # mean-change baseline: pre-op + mean 30-day change over the TRAINING years (< hold-out year), valid outcomes only
    scored = pd.read_parquet(config.SCORED_PATH if os.path.exists(config.SCORED_PATH) else os.path.join(config.OUTPUT_DIR, "03_scored.parquet"),
                             columns=["OPYEAR", "HAS_VALID_OUTCOME", t["change"]])
    tr = scored[(scored["OPYEAR"].astype(str) < HOLDOUT) & (scored["HAS_VALID_OUTCOME"] == True)]
    mean_change = float(tr[t["change"]].mean())
    out = {"Carry-forward": p[t["baseline"]].values, "Mean-change": p[t["baseline"]].values + mean_change,
           "Ridge": g("Ridge"), "RandomForest": g("RandomForest"), "XGBoost": g("XGBoost"), "MLP": g("MLP"),
           "XGB+RF": (g("XGBoost") + g("RandomForest")) / 2, "XGB+MLP": (g("XGBoost") + g("MLP")) / 2,
           "RF+MLP": (g("RandomForest") + g("MLP")) / 2, "XGB+RF+MLP": (g("XGBoost") + g("RandomForest") + g("MLP")) / 3,
           "NNLS stack": g("E3_NNLS_stack_RF_XGB_MLP")}
    return out, mean_change


def figure5(n_boot=200, seed=config.RANDOM_SEED):
    p = predictions(); rng = np.random.RandomState(seed)
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey="row")
    for r, target in enumerate(mu.TARGET_NAMES):
        t = mu.TARGETS[target]; y = p[t["outcome"]].values; base = p[t["baseline"]].values
        preds, mean_change = model_predictions(p, target)
        unit = "kg/m$^2$" if target == "BMI" else "kg"
        idx = [rng.randint(0, len(y), len(y)) for _ in range(n_boot)]
        for c, (title, names) in enumerate(PANELS.items()):
            ax = axes[r, c]; vals, los, his = [], [], []
            for m in names:
                e = np.abs(y - preds[m])
                boots = np.array([e[i].mean() for i in idx])
                lo, hi = np.percentile(boots, [2.5, 97.5])
                bias = float((preds[m] - y).mean()); rmse = float(np.sqrt(((y - preds[m]) ** 2).mean()))
                r2 = float(1 - ((y - preds[m]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
                ch = y - base; r2c = float(1 - ((ch - (preds[m] - base)) ** 2).sum() / ((ch - ch.mean()) ** 2).sum())
                rows.append({"target": target, "panel": title[0], "model": m, "n_test": len(y), "MAE": e.mean(), "MAE_CI_low": lo,
                             "MAE_CI_high": hi, "RMSE": rmse, "R2": r2, "R2_of_change": r2c, "bias_pred_minus_actual": bias})
                vals.append(e.mean()); los.append(lo); his.append(hi)
            vals, los, his = map(np.array, (vals, los, his))
            ax.bar(range(len(names)), vals, yerr=[vals - los, his - vals], capsize=4,
                   color=["#9e9e9e"] * len(names) if c == 0 else ["#3182bd"] * len(names) if c == 1 else ["#31a354"] * len(names))
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
            if r == 0: ax.set_title(title)
            if c == 0: ax.set_ylabel(f"{target} MAE ({unit})")
    fig.suptitle(f"Figure 5. Model performance on the {HOLDOUT} held-out test year (n = {len(p):,}); models trained on years < {HOLDOUT} only.\n"
                 "Bars = mean absolute error, whiskers = 95% patient-bootstrap CI. Ensembles E = equal-weight averages; NNLS stack weights fit on validation only.\n"
                 "Panel D (literature comparison) not drawn: cited papers not yet verified against full text.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .9))
    utils.save_fig(fig, "fig5_model_performance_2024")
    save_table(pd.DataFrame(rows), "fig5_model_metrics_2024.csv")


# ---------------------------------------------------------------------------------------------------------
# Figure 6 -- trend + actual vs predicted (2024 test)
# ---------------------------------------------------------------------------------------------------------
def figure6(best="E3_NNLS_stack_RF_XGB_MLP", min_n=30):
    p = predictions()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    rows = []
    for k, target in enumerate(mu.TARGET_NAMES):
        t = mu.TARGETS[target]; col = "BMI_30D" if target == "BMI" else "WEIGHT_30D"
        y = p[t["outcome"]].values; pr = p[f"PRED_{col}__{best}"].values
        d = pd.DataFrame({"day": p["FOLLOWUP_DAY"].values, "obs": y, "pred": pr}).dropna()
        g = d.groupby("day")
        s = g.agg(n=("obs", "size"), obs_mean=("obs", "mean"), pred_mean=("pred", "mean"), obs_sd=("obs", "std"), pred_sd=("pred", "std"))
        s["obs_ci"] = 1.96 * s["obs_sd"] / np.sqrt(s["n"]); s["pred_ci"] = 1.96 * s["pred_sd"] / np.sqrt(s["n"])
        s["supported"] = s["n"] >= min_n
        rows.append(s.reset_index().assign(target=target))
        unit = "kg/m$^2$" if target == "BMI" else "kg"
        ax = axes[0, k]; ok = s[s["supported"]]; lo = s[~s["supported"]]
        ax.errorbar(ok.index, ok["obs_mean"], yerr=ok["obs_ci"], fmt="o", color="black", capsize=2, label="observed mean (95% CI)")
        ax.errorbar(ok.index, ok["pred_mean"], yerr=ok["pred_ci"], fmt="s-", color="#d95f02", capsize=2, label=f"predicted mean (95% CI), {best}")
        if len(lo):
            ax.scatter(lo.index, lo["obs_mean"], facecolors="none", edgecolors="grey", label=f"n < {min_n} (not interpreted)")
        ax.set_xlabel("follow-up day after surgery"); ax.set_ylabel(f"mean {target} ({unit})")
        ax.set_title(f"{'AB'[k]}  Population-level {target} by follow-up day, {HOLDOUT} test patients"); ax.legend(fontsize=8, loc="best")
        ax2 = ax.twinx(); ax2.bar(s.index, s["n"], color="lightgrey", alpha=.5, zorder=0); ax2.set_ylabel("patients per day (bars)")
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax = axes[1, k]
        hb = ax.hexbin(y, pr, gridsize=70, bins="log", cmap="viridis", mincnt=1)
        lim = [min(y.min(), pr.min()), max(y.max(), pr.max())]
        ax.plot(lim, lim, "r--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
        r2 = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum(); mae = np.abs(y - pr).mean()
        ax.text(.03, .95, f"n={len(y):,}\nMAE={mae:.3f} {unit}\nR$^2$={r2:.3f}", transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(fc="white", alpha=.8))
        ax.set_xlabel(f"actual 30-day {target} ({unit})"); ax.set_ylabel(f"predicted ({unit})")
        ax.set_title(f"{'CD'[k]}  Actual vs predicted {target}"); fig.colorbar(hb, ax=ax, label="patients (log)")
    fig.suptitle(f"Figure 6. Post-operative BMI and weight, {HOLDOUT} held-out test year. Each patient has ONE follow-up measurement, so A-B are "
                 "population-level follow-up-day profiles,\nnot individual trajectories. Days with fewer than "
                 f"{min_n} patients are shown hollow and not interpreted.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .94))
    utils.save_fig(fig, "fig6_prediction_2024")
    save_table(pd.concat(rows), "fig6_followup_day_profile_2024.csv")


# ---------------------------------------------------------------------------------------------------------
# Figure 7 -- SHAP (2024 test)
# ---------------------------------------------------------------------------------------------------------
def figure7(n_explain=20000):
    import xgboost as xgb
    model = xgb.XGBRegressor(); model.load_model(os.path.join(config.MODEL_DIR, f"xgb_bmi_weight_30d{TAG}.json"))
    meta = utils.load_json(os.path.join(config.MODEL_DIR, f"tree_preprocessor{TAG}.json"))
    prep = mu.Preprocessor.from_dict(meta); f2v, f2d = meta["feature_to_variable"], meta["feature_to_domain"]
    p = predictions()
    keys = p["PATIENT_KEY"].sample(min(n_explain, len(p)), random_state=config.RANDOM_SEED)
    df, _ = mu.load_scored_with_fallback(); df["OPYEAR"] = df["OPYEAR"].astype(str)
    samp = df[df["PATIENT_KEY"].isin(set(keys))].reset_index(drop=True); del df
    Xraw, _, _ = mu.build_feature_matrix(samp); Xs = prep.transform_X(Xraw); cols = list(Xs.columns)
    import xgboost as xgb2
    contrib = model.get_booster().predict(xgb2.DMatrix(Xs.values), pred_contribs=True, strict_shape=True)
    fig, axes = plt.subplots(2, 2, figsize=(17, 13)); tabs = []; dom_rows = []
    dom_names = list(DOMAIN_COLOR)
    for j, target in enumerate(mu.TARGET_NAMES):
        sv = contrib[:, j, :-1] * prep.y_stds.values[j]       # back to kg/m^2 or kg of predicted 30-day CHANGE
        var_sv = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2v[c]).sum().T
        dom_of = {v: f2d[next(c for c in cols if f2v[c] == v)] for v in var_sv.columns}
        imp = var_sv.abs().mean().sort_values(ascending=False)
        tabs.append(pd.DataFrame({"target": target, "variable": imp.index, "domain": [dom_of[v] for v in imp.index], "mean_abs_shap": imp.values}))
        top = imp.head(15)[::-1]; ax = axes[0, j]
        ax.barh(top.index, top.values, color=[DOMAIN_COLOR.get(dom_of[v], "grey") for v in top.index])
        ax.set_xlabel(f"mean |SHAP| (change in predicted 30-day {target} change, {'kg/m$^2$' if target == 'BMI' else 'kg'})")
        ax.set_title(f"{'AB'[j]}  Global importance, {target} (top 15 of {len(imp)} variables)")
        if j == 0:
            ax.legend(handles=[Line2D([], [], marker="s", ls="", color=c, label=d) for d, c in DOMAIN_COLOR.items()], fontsize=8, loc="lower right")
        dsv = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2d[c]).sum().T
        for d in dsv.columns:
            dom_rows.append({"target": target, "domain": d, "mean_abs_shap_of_domain_total": float(dsv[d].abs().mean()),
                             "sum_of_variable_mean_abs_shap": float(sum(imp[v] for v in imp.index if dom_of[v] == d))})
        if j == 0:
            ax = axes[1, 0]; topv = list(imp.head(12).index[::-1]); rs = np.random.RandomState(0)
            for i, v in enumerate(topv):
                fcols = [c for c in cols if f2v[c] == v]
                val = pd.Series(Xs[fcols[0]].values).rank(pct=True) if len(fcols) == 1 else pd.Series(Xs[fcols].abs().sum(axis=1).values).rank(pct=True)
                ax.scatter(var_sv[v], i + rs.uniform(-.3, .3, len(var_sv)), c=val, cmap="coolwarm", s=2, alpha=.4, rasterized=True)
            ax.set_yticks(range(len(topv))); ax.set_yticklabels(topv); ax.axvline(0, color="k", lw=.6)
            ax.set_xlabel("SHAP value (kg/m$^2$ of predicted BMI change); colour = feature value rank (blue low, red high)")
            ax.set_title("C  Beeswarm, BMI change (top 12)")
    dt = pd.DataFrame(dom_rows); save_table(dt, "fig7_shap_domain_2024.csv")
    ax = axes[1, 1]; piv = dt.pivot(index="domain", columns="target", values="sum_of_variable_mean_abs_shap").reindex(dom_names).dropna(how="all")
    piv = piv.div(piv.sum(axis=0), axis=1) * 100
    piv.plot.barh(ax=ax, color=["#3182bd", "#31a354"]); ax.set_xlabel("share of summed variable importance (%)")
    ax.set_title("D  Domain-level attribution (share of total mean |SHAP|)")
    fig.suptitle(f"Figure 7. SHAP (exact TreeSHAP, XGBoost) on {len(samp):,} randomly drawn {HOLDOUT} test patients; model trained on years < {HOLDOUT}.\n"
                 "One-hot columns are summed to their variable. FOLLOWUP_DAY is the follow-up-timing term, not a patient characteristic.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .94))
    utils.save_fig(fig, "fig7_shap_2024")
    save_table(pd.concat(tabs), "fig7_shap_variable_importance_2024.csv")
    pd.DataFrame(contrib[:, 0, :-1] * prep.y_stds.values[0], columns=cols).assign(PATIENT_KEY=samp["PATIENT_KEY"].values).to_parquet(
        os.path.join(config.OUTPUT_DIR, "fig7_shap_values_bmi_2024_sample.parquet"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[3, 4, 5, 6, 7])
    ap.add_argument("--best-model", default="E3_NNLS_stack_RF_XGB_MLP")
    a = ap.parse_args()
    for n in a.only:
        utils.log(f"Figure {n} ...")
        {3: figure3, 4: figure4, 5: figure5, 6: lambda: figure6(a.best_model), 7: figure7}[n]()
    utils.log("Done. Figures in outputs/figures/, tables in outputs/tables/.")
