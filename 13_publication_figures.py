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

Run:  python 13_publication_figures.py [--only 3 4 5 6 7] [--best-model NAME] [--with-patients]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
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


PATIENT_SUBDIR = "main figures with the patient example"
PATIENT_COLOR = {"X": "#e41a1c", "Y": "#377eb8"}


def load_pair(path=None):
    """Patient pair written by 14_select_patient_pair.py: {'X': {'PATIENT_KEY': ...}, 'Y': {...}}."""
    path = path or os.path.join(config.OUTPUT_DIR, PATIENT_SUBDIR, "patient_pair.json")
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path} -- run 14_select_patient_pair.py first.")
    return utils.load_json(path)


def temporal_xgb():
    import xgboost as xgb
    model = xgb.XGBRegressor(); model.load_model(os.path.join(config.MODEL_DIR, f"xgb_bmi_weight_30d{TAG}.json"))
    meta = utils.load_json(os.path.join(config.MODEL_DIR, f"tree_preprocessor{TAG}.json"))
    return model, mu.Preprocessor.from_dict(meta), meta["feature_to_variable"], meta["feature_to_domain"]


def shap_for_keys(keys):
    """Exact TreeSHAP (XGBoost trained on years < hold-out) for the given PATIENT_KEYs.
    Returns (rows, X_standardised, columns, contrib[n, target, feature+bias], prep, feature->variable, feature->domain)."""
    import xgboost as xgb
    model, prep, f2v, f2d = temporal_xgb()
    df, _ = mu.load_scored_with_fallback(); df["OPYEAR"] = df["OPYEAR"].astype(str)
    keys = list(keys)
    rows = df[df["PATIENT_KEY"].isin(set(keys))].set_index("PATIENT_KEY").loc[keys].reset_index(); del df
    Xraw, _, _ = mu.build_feature_matrix(rows); Xs = prep.transform_X(Xraw)
    contrib = model.get_booster().predict(xgb.DMatrix(Xs.values), pred_contribs=True, strict_shape=True)
    return rows, Xs, list(Xs.columns), contrib, prep, f2v, f2d


def patient_curves(keys, days=np.arange(0, 31)):
    """Model-implied BMI / weight versus follow-up day for each patient: every patient feature is held fixed and only
    FOLLOWUP_DAY is swept over 0-30 (the range seen in the data)."""
    model, prep, _, _ = temporal_xgb()
    df, _ = mu.load_scored_with_fallback(); df["OPYEAR"] = df["OPYEAR"].astype(str)
    out = {}
    for lab, k in keys.items():
        row = df[df["PATIENT_KEY"] == k].reset_index(drop=True)
        sweep = pd.concat([row.assign(FOLLOWUP_DAY=float(d)) for d in days], ignore_index=True)
        ch = prep.inverse_Y(model.predict(prep.transform_X(mu.build_feature_matrix(sweep)[0]).values))
        out[lab] = pd.DataFrame({"day": days, "BMI_pred": float(row["BASELINE_BMI"].iloc[0]) + ch[:, 0],
                                 "WEIGHT_pred": float(row["BASELINE_WEIGHT_KG"].iloc[0]) + ch[:, 1]})
    del df
    return out


def mark_umap(ax, e, pair, prefix):
    for lab, rec in pair.items():
        r = e[e["PATIENT_KEY"] == rec["PATIENT_KEY"]]
        x, y = float(r[f"{prefix}_UMAP1"].iloc[0]), float(r[f"{prefix}_UMAP2"].iloc[0])
        ax.scatter([x], [y], marker="*", s=520, facecolors="white", edgecolors="black", linewidths=1.6, zorder=20)
        ax.annotate(f"Patient {lab}", (x, y), xytext=(26, -38) if lab == "X" else (-95, 26), textcoords="offset points", fontsize=12, fontweight="bold",
                    zorder=21, bbox=dict(boxstyle="round,pad=.2", fc="white", ec=PATIENT_COLOR[lab], lw=1.5),
                    arrowprops=dict(arrowstyle="-", color="black", lw=1))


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


def figure3(pair=None):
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
    if pair:
        mark_umap(axes[0, 0], e, pair, "TOTAL"); mark_umap(axes[0, 1], e, pair, "TOTAL")
        for ax, d in zip(axes[1], DOMAINS):
            mark_umap(ax, e, pair, d)
        tab = []
        for lab, rec in pair.items():
            r = e[e["PATIENT_KEY"] == rec["PATIENT_KEY"]].iloc[0]
            tab.append({"patient": lab, "total_cluster": int(r["TOTAL_CLUSTER"]), **{f"{d}_cluster": int(r[f"{d}_CLUSTER"]) for d in DOMAINS},
                        **{f"{d}_score": round(float(r[f"{d}_SCORE"]), 1) for d in DOMAINS}})
        save_table(pd.DataFrame(tab), "fig3_patient_pair_clusters.csv")
    fig.suptitle("Figure 3. MBSAQIP patient phenotyping, all years pooled\n"
                 "Row 1: total-score UMAP/PhenoGraph.  Row 2: domain-wise UMAP/PhenoGraph (each domain on its own variables). "
                 f"UMAP n_neighbors={config.UMAP_N_NEIGHBORS}, min_dist={config.UMAP_MIN_DIST}, PhenoGraph k={config.PHENOGRAPH_K}. "
                 "UMAP is for visualisation; clusters come from PhenoGraph.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93))
    if pair:
        utils.save_fig(fig, "fig3_phenotyping_with_patients", subdir=PATIENT_SUBDIR)
    else:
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
    """Spearman correlation of the 0-100 severity scores over all years / the whole population.
    A: every scoring variable, grouped and colour-coded by domain.  B: the four domain scores and the total score.
    A score's correlation with itself is not drawn; every other cell shows its value."""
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
    df = pd.read_parquet(path, columns=var_cols + score_cols).astype("float32")
    n = len(df)
    cv = spearman_matrix(df[var_cols]); cs = spearman_matrix(df[score_cols])
    lab_v = [c.replace("__SEVERITY", "") for c in var_cols]
    lab_s = [d for d in DOMAINS] + ["Total"]
    dom_s = list(DOMAINS) + ["Total"]
    COL = dict(DOMAIN_COLOR); COL["Total"] = "#333333"
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("white")

    def draw(ax, M, labels, doms, fs_num, fs_lab, rot):
        k = len(labels)
        im = ax.imshow(np.ma.masked_where(np.eye(k, dtype=bool), M), cmap=cmap, vmin=-1, vmax=1)
        for i in range(k):
            for j in range(k):
                if i != j:
                    r = M[i, j]
                    ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=fs_num, color="white" if abs(r) > .5 else "black")
        ax.set_xticks(range(k)); ax.set_xticklabels(labels, rotation=rot, ha="right" if rot < 90 else "center", fontsize=fs_lab)
        ax.set_yticks(range(k)); ax.set_yticklabels(labels, fontsize=fs_lab)
        ax.tick_params(length=0)
        ax.tick_params(axis="y", pad=16); ax.tick_params(axis="x", pad=3)
        cols = [COL[d] for d in doms]
        top = ax.inset_axes([0, 1.004, 1, 0.022]); top.imshow([[matplotlib.colors.to_rgb(c) for c in cols]], aspect="auto"); top.axis("off")
        left = ax.inset_axes([-0.026, 0, 0.022, 1]); left.imshow([[matplotlib.colors.to_rgb(c)] for c in cols], aspect="auto"); left.axis("off")
        for b in [i for i in range(1, k) if doms[i] != doms[i - 1]]:
            ax.axhline(b - .5, color="k", lw=1.3); ax.axvline(b - .5, color="k", lw=1.3)
        for sp in ax.spines.values(): sp.set_visible(False)
        return im

    fig = plt.figure(figsize=(22, 11.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.0, .05], wspace=.18, left=.07, right=.94, top=.86, bottom=.22)
    a1 = fig.add_subplot(gs[0]); a2 = fig.add_subplot(gs[1]); cax = fig.add_subplot(gs[2])
    im = draw(a1, cv.values, lab_v, var_dom, 6.5, 9, 90)
    draw(a2, cs.values, lab_s, dom_s, 12, 11, 45)
    # domain names above panel A's colour strip, centred over each domain's block
    start = 0
    for d in DOMAINS:
        k = var_dom.count(d)
        if k:
            a1.text(start + k / 2 - .5, -1.6, d, ha="center", va="bottom", color=COL[d], fontsize=11, fontweight="bold")
        start += k
    fig.colorbar(im, cax=cax); cax.set_ylabel("Spearman rho", fontsize=11)
    a1.set_title("A", loc="left", fontsize=16, fontweight="bold", x=-.17, y=1.08)
    a2.set_title("B", loc="left", fontsize=16, fontweight="bold", x=-.22, y=1.08)
    a1.text(.5, 1.12, "Variable severity scores, by domain", transform=a1.transAxes, ha="center", fontsize=13, fontweight="bold")
    a2.text(.5, 1.12, "Domain and total scores", transform=a2.transAxes, ha="center", fontsize=13, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=11, color=COL[d], label=d) for d in DOMAINS], loc="lower center", ncol=4,
               frameon=False, fontsize=11, title="Domain colour", bbox_to_anchor=(.5, .035))
    fig.text(.5, .008, f"Spearman rho of 0-100 severity scores, all years, n = {n:,} patients (pairwise-complete). A score's correlation with itself is not shown. "
             "MOBILITY_DEVICE and PRIORITY exist only for 2017-2019 (their correlations use those years).", ha="center", fontsize=8, color="#444")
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
def figure6(best="E3_NNLS_stack_RF_XGB_MLP", min_n=30, pair=None):
    p = predictions()
    curves = patient_curves({l: r["PATIENT_KEY"] for l, r in pair.items()}) if pair else {}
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
        for lab, rec in (pair or {}).items():
            col_p = PATIENT_COLOR[lab]; c = curves[lab]; day = rec["FOLLOWUP_DAY"]
            ax.plot(c["day"], c[f"{target}_pred"], "-", color=col_p, lw=2, zorder=5, label=f"Patient {lab}: model-implied curve (XGBoost)")
            pr_p = float(c.loc[c["day"] == day, f"{target}_pred"].iloc[0]); ob_p = rec[f"OUTCOME_{target}"]
            ax.scatter([day], [pr_p], s=130, color=col_p, edgecolors="black", zorder=6, label=f"Patient {lab}: predicted at day {int(day)}")
            ax.scatter([day], [ob_p], s=150, marker="D", facecolors="none", edgecolors=col_p, linewidths=2, zorder=6, label=f"Patient {lab}: observed")
            ax.annotate(f"Patient {lab}\nbaseline {rec[f'BASELINE_{target}']:.1f} -> predicted {pr_p:.1f}\n(change {pr_p - rec[f'BASELINE_{target}']:+.1f})",
                        (day, pr_p), xytext=(0.02, 0.24 if lab == "X" else 0.07), textcoords="axes fraction", fontsize=8, color=col_p, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=col_p))
        ax.set_title(f"{'AB'[k]}  Population-level {target} by follow-up day, {HOLDOUT} test patients"); ax.legend(fontsize=7, loc="best")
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
        for lab, rec in (pair or {}).items():
            ax.scatter([rec[f"OUTCOME_{target}"]], [rec[f"PRED_{target}"]], marker="*", s=480, facecolors=PATIENT_COLOR[lab], edgecolors="black", linewidths=1.4, zorder=10)
            ax.annotate(f"Patient {lab}", (rec[f"OUTCOME_{target}"], rec[f"PRED_{target}"]), xytext=(10, 14 if lab == "X" else -22), textcoords="offset points",
                        fontsize=11, fontweight="bold", color=PATIENT_COLOR[lab], bbox=dict(fc="white", alpha=.8, ec="none"))
        ax.set_title(f"{'CD'[k]}  Actual vs predicted {target}"); fig.colorbar(hb, ax=ax, label="patients (log)")
    fig.suptitle(f"Figure 6. Post-operative BMI and weight, {HOLDOUT} held-out test year. Each patient has ONE follow-up measurement, so A-B are "
                 "population-level follow-up-day profiles,\nnot individual trajectories. Days with fewer than "
                 f"{min_n} patients are shown hollow and not interpreted.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .94))
    if pair:
        utils.save_fig(fig, "fig6_prediction_2024_with_patients", subdir=PATIENT_SUBDIR)
        pd.concat([c.assign(patient=l) for l, c in curves.items()]).to_csv(os.path.join(config.OUTPUT_DIR, PATIENT_SUBDIR, "fig6_patient_curves.csv"), index=False)
    else:
        utils.save_fig(fig, "fig6_prediction_2024")
    save_table(pd.concat(rows), "fig6_followup_day_profile_2024.csv")


# ---------------------------------------------------------------------------------------------------------
# Figure 7 -- SHAP (2024 test)
# ---------------------------------------------------------------------------------------------------------
def _display_value(rows, i, var):
    """Feature value for the patient-level SHAP labels, coarsened (age to a 5-year band, numbers to integers)."""
    col = var if var in rows.columns else f"{var}__STD"      # unit-standardised raw value lives in <VAR>__STD
    if col not in rows.columns:
        return ""
    v = rows[col].iloc[i]
    if pd.isna(v):
        return "missing"
    if var == "AGE":
        return f"~{int(round(float(v) / 5) * 5)} y"
    try:
        return f"{float(v):.0f}"
    except (TypeError, ValueError):
        return str(v)


def figure7(n_explain=20000, pair=None):
    pair_keys = [r["PATIENT_KEY"] for r in pair.values()] if pair else []
    p = predictions()
    keys = p["PATIENT_KEY"].sample(min(n_explain, len(p)), random_state=config.RANDOM_SEED)
    keys = list(dict.fromkeys(list(keys) + pair_keys))            # the pair is always inside the explained sample
    samp, Xs, cols, contrib, prep, f2v, f2d = shap_for_keys(keys)
    rows_out = 3 if pair else 2
    fig, axes = plt.subplots(rows_out, 2, figsize=(17, 13 if not pair else 19)); tabs = []; dom_rows = []
    dom_names = list(DOMAIN_COLOR); idx = {k: i for i, k in enumerate(keys)}; var_sv_all = {}
    for j, target in enumerate(mu.TARGET_NAMES):
        sv = contrib[:, j, :-1] * prep.y_stds.values[j]       # back to kg/m^2 or kg of predicted 30-day CHANGE
        var_sv = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2v[c]).sum().T
        var_sv_all[target] = var_sv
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
                for lab, k in zip((pair or {}).keys(), pair_keys):
                    ax.scatter([var_sv[v].iloc[idx[k]]], [i], marker="*", s=300, facecolors=PATIENT_COLOR[lab], edgecolors="black", linewidths=1.2, zorder=10)
            if pair:
                ax.legend(handles=[Line2D([], [], marker="*", ls="", ms=15, mfc=PATIENT_COLOR[l], mec="black", label=f"Patient {l}") for l in pair], loc="lower right", fontsize=9)
            ax.set_yticks(range(len(topv))); ax.set_yticklabels(topv); ax.axvline(0, color="k", lw=.6)
            ax.set_xlabel("SHAP value (kg/m$^2$ of predicted BMI change); colour = feature value rank (blue low, red high)")
            ax.set_title("C  Beeswarm, BMI change (top 12)")
    dt = pd.DataFrame(dom_rows); save_table(dt, "fig7_shap_domain_2024.csv")
    ax = axes[1, 1]; piv = dt.pivot(index="domain", columns="target", values="sum_of_variable_mean_abs_shap").reindex(dom_names).dropna(how="all")
    piv = piv.div(piv.sum(axis=0), axis=1) * 100
    piv.plot.barh(ax=ax, color=["#3182bd", "#31a354"]); ax.set_xlabel("share of summed variable importance (%)")
    ax.set_title("D  Domain-level attribution (share of total mean |SHAP|)")
    if pair:   # ---- patient X vs patient Y, same variables side by side ----
        pat_rows = []
        for j, target in enumerate(mu.TARGET_NAMES):
            vs = var_sv_all[target]; ax = axes[2, j]; unit = "kg/m$^2$" if target == "BMI" else "kg"
            ia = {l: idx[r["PATIENT_KEY"]] for l, r in pair.items()}
            sel = sorted(set(sum([list(vs.iloc[i].abs().sort_values(ascending=False).index[:7]) for i in ia.values()], [])),
                         key=lambda v: -max(abs(vs[v].iloc[i]) for i in ia.values()))[::-1]
            y = np.arange(len(sel)); h = .38
            for o, (lab, i) in enumerate(ia.items()):
                vals = [vs[v].iloc[i] for v in sel]
                ax.barh(y + (o - .5) * h, vals, height=h, color=PATIENT_COLOR[lab], label=f"Patient {lab}")
                for v in sel:
                    pat_rows.append({"patient": lab, "target": target, "variable": v, "feature_value_coarsened": _display_value(samp, i, v),
                                     "shap": float(vs[v].iloc[i])})
            ax.set_yticks(y); ax.set_yticklabels([f"{v} = {_display_value(samp, ia['X'], v)} (X) / {_display_value(samp, ia['Y'], v)} (Y)" for v in sel], fontsize=8)
            ax.axvline(0, color="k", lw=.6); ax.legend(fontsize=9, loc="lower right")
            tot = {l: float(vs.iloc[i].sum()) for l, i in ia.items()}
            ax.set_xlabel(f"SHAP value ({unit} of predicted 30-day {target} change); negative = below cohort average", fontsize=9)
            ax.set_title(f"{'EF'[j]}  Patient X vs Patient Y, {target}: predicted change X {pair['X'][f'PRED_{target}'] - pair['X'][f'BASELINE_{target}']:+.2f}, "
                         f"Y {pair['Y'][f'PRED_{target}'] - pair['Y'][f'BASELINE_{target}']:+.2f} {unit}", fontsize=10)
        save_table(pd.DataFrame(pat_rows), "fig7_patient_pair_shap_2024.csv")
    fig.suptitle(f"Figure 7. SHAP (exact TreeSHAP, XGBoost) on {len(samp):,} randomly drawn {HOLDOUT} test patients; model trained on years < {HOLDOUT}.\n"
                 "One-hot columns are summed to their variable. FOLLOWUP_DAY is the follow-up-timing term, not a patient characteristic."
                 + ("\nStars / panels E-F: the two example patients (X, Y), shown with coarsened values." if pair else ""), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95 if pair else .94))
    if pair:
        utils.save_fig(fig, "fig7_shap_2024_with_patients", subdir=PATIENT_SUBDIR)
        return
    utils.save_fig(fig, "fig7_shap_2024")
    save_table(pd.concat(tabs), "fig7_shap_variable_importance_2024.csv")
    pd.DataFrame(contrib[:, 0, :-1] * prep.y_stds.values[0], columns=cols).assign(PATIENT_KEY=samp["PATIENT_KEY"].values).to_parquet(
        os.path.join(config.OUTPUT_DIR, "fig7_shap_values_bmi_2024_sample.parquet"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[3, 4, 5, 6, 7])
    ap.add_argument("--best-model", default="E3_NNLS_stack_RF_XGB_MLP")
    ap.add_argument("--with-patients", action="store_true",
                    help="redraw Figures 3, 6, 7 with the example pair X/Y (needs 14_select_patient_pair.py); writes to the 'main figures with the patient example' folder")
    a = ap.parse_args()
    pair = load_pair() if a.with_patients else None
    if pair:
        a.only = [n for n in a.only if n in (3, 6, 7)]
    for n in a.only:
        utils.log(f"Figure {n} ...")
        {3: lambda: figure3(pair), 4: figure4, 5: figure5, 6: lambda: figure6(a.best_model, pair=pair), 7: lambda: figure7(pair=pair)}[n]()
    utils.log("Done. Figures in outputs/figures/, tables in outputs/tables/.")
