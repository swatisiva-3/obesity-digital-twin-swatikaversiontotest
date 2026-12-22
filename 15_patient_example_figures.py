"""
15_patient_example_figures.py
===============================
Figures 3, 6 and 7 in the layout of the project-documentation figures, with the example patients X and Y marked.
Panel layout, panel letters, colour scheme and footnotes follow the documented figures; the only additions are the
patient markers and, in Figure 7, a bottom row (E, F) with the per-patient SHAP bars.

  Fig 3  A  total-score UMAP, PhenoGraph clusters numbered at their centres, patients X / Y marked
         B  mean 0-100 severity score of each cluster (Adiposity, Metabolic, Behavioral, Socio-Env., Total), cluster colour strip
  Fig 6  A,B  population-level predicted CHANGE profile by follow-up day (days with n >= 100) + the model-implied curves of X and Y
         C,D  observed vs predicted 30-day value, 2024 test set, X and Y marked
  Fig 7  A,C  global importance (mean |SHAP|) BMI / weight       B,D  effect direction (beeswarm)
         E,F  Patient X vs Patient Y SHAP bars (BMI, weight)
         The pre-operative value of the outcome itself (pre-op BMI for BMI, pre-op weight for weight) is left out of A-D because
         it dominates, as in the documented figure; it is kept in E-F's total.

Needs  14_select_patient_pair.py  (patient_pair.json)  and the outputs of steps 7 and 10.
Writes into  outputs/main figures with the patient example/
Run:   python 15_patient_example_figures.py [--best-model E3_NNLS_stack_RF_XGB_MLP]
"""
import argparse
import importlib
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import matplotlib.cm as cm

import config
import model_utils as mu
import utils

F = importlib.import_module("13_publication_figures")
OUT = F.PATIENT_SUBDIR
PC = F.PATIENT_COLOR
LABEL = {"BMI": "Pre-op BMI", "BMI_HIGH_BAR": "Highest BMI", "WGT_HIGH_BAR": "Highest weight", "WGT_CLOSEST": "Pre-op weight",
         "HGT": "Height", "FOLLOWUP_DAY": "Follow-up day", "PREVIOUS_SURGERY": "Previous surgery", "AGE": "Age", "SEX": "Sex",
         "ALBUMIN": "Albumin", "SLEEP_APNEA": "Sleep apnea", "RACE": "Race", "HISPANIC": "Hispanic ethnicity", "CREATININE": "Creatinine",
         "OPYEAR": "Operation year", "ASACLASS": "ASA class", "DIABETES": "Diabetes", "SMOKER": "Smoking", "FUNSTATPRESURG": "Functional status",
         "CHRONIC_STEROIDS": "Chronic steroids", "HTN_MEDS": "Hypertension meds", "HYPERLIPIDEMIA": "Hyperlipidemia", "GERD": "GERD",
         "RENAL_INSUFFICIENCY": "Renal insufficiency", "DIALYSIS": "Dialysis", "VENOUS_STASIS": "Venous stasis", "SURGSPECIALTY": "Surgical specialty"}
lab = lambda v: LABEL.get(v, v.replace("_", " ").title())
PRE_OP_OF = {"BMI": "BMI", "WEIGHT": "WGT_CLOSEST"}          # the outcome's own pre-operative value
UNIT = {"BMI": "kg/m$^2$", "WEIGHT": "kg"}
CLUSTER_CMAP = plt.get_cmap("tab20")


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 9})


def panel_letter(ax, letter, x=-0.02):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right")


def tag(ax, x, y, name, dx, dy, extra=""):
    ax.scatter([x], [y], marker="*", s=330, facecolors=PC[name], edgecolors="black", linewidths=1.0, zorder=20)
    ax.annotate(f"Patient {name}{extra}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, fontweight="bold", color=PC[name], zorder=21,
                bbox=dict(boxstyle="round,pad=.15", fc="white", ec=PC[name], lw=1), arrowprops=dict(arrowstyle="-", color="black", lw=.7))


# ------------------------------------------------------------------------------------------------------------- Figure 3
def figure3(pair):
    e = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "07_embeddings_fit_sample.parquet"))
    sc = config.SCORED_PATH if os.path.exists(config.SCORED_PATH) else os.path.join(config.OUTPUT_DIR, "03_scored.parquet")
    e = e.merge(pd.read_parquet(sc, columns=["PATIENT_KEY", "TOTAL_PHENOTYPE_SCORE"]), on="PATIENT_KEY", how="left").rename(columns={"TOTAL_PHENOTYPE_SCORE": "TOTAL_SCORE"})
    ids = sorted(set(e["TOTAL_CLUSTER"]) - {-1})
    col = {c: CLUSTER_CMAP(i % 20) for i, c in enumerate(ids)}
    fig = plt.figure(figsize=(13, 10.5)); gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=.08)
    ax = fig.add_subplot(gs[0]); x, y, c = e["TOTAL_UMAP1"].values, e["TOTAL_UMAP2"].values, e["TOTAL_CLUSTER"].values
    ax.scatter(x[c == -1], y[c == -1], s=1, color="lightgrey", alpha=.5, rasterized=True)
    for k in ids:
        m = c == k; ax.scatter(x[m], y[m], s=2, color=col[k], alpha=.65, rasterized=True)
    for k in ids:
        m = c == k; ax.text(np.median(x[m]), np.median(y[m]), str(k), fontsize=6.5, fontweight="bold", ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=.1", fc="white", ec="none", alpha=.7), zorder=5)
    offs = {"X": (45, -45), "Y": (-90, 40)}
    for n, rec in pair.items():
        r = e[e["PATIENT_KEY"] == rec["PATIENT_KEY"]].iloc[0]
        tag(ax, r["TOTAL_UMAP1"], r["TOTAL_UMAP2"], n, *offs[n], extra=f" (cluster {int(r['TOTAL_CLUSTER'])})")
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"All {len(ids)} clusters (n = {len(e):,})", loc="left"); panel_letter(ax, "A")
    # B: severity score by cluster (rows = clusters, columns = domains + total)
    cols = [f"{d}_SCORE" for d in F.DOMAINS] + ["TOTAL_SCORE"]
    names = ["Adiposity", "Metabolic", "Behavioral", "Socio-Env.", "Total"]
    prof = e[e["TOTAL_CLUSTER"] >= 0].groupby("TOTAL_CLUSTER")[cols].mean().loc[ids]
    sub = gs[1].subgridspec(1, 3, width_ratios=[.06, 1, .05], wspace=.03)
    strip = fig.add_subplot(sub[0]); hm = fig.add_subplot(sub[1]); cb = fig.add_subplot(sub[2])
    strip.imshow(np.array([[col[k][:3]] for k in ids]), aspect="auto"); strip.set_xticks([]); strip.set_yticks(range(len(ids)))
    strip.set_yticklabels(ids, fontsize=6); strip.set_ylabel("Cluster")
    for s in strip.spines.values(): s.set_visible(False)
    im = hm.imshow(prof.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            v = prof.values[i, j]; hm.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if v > 65 else "black")
    hm.set_xticks(range(5)); hm.set_xticklabels(names, rotation=45, ha="right", fontsize=7); hm.set_yticks([])
    for n, rec in pair.items():                      # highlight the patients' clusters
        i = ids.index(int(e.loc[e["PATIENT_KEY"] == rec["PATIENT_KEY"], "TOTAL_CLUSTER"].iloc[0]))
        hm.add_patch(plt.Rectangle((-.5, i - .5), 5, 1, fill=False, ec=PC[n], lw=2)); hm.text(5.0, i, f" {n}", color=PC[n], fontweight="bold", fontsize=9, va="center", clip_on=False)
    fig.colorbar(im, cax=cb, label="Mean score (0 = least, 100 = most severe)")
    hm.set_title("Severity score by cluster", loc="left"); panel_letter(hm, "B", x=0.0)
    utils.save_fig(fig, "fig3_phenotyping_patients_X_Y", subdir=OUT)
    rows = []
    for n, rec in pair.items():
        r = e[e["PATIENT_KEY"] == rec["PATIENT_KEY"]].iloc[0]
        rows.append({"patient": n, "total_cluster": int(r["TOTAL_CLUSTER"]), **{k: round(float(r[k]), 1) for k in cols}})
    F.save_table(pd.DataFrame(rows), "fig3_patient_pair_clusters.csv")
    prof.round(1).to_csv(os.path.join(config.OUTPUT_DIR, OUT, "fig3_cluster_mean_scores.csv"))


# ------------------------------------------------------------------------------------------------------------- Figure 6
def figure6(pair, best, min_n=100):
    p = F.predictions()
    curves = F.patient_curves({n: r["PATIENT_KEY"] for n, r in pair.items()})
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5)); stats = []
    for k, target in enumerate(mu.TARGET_NAMES):
        t = mu.TARGETS[target]; colname = "BMI_30D" if target == "BMI" else "WEIGHT_30D"
        base = p[t["baseline"]].values; obs = p[t["outcome"]].values; pred = p[f"PRED_{colname}__{best}"].values
        d = pd.DataFrame({"day": p["FOLLOWUP_DAY"].values, "chg": pred - base, "obs": obs, "pred": pred}).dropna()
        prof = d.groupby("day").agg(n=("chg", "size"), chg=("chg", "mean")); prof = prof[prof["n"] >= min_n]
        ax = axes[0, k]; ax.plot(prof.index, prof["chg"], "-", color="black", lw=1.6, label=f"Population mean ({best.split('_')[0]})")
        for n, rec in pair.items():
            c = curves[n]; ch = c[f"{target}_pred"] - rec[f"BASELINE_{target}"]; day = rec["FOLLOWUP_DAY"]
            ax.plot(c["day"], ch, "-", color=PC[n], lw=1.3, alpha=.9, label=f"Patient {n}: model-implied (XGBoost)")
            y0 = float(ch[c["day"] == day].iloc[0]); ob = rec[f"OUTCOME_{target}"] - rec[f"BASELINE_{target}"]
            ax.scatter([day], [y0], s=55, color=PC[n], edgecolors="black", zorder=6)
            ax.scatter([day], [ob], s=65, marker="D", facecolors="none", edgecolors=PC[n], linewidths=1.5, zorder=6)
            stats.append({"patient": n, "target": target, "follow_up_day": day, "baseline": rec[f"BASELINE_{target}"],
                          "predicted_change_xgb": y0, "observed_change": ob})
        ax.scatter([], [], s=55, color="grey", edgecolors="black", label="predicted at own follow-up day")
        ax.scatter([], [], s=65, marker="D", facecolors="none", edgecolors="grey", linewidths=1.5, label="observed (single follow-up)")
        ax.axhline(0, color="grey", lw=.5, ls=":"); ax.grid(alpha=.2)
        ax.set_xlabel("Follow-up day after surgery"); ax.set_ylabel(f"Predicted change in {'BMI (kg/m$^2$)' if target == 'BMI' else 'weight (kg)'}")
        ax.set_title(f"{target.title() if target == 'WEIGHT' else 'BMI'}: predicted profile, {F.HOLDOUT} test year", loc="left"); panel_letter(ax, "AB"[k])
        ax.legend(fontsize=6, loc="lower left", frameon=False)
        ax = axes[1, k]; ok = ~(np.isnan(obs) | np.isnan(pred)); o, q = obs[ok], pred[ok]
        hb = ax.hexbin(o, q, gridsize=70, bins="log", cmap="Blues", mincnt=1)
        lo, hi = np.nanpercentile(np.r_[o, q], [.05, 99.95]); ax.plot([lo, hi], [lo, hi], color="grey", lw=.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        err = q - o; r2 = 1 - np.sum(err ** 2) / np.sum((o - o.mean()) ** 2)
        ax.text(.04, .96, f"{F.HOLDOUT} test (n = {ok.sum():,})\nR$^2$ = {r2:.3f}  RMSE = {np.sqrt(np.mean(err ** 2)):.2f}  MAE = {np.mean(np.abs(err)):.2f}\n"
                f"Mean error = {np.mean(err):+.2f} {UNIT[target]}", transform=ax.transAxes, va="top", fontsize=6.5, bbox=dict(fc="white", ec="lightgrey", alpha=.9))
        pk = p.set_index("PATIENT_KEY")
        for n, rec in pair.items():
            xo, yp = float(pk.loc[rec["PATIENT_KEY"], t["outcome"]]), float(pk.loc[rec["PATIENT_KEY"], f"PRED_{colname}__{best}"])
            tag(ax, xo, yp, n, 28 if n == "X" else -22, -48 if n == "X" else 38)
        ax.set_xlabel(f"Observed 30-day {'BMI (kg/m$^2$)' if target == 'BMI' else 'weight (kg)'}"); ax.set_ylabel(f"Predicted ({UNIT[target]})")
        ax.set_title(f"{'BMI' if target == 'BMI' else 'Weight'}: observed vs predicted", loc="left"); panel_letter(ax, "CD"[k])
        fig.colorbar(hb, ax=ax, fraction=.046, pad=.02, label="Patients (log scale)")
    fig.text(.5, .005, f"Model: {best} (selected on validation only; {F.HOLDOUT} is the test year and was never used for fitting, tuning or selection). "
             f"A-B are population profiles by recorded follow-up day (days with n >= {min_n}), not individual trajectories: each patient has ONE follow-up measurement,\n"
             "so the X / Y curves are model-implied (their own features held fixed, only follow-up day varied; XGBoost) and the diamond is the single observed value. "
             "Mean error = mean(predicted - observed).", ha="center", fontsize=5.8, color="#444")
    fig.tight_layout(rect=(0, .03, 1, 1)); utils.save_fig(fig, "fig6_prediction_patients_X_Y", subdir=OUT)
    F.save_table(pd.DataFrame(stats), "fig6_patient_pair_predictions.csv")


# ------------------------------------------------------------------------------------------------------------- Figure 7
def figure7(pair, n_explain=12000):
    p = F.predictions(); keys_pair = [r["PATIENT_KEY"] for r in pair.values()]
    keys = list(dict.fromkeys(list(p["PATIENT_KEY"].sample(min(n_explain, len(p)), random_state=config.RANDOM_SEED)) + keys_pair))
    samp, Xs, cols, contrib, prep, f2v, f2d = F.shap_for_keys(keys)
    idx = {k: i for i, k in enumerate(keys)}
    fig = plt.figure(figsize=(12, 13.5)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15], hspace=.45, wspace=.55); tabs = []
    svs = {}
    for j, target in enumerate(mu.TARGET_NAMES):
        sv = contrib[:, j, :-1] * prep.y_stds.values[j]
        vs = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2v[c]).sum().T; svs[target] = vs
        shown = vs.drop(columns=[PRE_OP_OF[target]]); imp = shown.abs().mean().sort_values(ascending=False).head(10)
        tabs.append(pd.DataFrame({"target": target, "variable": imp.index, "mean_abs_shap": imp.values}))
        ax = fig.add_subplot(gs[j, 0]); r = imp[::-1]
        ax.barh([lab(v) for v in r.index], r.values, color="#0072b2")
        for yy, v in enumerate(r.values): ax.text(v, yy, f" {v:.2f}", va="center", fontsize=6)
        ax.set_xlabel(f"Mean |SHAP| ({UNIT[target]})"); ax.set_title(f"{'BMI' if target == 'BMI' else 'Weight'}: global importance", loc="left"); panel_letter(ax, "AC"[j], x=-0.55)
        ax = fig.add_subplot(gs[j, 1]); order = list(imp.index); rs = np.random.RandomState(0)
        for i, v in enumerate(order[::-1]):
            fc = [c for c in cols if f2v[c] == v]
            val = pd.Series(Xs[fc[0]].values if len(fc) == 1 else Xs[fc].abs().sum(axis=1).values).rank(pct=True).values
            ax.scatter(shown[v].values, i + rs.uniform(-.28, .28, len(shown)), c=val, cmap="cividis", s=1.5, alpha=.5, rasterized=True)
            for n, k in zip(pair, keys_pair):
                ax.scatter([shown[v].iloc[idx[k]]], [i], marker="*", s=150, facecolors=PC[n], edgecolors="black", linewidths=.8, zorder=10)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([lab(v) for v in order[::-1]]); ax.axvline(0, color="k", lw=.5)
        ax.set_xlabel(f"SHAP value ({UNIT[target]}; effect on prediction)"); ax.set_title(f"{'BMI' if target == 'BMI' else 'Weight'}: effect direction", loc="left"); panel_letter(ax, "BD"[j], x=-0.3)
        sm = cm.ScalarMappable(norm=Normalize(0, 1), cmap="cividis"); cbar = fig.colorbar(sm, ax=ax, fraction=.03, pad=.01, ticks=[0, 1]); cbar.ax.set_yticklabels(["Low", "High"]); cbar.set_label("Feature value", fontsize=6)
        if j == 0:
            ax.legend(handles=[Line2D([], [], marker="*", ls="", ms=9, mfc=PC[n], mec="black", label=f"Patient {n}") for n in pair], fontsize=6.5, loc="lower right", frameon=True)
    rows = []
    for j, target in enumerate(mu.TARGET_NAMES):      # E,F per-patient bars (all variables incl. pre-op value)
        vs = svs[target]; ia = {n: idx[r["PATIENT_KEY"]] for n, r in pair.items()}
        sel = sorted(set(sum([list(vs.iloc[i].abs().sort_values(ascending=False).index[:7]) for i in ia.values()], [])),
                     key=lambda v: -max(abs(vs[v].iloc[i]) for i in ia.values()))[::-1]
        ax = fig.add_subplot(gs[2, j]); y = np.arange(len(sel)); h = .38
        for o, (n, i) in enumerate(ia.items()):
            ax.barh(y + (o - .5) * h, [vs[v].iloc[i] for v in sel], height=h, color=PC[n], label=f"Patient {n}")
            rows += [{"patient": n, "target": target, "variable": v, "feature_value_coarsened": F._display_value(samp, i, v), "shap": float(vs[v].iloc[i])} for v in sel]
        ax.set_yticks(y); ax.set_yticklabels([f"{lab(v)} = {F._display_value(samp, ia['X'], v)} (X) / {F._display_value(samp, ia['Y'], v)} (Y)" for v in sel], fontsize=6.5)
        ax.axvline(0, color="k", lw=.5); ax.legend(fontsize=7, loc="lower right")
        dX, dY = (pair[n][f"PRED_{target}"] - pair[n][f"BASELINE_{target}"] for n in ("X", "Y"))
        ax.set_title(f"{'BMI' if target == 'BMI' else 'Weight'}: Patient X ({dX:+.2f}) vs Patient Y ({dY:+.2f} {UNIT[target]})", loc="left", fontsize=8)
        ax.set_xlabel(f"SHAP value ({UNIT[target]}); below 0 = lower than cohort-average change", fontsize=7); panel_letter(ax, "EF"[j], x=-0.55)
    fig.text(.5, .008, f"SHAP (exact TreeExplainer-equivalent TreeSHAP) for the XGBoost component, {len(samp):,} random {F.HOLDOUT} test patients plus X and Y (never used for fitting, tuning or selection); one-hot terms summed per variable. "
             "The pre-operative value of the outcome itself\n(pre-op BMI for BMI, pre-op weight for weight) is excluded from A-D because it dominates; E-F show all variables, values coarsened. Attribution describes model behaviour, not causal effects.",
             ha="center", fontsize=5.8, color="#444")
    utils.save_fig(fig, "fig7_shap_patients_X_Y", subdir=OUT)
    F.save_table(pd.concat(tabs), "fig7_shap_importance_documented_layout.csv"); F.save_table(pd.DataFrame(rows), "fig7_patient_pair_shap.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--best-model", default="E3_NNLS_stack_RF_XGB_MLP"); ap.add_argument("--only", nargs="*", type=int, default=[3, 6, 7])
    a = ap.parse_args(); style(); pair = F.load_pair()
    for n in a.only:
        utils.log(f"Figure {n} (patients X/Y) ...")
        {3: lambda: figure3(pair), 6: lambda: figure6(pair, a.best_model), 7: lambda: figure7(pair)}[n]()
