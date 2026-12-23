"""
15_patient_example_figures.py
===============================
Patient-example versions of Figures 3, 5, 6 and 7, plus a comparison table of the two example patients.
Needs 14_select_patient_pair.py (patient_pair.json) and the outputs of steps 7 and 10.  Writes into
outputs/main figures with the patient example/ .

  Fig 3  A  total-score UMAP, MEANINGFUL clusters only (>= 1% of the fit sample; smaller ones grey), clusters numbered
         B  mean 0-100 severity score of each meaningful cluster (table); Patients X and Y starred / boxed / labelled in black
  Fig 5  Model metrics, 2024 test set, bars: 3 baselines | 3 complex models | 4 ensembles; R2, MAE, RMSE; A = BMI, B = weight
  Fig 6  A,B  predicted BMI / weight trajectory over follow-up days 0-30: Patient X, Patient Y (own model-implied trajectories,
         labelled at their own follow-up day) and the overall 2024 test trajectory.  No observed values for the patients.
         C,D  observed vs predicted, 2024 test set (no patient labels)
  Fig 7  left column BMI, right column weight:  global importance (2024) | effect direction | Patient X vs Patient Y SHAP
  Table  pair_comparison_table.png / .csv : what is the same and what differs between X and Y

Run:   python 15_patient_example_figures.py [--only 3 5 6 7 table] [--best-model E3_NNLS_stack_RF_XGB_MLP]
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
MIN_CLUSTER_FRAC = 0.01
LABEL = {"BMI": "Pre-op BMI", "BMI_HIGH_BAR": "Highest BMI", "WGT_HIGH_BAR": "Highest weight", "WGT_CLOSEST": "Pre-op weight",
         "HGT": "Height", "FOLLOWUP_DAY": "Follow-up day", "PREVIOUS_SURGERY": "Previous surgery", "AGE": "Age", "SEX": "Sex",
         "ALBUMIN": "Albumin", "SLEEP_APNEA": "Sleep apnea", "RACE": "Race", "HISPANIC": "Hispanic ethnicity", "CREATININE": "Creatinine",
         "OPYEAR": "Operation year", "ASACLASS": "ASA class", "DIABETES": "Diabetes", "SMOKER": "Smoking", "FUNSTATPRESURG": "Functional status",
         "CHRONIC_STEROIDS": "Chronic steroids", "HTN_MEDS": "Hypertension meds", "HYPERLIPIDEMIA": "Hyperlipidemia", "GERD": "GERD",
         "RENAL_INSUFFICIENCY": "Renal insufficiency", "DIALYSIS": "Dialysis", "VENOUS_STASIS": "Venous stasis", "SURGSPECIALTY_BAR": "Surgical specialty"}
lab = lambda v: LABEL.get(v, v.replace("_", " ").title())
PRE_OP_OF = {"BMI": "BMI", "WEIGHT": "WGT_CLOSEST"}          # the outcome's own pre-operative value (left out of the global panels)
UNIT = {"BMI": "kg/m$^2$", "WEIGHT": "kg"}
NAME = {"BMI": "BMI", "WEIGHT": "Weight"}
CLUSTER_CMAP = plt.get_cmap("tab20")


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 9})


def panel_letter(ax, letter, x=-0.02):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right")


def disp(rows, i, var):
    """Value shown next to a variable name for patient i (age as a 5-year band, numbers rounded)."""
    col = next((c for c in (f"{var}__STD", f"{var.replace('_BAR', '')}__STD", var) if c in rows.columns), None)
    if col is None:
        return ""
    v = rows[col].iloc[i]
    if pd.isna(v):
        return "missing"
    if var == "AGE":
        a = int(float(v)); return f"{a // 5 * 5}-{a // 5 * 5 + 4} y"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return {"Metabolic and bariatric surgeon": "Bariatric surg.", "Black or African American": "Black/Afr. Am."}.get(str(v), str(v))
    return f"{f:.1f}" if var in ("ALBUMIN", "CREATININE") else f"{f:.0f}"


# ------------------------------------------------------------------------------------------------------------- Figure 3
def figure3(pair):
    e = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "07_embeddings_fit_sample.parquet"))
    sc = config.SCORED_PATH if os.path.exists(config.SCORED_PATH) else os.path.join(config.OUTPUT_DIR, "03_scored.parquet")
    e = e.merge(pd.read_parquet(sc, columns=["PATIENT_KEY", "TOTAL_PHENOTYPE_SCORE"]), on="PATIENT_KEY", how="left").rename(columns={"TOTAL_PHENOTYPE_SCORE": "TOTAL_SCORE"})
    sizes = e["TOTAL_CLUSTER"].value_counts(); ids = sorted(k for k in sizes.index if k >= 0 and sizes[k] >= MIN_CLUSTER_FRAC * len(e))
    n_all = int((sizes.index >= 0).sum()); n_small = int(sizes[[k for k in sizes.index if k >= 0 and k not in ids]].sum())
    col = {c: CLUSTER_CMAP(i % 20) for i, c in enumerate(ids)}
    fig = plt.figure(figsize=(13, 9.5)); gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=.1)
    ax = fig.add_subplot(gs[0]); x, y, c = e["TOTAL_UMAP1"].values, e["TOTAL_UMAP2"].values, e["TOTAL_CLUSTER"].values
    small = ~np.isin(c, ids); ax.scatter(x[small], y[small], s=1, color="lightgrey", alpha=.5, rasterized=True)
    for k in ids:
        m = c == k; ax.scatter(x[m], y[m], s=2, color=col[k], alpha=.65, rasterized=True)
    for k in ids:
        m = c == k; ax.text(np.median(x[m]), np.median(y[m]), str(k), fontsize=7, fontweight="bold", ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=.1", fc="white", ec="none", alpha=.75), zorder=5)
    offs = {"X": (50, -50), "Y": (-100, 45)}
    for n, rec in pair.items():
        r = e[e["PATIENT_KEY"] == rec["PATIENT_KEY"]].iloc[0]
        px, py = r["TOTAL_UMAP1"], r["TOTAL_UMAP2"]
        ax.scatter([px], [py], marker="*", s=480, color="black", edgecolors="white", linewidths=.8, zorder=20)
        ax.annotate(f"Patient {n}", (px, py), xytext=offs[n], textcoords="offset points", fontsize=10, fontweight="bold", color="black", zorder=21,
                    bbox=dict(boxstyle="round,pad=.25", fc="white", ec="black", lw=1.3), arrowprops=dict(arrowstyle="-", color="black", lw=1))
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{len(ids)} meaningful clusters (each >= {MIN_CLUSTER_FRAC:.0%} of patients; n = {len(e):,})", loc="left"); panel_letter(ax, "A")
    ax.text(.01, .01, f"grey = {n_all - len(ids)} small clusters ({n_small:,} patients, not interpreted)", transform=ax.transAxes, fontsize=6.5, color="#555")
    cols = [f"{d}_SCORE" for d in F.DOMAINS] + ["TOTAL_SCORE"]; names = ["Adiposity", "Metabolic", "Behavioral", "Socio-Env.", "Total"]
    prof = e[e["TOTAL_CLUSTER"].isin(ids)].groupby("TOTAL_CLUSTER")[cols].mean().loc[ids]
    sub = gs[1].subgridspec(1, 4, width_ratios=[.06, 1, .3, .05], wspace=.03)
    strip = fig.add_subplot(sub[0]); hm = fig.add_subplot(sub[1]); cb = fig.add_subplot(sub[3])
    strip.imshow(np.array([[col[k][:3]] for k in ids]), aspect="auto"); strip.set_xticks([]); strip.set_yticks(range(len(ids)))
    strip.set_yticklabels(ids, fontsize=6.5); strip.set_ylabel("Cluster")
    for s in strip.spines.values(): s.set_visible(False)
    im = hm.imshow(prof.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            v = prof.values[i, j]; hm.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v > 65 else "black")
    hm.set_xticks(range(5)); hm.set_xticklabels(names, rotation=45, ha="right", fontsize=7); hm.set_yticks([])
    for n, rec in pair.items():
        i = ids.index(int(rec["TOTAL_CLUSTER"]))
        hm.add_patch(plt.Rectangle((-.5, i - .5), 5, 1, fill=False, ec="black", lw=2.2, zorder=10))
        hm.text(5.0, i, f"  Patient {n}", color="black", fontweight="bold", fontsize=8, va="center", clip_on=False)
    fig.colorbar(im, cax=cb, label="Mean score (0 = least, 100 = most severe)")
    hm.set_title("Severity score by cluster", loc="left"); panel_letter(hm, "B", x=0.0)
    utils.save_fig(fig, "fig3_phenotyping_patients_X_Y", subdir=OUT)
    rows = []
    for n, rec in pair.items():
        r = e[e["PATIENT_KEY"] == rec["PATIENT_KEY"]].iloc[0]
        rows.append({"patient": n, "total_cluster": int(r["TOTAL_CLUSTER"]), **{k: round(float(r[k]), 1) for k in cols}})
    F.save_table(pd.DataFrame(rows), "fig3_patient_pair_clusters.csv"); prof.round(1).to_csv(os.path.join(config.OUTPUT_DIR, OUT, "fig3_cluster_mean_scores.csv"))


# ------------------------------------------------------------------------------------------------------------- Figure 5
GROUPS = [("Baseline", "#9e9e9e", ["Carry-forward", "Mean-change", "Ridge"]),
          ("Complex model", "#6baed6", ["RandomForest", "XGBoost", "MLP"]),
          ("Ensemble", "#08519c", ["XGB+RF", "XGB+MLP", "RF+MLP", "XGB+RF+MLP"])]
SHOW = {"Carry-forward": "Carry-forward (pre-op)", "Mean-change": "Pre-op + mean change", "Ridge": "Ridge", "RandomForest": "Random forest", "XGBoost": "XGBoost",
        "MLP": "MLP", "XGB+RF": "XGB + RF", "XGB+MLP": "XGB + MLP", "RF+MLP": "RF + MLP", "XGB+RF+MLP": "XGB + RF + MLP"}


def figure5():
    p = F.predictions(); rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
    for r, target in enumerate(mu.TARGET_NAMES):
        y = p[mu.TARGETS[target]["outcome"]].values; preds, _ = F.model_predictions(p, target)
        met = {}
        for g, cc, ms in GROUPS:
            for m in ms:
                q = preds[m]; ok = ~(np.isnan(y) | np.isnan(q)); err = q[ok] - y[ok]
                met[m] = {"R2": 1 - np.sum(err ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2), "MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)), "n": int(ok.sum())}
                rows.append({"target": target, "group": g, "model": SHOW[m], **met[m]})
        order = [m for _, _, ms in GROUPS for m in ms]; ypos = np.arange(len(order))[::-1]
        for c, metric in enumerate(["R2", "MAE", "RMSE"]):
            ax = axes[r, c]; vals = [met[m][metric] for m in order]
            colors = [cc for _, cc, ms in GROUPS for _ in ms]
            ax.barh(ypos, vals, color=colors, height=.72)
            span = max(vals) - (0.85 if metric == "R2" else 0)
            for yy, v in zip(ypos, vals):
                ax.text(v + .008 * span, yy, f"{v:.3f}" if metric == "R2" else f"{v:.2f}", va="center", fontsize=7)
            if metric == "R2":
                ax.set_xlim(0.85, 1.0); ax.set_xlabel("R$^2$ (axis starts at 0.85)")
            else:
                ax.set_xlim(0, max(vals) * 1.15); ax.set_xlabel(f"{metric} ({UNIT[target]})")
            ax.set_title({"R2": "R$^2$", "MAE": "MAE", "RMSE": "RMSE"}[metric], loc="left")
            ax.set_yticks(ypos); ax.set_yticklabels([SHOW[m] for m in order] if c == 0 else [])
            ax.grid(axis="x", alpha=.25)
            for yb in (6.5, 3.5):
                ax.axhline(yb, color="lightgrey", lw=.8)
        axes[r, 0].text(-.62, 1.16, f"{'AB'[r]}   {NAME[target]} prediction", transform=axes[r, 0].transAxes, fontsize=11, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=8, color=cc, label=g) for g, cc, _ in GROUPS], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .035))
    fig.text(.5, .005, f"30-day post-operative outcome, {F.HOLDOUT} held-out test set (n = {rows[0]['n']:,} BMI / {rows[-1]['n']:,} weight); models trained on 2017-2023, ensembles are equal-weight averages of the single models.",
             ha="center", fontsize=6.5, color="#444")
    fig.tight_layout(rect=(0, .08, 1, .97)); utils.save_fig(fig, "fig5_model_metrics_2024", subdir=OUT)
    F.save_table(pd.DataFrame(rows), "fig5_model_metrics_2024.csv")


# ------------------------------------------------------------------------------------------------------------- Figure 6
def figure6(pair, best, min_n=100):
    p = F.predictions(); curves = F.patient_curves({n: r["PATIENT_KEY"] for n, r in pair.items()})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5)); pts = []
    for k, target in enumerate(mu.TARGET_NAMES):
        t = mu.TARGETS[target]; colname = "BMI_30D" if target == "BMI" else "WEIGHT_30D"
        d = pd.DataFrame({"day": p["FOLLOWUP_DAY"].values, "pred": p[f"PRED_{colname}__XGBoost"].values}).dropna()
        prof = d.groupby("day").agg(n=("pred", "size"), pred=("pred", "mean")); prof = prof[prof["n"] >= min_n]
        ax = axes[0, k]; ax.plot(prof.index, prof["pred"], "-", color="black", lw=2, label=f"Overall {F.HOLDOUT} test (mean predicted, n = {int(prof['n'].sum()):,})")
        for n, rec in pair.items():
            c = curves[n]; ax.plot(c["day"], c[f"{target}_pred"], "-", color=PC[n], lw=1.8, label=f"Patient {n}: own model-implied trajectory")
            day = rec["FOLLOWUP_DAY"]; v = float(c.loc[c["day"] == day, f"{target}_pred"].iloc[0])
            ax.scatter([day], [v], s=70, color=PC[n], edgecolors="black", zorder=8)
            ob = float(rec[f"OUTCOME_{target}"])
            ax.annotate(f"Patient {n}, day {day}\npredicted {v:.1f} {UNIT[target]}\nobserved {ob:.1f} {UNIT[target]}", (day, v), xytext=(10, 34 if n == "X" else -52), textcoords="offset points", fontsize=7.5,
                        fontweight="bold", color=PC[n], bbox=dict(boxstyle="round,pad=.2", fc="white", ec=PC[n], lw=1), arrowprops=dict(arrowstyle="-", color=PC[n], lw=1), zorder=9)
            pts.append({"patient": n, "target": target, "follow_up_day": day, "baseline": rec[f"BASELINE_{target}"], "predicted_at_follow_up": v, "observed_at_follow_up": ob})
        ax.grid(alpha=.2); ax.set_xlabel("Follow-up day after surgery"); ax.set_ylabel(f"Predicted {'BMI (kg/m$^2$)' if target == 'BMI' else 'weight (kg)'}")
        ax.set_title(f"{NAME[target]}: predicted trajectory", loc="left"); panel_letter(ax, "AB"[k]); ax.legend(fontsize=6.5, loc="center right", frameon=False)
        ax = axes[1, k]; obs = p[t["outcome"]].values; pred = p[f"PRED_{colname}__{best}"].values
        ok = ~(np.isnan(obs) | np.isnan(pred)); o, q = obs[ok], pred[ok]
        hb = ax.hexbin(o, q, gridsize=70, bins="log", cmap="Blues", mincnt=1)
        lo, hi = np.nanpercentile(np.r_[o, q], [.05, 99.95]); ax.plot([lo, hi], [lo, hi], color="grey", lw=.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        for n, rec in pair.items():              # the two patients: point at (observed, predicted by the best ensemble), guide lines to both axes, name only
            row = p[p["PATIENT_KEY"] == rec["PATIENT_KEY"]].iloc[0]; xo, yp = float(row[t["outcome"]]), float(row[f"PRED_{colname}__{best}"])
            dash = (0, (4, 4)) if n == "X" else (4, (4, 4))          # alternating dashes keep both lines visible where they coincide
            ax.plot([xo, xo], [lo, yp], color=PC[n], lw=1.3, ls=dash, zorder=6); ax.plot([lo, xo], [yp, yp], color=PC[n], lw=1.3, ls=dash, zorder=6)
            ax.scatter([xo], [yp], s=34, color=PC[n], edgecolors="black", linewidths=1, zorder=9)
            ax.annotate(f"Patient {n}", (xo, yp), xytext=(-62, 34) if n == "X" else (30, -42), textcoords="offset points", fontsize=8, fontweight="bold", color=PC[n],
                        bbox=dict(boxstyle="round,pad=.25", fc="white", ec=PC[n], lw=1), arrowprops=dict(arrowstyle="-", color=PC[n], lw=1), zorder=10)
        err = q - o; r2 = 1 - np.sum(err ** 2) / np.sum((o - o.mean()) ** 2)
        ax.text(.04, .96, f"{F.HOLDOUT} test (n = {ok.sum():,})\nR$^2$ = {r2:.3f}  RMSE = {np.sqrt(np.mean(err ** 2)):.2f}  MAE = {np.mean(np.abs(err)):.2f}\nMean error = {np.mean(err):+.2f} {UNIT[target]}",
                transform=ax.transAxes, va="top", fontsize=6.5, bbox=dict(fc="white", ec="lightgrey", alpha=.9), zorder=11)
        ax.set_xlabel(f"Observed 30-day {'BMI (kg/m$^2$)' if target == 'BMI' else 'weight (kg)'}"); ax.set_ylabel(f"Predicted ({UNIT[target]})")
        ax.set_title(f"{NAME[target]}: observed vs predicted", loc="left"); panel_letter(ax, "CD"[k]); fig.colorbar(hb, ax=ax, fraction=.046, pad=.02, label="Patients (log scale)")
    fig.text(.5, .005, f"A-B: predicted values from the XGBoost model. Overall = mean prediction over all {F.HOLDOUT} test patients with that recorded follow-up day (days with n >= {min_n}). Patient X / Y curves hold the patient's own features fixed and vary only the follow-up day "
             f"(model-implied, not measured trajectories).\nC-D: {best} (selected on validation only); {F.HOLDOUT} was never used for fitting, tuning or selection. Mean error = mean(predicted - observed).", ha="center", fontsize=5.8, color="#444")
    fig.tight_layout(rect=(0, .03, 1, 1)); utils.save_fig(fig, "fig6_prediction_patients_X_Y", subdir=OUT)
    F.save_table(pd.DataFrame(pts), "fig6_patient_pair_predictions.csv")


# ------------------------------------------------------------------------------------------------------------- Figure 7
def figure7(pair, n_explain=12000):
    p = F.predictions(); keys_pair = [r["PATIENT_KEY"] for r in pair.values()]
    keys = list(dict.fromkeys(list(p["PATIENT_KEY"].sample(min(n_explain, len(p)), random_state=config.RANDOM_SEED)) + keys_pair))
    samp, Xs, cols, contrib, prep, f2v, f2d = F.shap_for_keys(keys); idx = {k: i for i, k in enumerate(keys)}
    fig = plt.figure(figsize=(14, 13.5)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15], hspace=.42, wspace=.62); tabs = []; rows = []
    letters = {("BMI", 0): "A", ("BMI", 1): "B", ("BMI", 2): "C", ("WEIGHT", 0): "D", ("WEIGHT", 1): "E", ("WEIGHT", 2): "F"}
    for j, target in enumerate(mu.TARGET_NAMES):
        sv = contrib[:, j, :-1] * prep.y_stds.values[j]
        vs = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2v[c]).sum().T
        shown = vs.drop(columns=[PRE_OP_OF[target]]); imp = shown.abs().mean().sort_values(ascending=False).head(10)
        tabs.append(pd.DataFrame({"target": target, "variable": imp.index, "mean_abs_shap": imp.values}))
        ax = fig.add_subplot(gs[0, j]); r = imp[::-1]
        ax.barh([lab(v) for v in r.index], r.values, color="#0072b2")
        for yy, v in enumerate(r.values): ax.text(v, yy, f" {v:.2f}", va="center", fontsize=6.5)
        ax.set_xlabel(f"Mean |SHAP| ({UNIT[target]})"); ax.set_title(f"{NAME[target]}: global importance, {F.HOLDOUT}", loc="left"); panel_letter(ax, letters[(target, 0)], x=-0.5)
        ax = fig.add_subplot(gs[1, j]); order = list(imp.index); rs = np.random.RandomState(0)
        for i, v in enumerate(order[::-1]):
            fc = [c for c in cols if f2v[c] == v]
            val = pd.Series(Xs[fc[0]].values if len(fc) == 1 else Xs[fc].abs().sum(axis=1).values).rank(pct=True).values
            ax.scatter(shown[v].values, i + rs.uniform(-.28, .28, len(shown)), c=val, cmap="cividis", s=1.5, alpha=.5, rasterized=True)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([lab(v) for v in order[::-1]]); ax.axvline(0, color="k", lw=.5)
        ax.set_xlabel(f"SHAP value ({UNIT[target]}; effect on prediction)"); ax.set_title(f"{NAME[target]}: effect direction", loc="left"); panel_letter(ax, letters[(target, 1)], x=-0.3)
        cbar = fig.colorbar(cm.ScalarMappable(norm=Normalize(0, 1), cmap="cividis"), ax=ax, fraction=.03, pad=.01, ticks=[0, 1]); cbar.ax.set_yticklabels(["Low", "High"]); cbar.set_label("Feature value", fontsize=6)
        ia = {n: idx[rec["PATIENT_KEY"]] for n, rec in pair.items()}                       # patient bars: all variables (incl. the pre-op value)
        sel = sorted(set(sum([list(vs.iloc[i].abs().sort_values(ascending=False).index[:7]) for i in ia.values()], [])),
                     key=lambda v: -max(abs(vs[v].iloc[i]) for i in ia.values()))[::-1]
        ax = fig.add_subplot(gs[2, j]); y = np.arange(len(sel)); h = .38
        for o, (n, i) in enumerate(ia.items()):
            ax.barh(y + (o - .5) * h, [vs[v].iloc[i] for v in sel], height=h, color=PC[n], label=f"Patient {n}")
            rows += [{"patient": n, "target": target, "variable": v, "value_shown": disp(samp, i, v), "shap": float(vs[v].iloc[i])} for v in sel]
        ax.set_yticks(y); ax.set_yticklabels([f"{lab(v)}: {disp(samp, ia['X'], v)} (X) | {disp(samp, ia['Y'], v)} (Y)" for v in sel], fontsize=6.5)
        ax.axvline(0, color="k", lw=.5); ax.legend(fontsize=7, loc="lower right")
        dX, dY = (pair[n][f"PRED_{target}"] for n in ("X", "Y")); u = UNIT[target]
        ax.set_title(f"{NAME[target]}: Patient X vs Patient Y  (predicted {dX:.1f} vs {dY:.1f} {u})", loc="left", fontsize=8)
        ax.set_xlabel(f"SHAP value ({u}); below 0 = lowers the predicted change vs the cohort average", fontsize=7); panel_letter(ax, letters[(target, 2)], x=-0.5)
    fig.text(.5, .008, f"SHAP (exact TreeSHAP) for the XGBoost model on {len(samp):,} random {F.HOLDOUT} test patients plus X and Y (never used for fitting, tuning or selection); one-hot terms summed per variable. "
             "Pre-op BMI (BMI panels) and pre-op weight (weight panels) are left out of the global panels because they dominate; the X-vs-Y panels show all variables.\n"
             "SHAP values are contributions to the predicted 30-day CHANGE in BMI / weight; attribution describes model behaviour, not causal effects.", ha="center", fontsize=5.8, color="#444")
    utils.save_fig(fig, "fig7_shap_patients_X_Y", subdir=OUT)
    F.save_table(pd.concat(tabs), "fig7_shap_importance_2024.csv"); F.save_table(pd.DataFrame(rows), "fig7_patient_pair_shap.csv")


# ------------------------------------------------------------------------------------------------------------- comparison table
def pair_table(pair):
    e = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "07_embeddings_fit_sample.parquet"))
    sc = config.SCORED_PATH if os.path.exists(config.SCORED_PATH) else os.path.join(config.OUTPUT_DIR, "03_scored.parquet")
    e = e.merge(pd.read_parquet(sc, columns=["PATIENT_KEY", "TOTAL_PHENOTYPE_SCORE"]), on="PATIENT_KEY")
    rec = {n: e[e["PATIENT_KEY"] == r["PATIENT_KEY"]].iloc[0] for n, r in pair.items()}
    f1 = lambda v: f"{v:.1f}"
    band = lambda a: f"{a // 5 * 5}-{a // 5 * 5 + 4} y"
    V = lambda n, v: pair[n]["values"][v]
    num = lambda n, v: (f"{V(n, v):.1f}" if v in ("ALBUMIN", "CREATININE") else f"{V(n, v):.0f}")
    lines = [("SAME BY DESIGN", None, None),
             ("Sex", pair["X"]["SEX"], pair["Y"]["SEX"]), ("Age", band(pair["X"]["AGE"]), band(pair["Y"]["AGE"])),
             ("Pre-op BMI (kg/m$^2$)", f1(pair["X"]["BASELINE_BMI"]), f1(pair["Y"]["BASELINE_BMI"])),
             ("Pre-op weight (kg)", f"{pair['X']['BASELINE_WEIGHT']:.0f}", f"{pair['Y']['BASELINE_WEIGHT']:.0f}"),
             ("DIFFERENT", None, None),
             ("Follow-up day", pair["X"]["FOLLOWUP_DAY"], pair["Y"]["FOLLOWUP_DAY"])]
    for v in ["DIABETES", "HTN_MEDS", "HYPERLIPIDEMIA", "GERD", "SLEEP_APNEA", "PREVIOUS_SURGERY", "CHRONIC_STEROIDS", "SMOKER", "RACE"]:
        a, b = V("X", v), V("Y", v)
        lines.append((lab(v), a.replace(".0", "") if v == "HTN_MEDS" else a, b.replace(".0", "") if v == "HTN_MEDS" else b))
    for v in ["BMI_HIGH_BAR", "WGT_HIGH_BAR", "ALBUMIN", "CREATININE"]:
        lines.append((lab(v), num("X", v), num("Y", v)))
    lines += [("MODEL OUTPUT", None, None), ("Total-score cluster", pair["X"]["TOTAL_CLUSTER"], pair["Y"]["TOTAL_CLUSTER"])]
    for d in F.DOMAINS:
        lines.append((f"{d} score (0-100)", f"{rec['X'][d + '_SCORE']:.0f}", f"{rec['Y'][d + '_SCORE']:.0f}"))
    lines += [("Total score (0-100)", f"{rec['X']['TOTAL_PHENOTYPE_SCORE']:.0f}", f"{rec['Y']['TOTAL_PHENOTYPE_SCORE']:.0f}"),
              ("Predicted BMI at own follow-up (kg/m$^2$)", f1(pair["X"]["PRED_BMI"]), f1(pair["Y"]["PRED_BMI"])),
              ("Predicted weight at own follow-up (kg)", f"{pair['X']['PRED_WEIGHT']:.1f}", f"{pair['Y']['PRED_WEIGHT']:.1f}")]
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(lines) + 1)); ax.axis("off")
    tb = ax.table(cellText=[[str(a), str(b) if b is not None else "", str(c) if c is not None else ""] for a, b, c in lines], colLabels=["", "Patient X", "Patient Y"],
                  cellLoc="center", colLoc="center", loc="center", colWidths=[.5, .25, .25]); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.25)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#222"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
        elif lines[r - 1][1] is None:
            cell.set_facecolor("#e8eef5"); cell.get_text().set_fontweight("bold")
        if c == 0 and r > 0:
            cell.get_text().set_ha("left"); cell.get_text().set_x(.02)
    ax.set_title("The two example patients: similar on the basics, different on everything else", fontsize=9, fontweight="bold")
    utils.save_fig(fig, "pair_comparison_table", subdir=OUT)
    pd.DataFrame([(a, b, c) for a, b, c in lines if b is not None], columns=["item", "Patient_X", "Patient_Y"]).to_csv(os.path.join(config.OUTPUT_DIR, OUT, "pair_comparison_table.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--best-model", default="E3_NNLS_stack_RF_XGB_MLP"); ap.add_argument("--only", nargs="*", default=["3", "5", "6", "7", "table"])
    a = ap.parse_args(); style(); pair = F.load_pair(); pair.pop("not_different", None)
    for n in a.only:
        utils.log(f"{n} ...")
        {"3": lambda: figure3(pair), "5": figure5, "6": lambda: figure6(pair, a.best_model), "7": lambda: figure7(pair), "table": lambda: pair_table(pair)}[n]()
