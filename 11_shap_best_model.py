"""
11_shap_best_model.py
======================
STEP 11 -- "which variables drive the prediction": SHAP for the XGBoost model of Step 10
(exact TreeExplainer, so no sampling error in the attribution itself).

Explains the predicted 30-day CHANGE (BMI in kg/m^2, weight in kg) of N test patients stratified by
operation year (config.SHAP_N_EXPLAIN). One-hot columns are summed back to their variable, then
variables are summed to their DOMAIN (Adiposity / Metabolic / Behavioral / Socio-Environmental / Follow-up timing).

INPUT : models/xgb_bmi_weight_30d.json, models/tree_preprocessor.json, 03/04 scored parquet, split json
OUTPUT: outputs/excel/11_shap_importance.xlsx   (variable, domain, by-year importance, top interactions-free ranking)
        outputs/figures/11_shap_global_bar_{BMI,WEIGHT}.png, 11_shap_domain_bar.png,
        11_shap_beeswarm_top12_{BMI,WEIGHT}.png, 11_shap_domain_by_year.png
"""
import os

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import model_utils as mu
import utils


def load_xgb():
    m = xgb.XGBRegressor(); m.load_model(os.path.join(config.MODEL_DIR, "xgb_bmi_weight_30d.json"))
    prep = mu.Preprocessor.from_dict(utils.load_json(os.path.join(config.MODEL_DIR, "tree_preprocessor.json")))
    meta = utils.load_json(os.path.join(config.MODEL_DIR, "tree_preprocessor.json"))
    return m, prep, meta["feature_to_variable"], meta["feature_to_domain"]


def stratified(frame, n, seed):
    per = max(1, n // frame["OPYEAR"].nunique())
    parts = [g.sample(min(len(g), per), random_state=seed) for _, g in frame.groupby("OPYEAR")]
    return pd.concat(parts)


def main():
    utils.log("=" * 70); utils.log("STEP 11: SHAP FOR THE XGBOOST MODEL"); utils.log("=" * 70)
    model, prep, f2v, f2d = load_xgb()
    df, _ = mu.load_scored_with_fallback(); df["OPYEAR"] = df["OPYEAR"].astype(str)
    split = mu.get_or_create_split(df); test = mu.split_frames(df, split)["test"]; del df
    samp = stratified(test, config.SHAP_N_EXPLAIN, config.RANDOM_SEED).reset_index(drop=True)
    Xs = prep.transform_X(mu.build_feature_matrix(samp)[0])
    cols = list(Xs.columns)
    # the XGB model is multi-output; explain each target through its own booster slice via predict contributions
    booster = model.get_booster()
    contrib = booster.predict(xgb.DMatrix(Xs.values, feature_names=None), pred_contribs=True, strict_shape=True)
    # strict_shape -> (n, n_targets, n_features+1)
    res, rows = {}, []
    for j, t in enumerate(mu.TARGET_NAMES):
        sv = contrib[:, j, :-1] * prep.y_stds.values[j]          # back to real units (kg/m^2 or kg)
        res[t] = sv
        var_sv = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2v[c]).sum().T
        for v in var_sv.columns:
            rows.append({"target": t, "variable": v, "domain": f2d.get(next(c for c in cols if f2v[c] == v), ""),
                         "mean_abs_shap": float(var_sv[v].abs().mean())})
        imp = var_sv.abs().mean().sort_values()
        fig, ax = plt.subplots(figsize=(8, 0.28 * len(imp) + 1.5))
        ax.barh(imp.index, imp.values, color="#3182bd"); ax.set_xlabel(f"mean |SHAP| on predicted 30-day {t} change")
        ax.set_title(f"Global variable importance, XGBoost ({t})")
        utils.save_fig(fig, f"11_shap_global_bar_{t}")
        top = imp.index[-12:]
        fig, ax = plt.subplots(figsize=(8, 6))
        for i, v in enumerate(top):
            vals = Xs[[c for c in cols if f2v[c] == v]].iloc[:, 0].values
            ax.scatter(var_sv[v], np.full(len(var_sv), i) + np.random.RandomState(0).uniform(-.3, .3, len(var_sv)),
                       c=pd.Series(vals).rank(pct=True), cmap="coolwarm", s=3, alpha=.5)
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top); ax.axvline(0, color="k", lw=.5)
        ax.set_xlabel(f"SHAP value (change in 30-day {t}); colour = feature value rank (blue low, red high)")
        utils.save_fig(fig, f"11_shap_beeswarm_top12_{t}")
        if t == mu.TARGET_NAMES[0]:
            dom = pd.DataFrame(sv, columns=cols).T.groupby(lambda c: f2d[c]).sum().T
            by_year = dom.abs().groupby(samp["OPYEAR"].values).mean()
            fig, ax = plt.subplots(figsize=(8, 4)); dom.abs().mean().sort_values().plot.barh(ax=ax, color="#31a354")
            ax.set_xlabel("mean |SHAP| summed per domain"); ax.set_title("Domain contribution (BMI change)")
            utils.save_fig(fig, "11_shap_domain_bar")
            fig, ax = plt.subplots(figsize=(9, 4.5)); by_year.plot.bar(ax=ax); ax.set_ylabel("mean |SHAP| per domain")
            utils.save_fig(fig, "11_shap_domain_by_year")
    imp = pd.DataFrame(rows)
    dom_tab = imp.groupby(["target", "domain"])["mean_abs_shap"].sum().reset_index()
    utils.save_excel_sheets(utils.excel_path("11_shap_importance.xlsx"), {
        "variables": imp.sort_values(["target", "mean_abs_shap"], ascending=[True, False]), "domains": dom_tab,
        "notes": pd.DataFrame({"note": [f"{len(samp)} test patients stratified by year; exact TreeSHAP; units = kg/m^2 (BMI) or kg (weight) of predicted 30-day change.",
                                        "One-hot columns summed back to variable; variables summed to domain."]})})
    utils.log("Step 11 complete.")


if __name__ == "__main__":
    main()
