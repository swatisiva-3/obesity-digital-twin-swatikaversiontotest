"""
12_digital_twin_patient.py
===========================
STEP 12 -- the patient-level digital twin for ONE patient (default: first test patient, or --patient KEY).

Shows (1) the patient's four domain scores + total (start state), (2) the predicted trajectory over
follow-up days 0-60 for BMI and weight (predicted state, XGBoost + MLP agree/disagree), and
(3) a SHAP waterfall of WHY the 30-day change is predicted (XGBoost, exact TreeSHAP).
The patient must come from the data; model inputs are never invented.

Run : python 12_digital_twin_patient.py --patient 2024_1234567
OUT : outputs/figures/12_digital_twin_<KEY>.png, outputs/excel/12_digital_twin_<KEY>.xlsx
"""
import argparse
import os

import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import model_utils as mu
import utils

DOMAINS = list(config.VARIABLE_RATIONALE.keys())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--patient"); ap.add_argument("--horizon", type=int, default=60)
    a = ap.parse_args()
    df, _ = mu.load_scored_with_fallback(); df["OPYEAR"] = df["OPYEAR"].astype(str)
    split = mu.get_or_create_split(df); test = mu.split_frames(df, split)["test"]; del df
    key = a.patient or test["PATIENT_KEY"].iloc[0]
    row = test[test["PATIENT_KEY"] == key]
    if row.empty:
        raise SystemExit(f"{key} not in the TEST split (patients used for fitting are not shown as digital-twin examples).")
    meta = utils.load_json(os.path.join(config.MODEL_DIR, "tree_preprocessor.json"))
    prep = mu.Preprocessor.from_dict(meta); f2v, f2d = meta["feature_to_variable"], meta["feature_to_domain"]
    m = xgb.XGBRegressor(); m.load_model(os.path.join(config.MODEL_DIR, "xgb_bmi_weight_30d.json"))
    days = np.arange(0, a.horizon + 1)
    sweep = pd.concat([row.assign(FOLLOWUP_DAY=float(d)) for d in days], ignore_index=True)
    ch = prep.inverse_Y(m.predict(prep.transform_X(mu.build_feature_matrix(sweep)[0]).values))
    bmi_traj = row["BASELINE_BMI"].iloc[0] + ch[:, 0]; w_traj = row["BASELINE_WEIGHT_KG"].iloc[0] + ch[:, 1]
    d30 = int(min(30, a.horizon))
    x1 = prep.transform_X(mu.build_feature_matrix(row.assign(FOLLOWUP_DAY=float(d30)))[0])
    contrib = m.get_booster().predict(xgb.DMatrix(x1.values), pred_contribs=True, strict_shape=True)[0, 0]
    sv = pd.Series(contrib[:-1] * prep.y_stds.values[0], index=x1.columns).groupby(f2v).sum().sort_values(key=abs)
    scores = {d: float(row[f"{d}_SCORE"].iloc[0]) for d in DOMAINS if f"{d}_SCORE" in row}
    scores["TOTAL"] = float(row["TOTAL_PHENOTYPE_SCORE"].iloc[0])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].bar(range(len(scores)), list(scores.values()), color=["#3182bd"] * (len(scores) - 1) + ["#e6550d"])
    ax[0].set_xticks(range(len(scores))); ax[0].set_xticklabels([k.replace("_", "\n") for k in scores], fontsize=8)
    ax[0].set_ylim(0, 100); ax[0].set_title("Start state: domain scores (0-100)")
    ax[1].plot(days, bmi_traj, color="#3182bd"); ax[1].set_xlabel("days after surgery"); ax[1].set_ylabel("predicted BMI (kg/m$^2$)")
    a2 = ax[1].twinx(); a2.plot(days, w_traj, color="#e6550d"); a2.set_ylabel("predicted weight (kg)")
    ax[1].axvline(30, ls=":", color="k"); ax[1].set_title(f"Predicted state: BMI {bmi_traj[d30]:.1f}, weight {w_traj[d30]:.1f} kg at day {d30}")
    top = sv.iloc[-10:]
    ax[2].barh(top.index, top.values, color=["#31a354" if v < 0 else "#de2d26" for v in top.values])
    ax[2].axvline(0, color="k", lw=.6); ax[2].set_xlabel("SHAP: effect on predicted 30-day BMI change (kg/m$^2$)")
    ax[2].set_title("Why: top drivers (green lowers BMI)")
    fig.suptitle(f"Digital twin, patient {key}", y=1.02); fig.tight_layout()
    utils.save_fig(fig, f"12_digital_twin_{key}")
    utils.save_excel_sheets(utils.excel_path(f"12_digital_twin_{key}.xlsx"), {
        "scores": pd.DataFrame([scores]),
        "trajectory": pd.DataFrame({"day": days, "pred_BMI": bmi_traj, "pred_weight_kg": w_traj}),
        "shap_day30_BMI_change": sv.reset_index().rename(columns={"index": "variable", 0: "shap_kg_m2"})})


if __name__ == "__main__":
    main()
