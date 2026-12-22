"""
14_select_patient_pair.py
==========================
Chooses the two example patients (X and Y) for the patient-example versions of Figures 3, 6 and 7, by a fixed rule
written down here -- not by eye.

POOL        2024 held-out test patients that are ALSO in the Step-7 UMAP/PhenoGraph fit sample (so each has a real point
            in Figure 3), with a recorded follow-up day.
ACCURATE    XGBoost 30-day BMI and weight errors both no larger than the 2024 test-set MEDIAN absolute error.
            (A good prediction is needed for the explanation to be worth reading; failure cases are a separate figure.)
MATCHED     same sex, same follow-up day (within the inter-quartile range of days), baseline BMI within 0.5 kg/m^2,
            and in DIFFERENT total-score PhenoGraph clusters.
CONTRAST    "Adiposity share" = sum |SHAP| over Adiposity variables / sum |SHAP| over all patient variables (BMI-change target;
            the follow-up-timing term is excluded). Patient X = the higher share, patient Y = the lower share.
            Among all matched pairs, the pair with the LARGEST difference in adiposity share is chosen, i.e. the two patients
            start in the same place but the model explains their predicted change differently.

Writes outputs/main figures with the patient example/patient_pair.json (+ shortlist CSV).
Patient-level values stay in outputs/ (git-ignored). The figures print coarsened values only.

Run:  python 14_select_patient_pair.py          then   python 13_publication_figures.py --with-patients
"""
import importlib
import json
import os

import numpy as np
import pandas as pd

import config
import utils

figs = importlib.import_module("13_publication_figures")

BMI_TOL = 0.5


def main():
    out_dir = utils.ensure_dir(os.path.join(config.OUTPUT_DIR, figs.PATIENT_SUBDIR))
    p = figs.predictions()
    emb = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "07_embeddings_fit_sample.parquet"),
                          columns=["PATIENT_KEY", "OPYEAR", "TOTAL_CLUSTER"])
    emb = emb[emb["OPYEAR"].astype(str) == figs.HOLDOUT]
    lo_day, hi_day = p["FOLLOWUP_DAY"].quantile([.25, .75])
    err = {t: (p[f"PRED_{c}__XGBoost"] - p[mu_t["outcome"]]).abs() for t, c, mu_t in
           [(t, "BMI_30D" if t == "BMI" else "WEIGHT_30D", figs.mu.TARGETS[t]) for t in figs.mu.TARGET_NAMES]}
    med = {t: float(err[t].median()) for t in err}
    utils.log(f"2024 test median |error| (XGBoost): BMI {med['BMI']:.3f} kg/m2, weight {med['WEIGHT']:.3f} kg; day IQR {lo_day:.0f}-{hi_day:.0f}")
    ok = p[(err["BMI"] <= med["BMI"]) & (err["WEIGHT"] <= med["WEIGHT"]) & p["FOLLOWUP_DAY"].between(lo_day, hi_day)]
    pool = ok.merge(emb[["PATIENT_KEY", "TOTAL_CLUSTER"]], on="PATIENT_KEY")
    pool = pool[pool["TOTAL_CLUSTER"] >= 0].reset_index(drop=True)
    utils.log(f"candidate pool: {len(pool):,} accurate 2024 test patients present in the UMAP fit sample")

    rows, Xs, cols, contrib, prep, f2v, f2d = figs.shap_for_keys(pool["PATIENT_KEY"])
    sv = pd.DataFrame(contrib[:, 0, :-1] * prep.y_stds.values[0], columns=cols).T.groupby(lambda c: f2v[c]).sum().T
    dom = {v: f2d[next(c for c in cols if f2v[c] == v)] for v in sv.columns}
    patient_vars = [v for v in sv.columns if dom[v] != figs.mu.TIME_DOMAIN]
    adip = [v for v in patient_vars if dom[v] == "Adiposity"]
    pool["ADIPOSITY_SHARE"] = sv[adip].abs().sum(axis=1).values / sv[patient_vars].abs().sum(axis=1).values
    pool["SEX"] = rows["SEX__STD"].astype(str).values
    pool["FOLLOWUP_DAY"] = pool["FOLLOWUP_DAY"].astype(int)

    m = pool.merge(pool, on=["SEX", "FOLLOWUP_DAY"], suffixes=("_X", "_Y"))
    m = m[(m["ADIPOSITY_SHARE_X"] > m["ADIPOSITY_SHARE_Y"]) & ((m["BASELINE_BMI_X"] - m["BASELINE_BMI_Y"]).abs() <= BMI_TOL)
          & (m["TOTAL_CLUSTER_X"] != m["TOTAL_CLUSTER_Y"])].copy()
    if m.empty:
        raise SystemExit("No pair satisfies the matching rule -- loosen BMI_TOL or enlarge the pool.")
    m["SHARE_GAP"] = m["ADIPOSITY_SHARE_X"] - m["ADIPOSITY_SHARE_Y"]
    m = m.sort_values(["SHARE_GAP"], ascending=False)
    m.head(10).to_csv(os.path.join(out_dir, "pair_shortlist.csv"), index=False)
    best = m.iloc[0]
    utils.log(f"{len(m):,} matched pairs; chosen adiposity-share gap = {best['SHARE_GAP']:.3f}")

    pair = {}
    for lab in ("X", "Y"):
        g = lambda c: best[c] if c in ("FOLLOWUP_DAY", "SEX") else best[f"{c}_{lab}"]
        i = int(np.where(pool["PATIENT_KEY"].values == g("PATIENT_KEY"))[0][0])
        pair[lab] = {"PATIENT_KEY": str(g("PATIENT_KEY")), "FOLLOWUP_DAY": int(g("FOLLOWUP_DAY")), "SEX": str(g("SEX")),
                     "BASELINE_BMI": float(g("BASELINE_BMI")), "BASELINE_WEIGHT": float(g("BASELINE_WEIGHT_KG")),
                     "OUTCOME_BMI": float(g("OUTCOME_BMI_30D")), "OUTCOME_WEIGHT": float(g("OUTCOME_WEIGHT_30D_KG")),
                     "PRED_BMI": float(g("PRED_BMI_30D__XGBoost")), "PRED_WEIGHT": float(g("PRED_WEIGHT_30D__XGBoost")),
                     "ADIPOSITY_SHARE": float(g("ADIPOSITY_SHARE")), "TOTAL_CLUSTER": int(g("TOTAL_CLUSTER")),
                     "top_nonadiposity_drivers": [v for v in sv.iloc[i][[v for v in patient_vars if dom[v] != "Adiposity"]].abs().sort_values(ascending=False).index[:3]]}
    with open(os.path.join(out_dir, "patient_pair.json"), "w") as f:
        json.dump(pair, f, indent=2)
    utils.log("Pair written: " + json.dumps({k: {x: v[x] for x in ("FOLLOWUP_DAY", "BASELINE_BMI", "PRED_BMI", "OUTCOME_BMI", "ADIPOSITY_SHARE", "TOTAL_CLUSTER", "top_nonadiposity_drivers")} for k, v in pair.items()}))


if __name__ == "__main__":
    main()
