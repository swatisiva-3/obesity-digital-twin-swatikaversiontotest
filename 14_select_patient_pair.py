"""
14_select_patient_pair.py
==========================
Chooses the two example patients (X and Y) for the patient-example Figures 3, 5, 6 and 7 by a fixed rule written down here.

GOAL      Two 2024 held-out test patients who LOOK the same on the basics (sex, age, pre-operative BMI and weight) but differ on
          everything else, so the figures can show that similar patients still land in different clusters, have different
          severity scores, different predicted BMI / weight at their follow-up day and different SHAP explanations.

POOL      2024 test patients that are also in the Step-7 UMAP/PhenoGraph fit sample (so each has a real UMAP point and cluster),
          with a recorded follow-up day, in a MEANINGFUL total-score cluster (cluster size >= MIN_CLUSTER_FRAC of the fit sample).
SAME      sex; age (exact year); pre-op BMI within BMI_TOL kg/m2; pre-op weight within WGT_TOL kg.
DIFFERENT total-score cluster; follow-up day by >= MIN_DAY_GAP days; and as many as possible of the other model variables:
          categorical variables count as different when the categories differ; numeric ones when they differ by at least
          the gap in NUMERIC_GAP (highest BMI 3 kg/m2, highest weight 8 kg, albumin 0.3 g/dL, creatinine 0.2 mg/dL).
          (Operation year and "Hispanic ethnicity" are constant in 2024 and height follows from BMI and weight, so they are not counted.)
ACCURATE  both patients' XGBoost 30-day BMI and weight errors are within ACC_QUANTILE of the 2024 test errors (so the explanation
          is of a prediction that was actually good).
CHOICE    the pair with the most differing variables; ties broken by the larger spread of the four domain scores, then by the
          larger gap between the two predicted BMI values.
Prints how many of the counted variables differ and names any that could not be made to differ.

Writes outputs/main figures with the patient example/patient_pair.json (+ shortlist).  Patient-level values stay in outputs/ (git-ignored).
Run:  python 14_select_patient_pair.py          then   python 15_patient_example_figures.py
"""
import importlib
import json
import os

import numpy as np
import pandas as pd

import config
import model_utils as mu
import utils

F = importlib.import_module("13_publication_figures")

BMI_TOL, WGT_TOL, MIN_DAY_GAP = 0.5, 1.5, 5
MIN_CLUSTER_FRAC = 0.01          # a "meaningful" cluster holds >= 1% of the fit sample
ACC_QUANTILE = 0.9
CATEGORICAL = ["DIABETES", "HTN_MEDS", "HYPERLIPIDEMIA", "SLEEP_APNEA", "RENAL_INSUFFICIENCY", "GERD", "DIALYSIS", "FUNSTATPRESURG",
               "SMOKER", "CHRONIC_STEROIDS", "PREVIOUS_SURGERY", "ASACLASS", "RACE", "SURGSPECIALTY_BAR", "VENOUS_STASIS"]
NUMERIC_GAP = {"BMI_HIGH_BAR": 3.0, "WGT_HIGH_BAR": 8.0, "ALBUMIN": 0.3, "CREATININE": 0.2}


def raw_col(df, v):
    for c in (f"{v}__STD", f"{v.replace('_BAR', '')}__STD", v, f"{v}__SEVERITY"):
        if c in df.columns:
            return c
    return None


def main():
    out_dir = utils.ensure_dir(os.path.join(config.OUTPUT_DIR, F.PATIENT_SUBDIR))
    p = F.predictions()
    emb = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "07_embeddings_fit_sample.parquet"))
    sizes = emb["TOTAL_CLUSTER"].value_counts()
    meaningful = set(sizes[(sizes >= MIN_CLUSTER_FRAC * len(emb)) & (sizes.index >= 0)].index)
    utils.log(f"meaningful total-score clusters (>= {MIN_CLUSTER_FRAC:.0%} of {len(emb):,}): {len(meaningful)} of {int((sizes.index >= 0).sum())}")
    e24 = emb[emb["OPYEAR"].astype(str) == F.HOLDOUT]
    err = {}
    for t in mu.TARGET_NAMES:
        c = "BMI_30D" if t == "BMI" else "WEIGHT_30D"
        err[t] = (p[f"PRED_{c}__XGBoost"] - p[mu.TARGETS[t]["outcome"]]).abs()
    thr = {t: float(err[t].quantile(ACC_QUANTILE)) for t in err}
    utils.log("accuracy limits (|error|, XGBoost, 75th pct of 2024 test): " + ", ".join(f"{t} {thr[t]:.2f}" for t in thr))
    ok = (err["BMI"] <= thr["BMI"]) & (err["WEIGHT"] <= thr["WEIGHT"]) & p["FOLLOWUP_DAY"].notna()
    pool = p[ok].merge(e24.drop(columns=["OPYEAR"]), on="PATIENT_KEY")
    pool = pool[pool["TOTAL_CLUSTER"].isin(meaningful)].reset_index(drop=True)
    df, _ = mu.load_scored_with_fallback(); df["OPYEAR"] = df["OPYEAR"].astype(str)
    cols = {v: raw_col(df, v) for v in CATEGORICAL + list(NUMERIC_GAP)}
    miss = [v for v, c in cols.items() if c is None]
    if miss:
        utils.log(f"WARNING variables with no raw column (not counted): {miss}")
    use = ["PATIENT_KEY", "SEX__STD", "AGE__STD"] + [c for c in cols.values() if c]
    pool = pool.merge(df[df["PATIENT_KEY"].isin(pool["PATIENT_KEY"])][use], on="PATIENT_KEY"); del df
    utils.log(f"candidate pool: {len(pool):,} accurate 2024 test patients in meaningful clusters")

    cand = []
    dom = [f"{d}_SCORE" for d in F.DOMAINS]
    for (sex, age), g in pool.groupby(["SEX__STD", "AGE__STD"]):
        if len(g) < 2:
            continue
        g = g.reset_index(drop=True); n = len(g)
        i, j = np.triu_indices(n, 1)
        m = (np.abs(g["BASELINE_BMI"].values[i] - g["BASELINE_BMI"].values[j]) <= BMI_TOL) \
            & (np.abs(g["BASELINE_WEIGHT_KG"].values[i] - g["BASELINE_WEIGHT_KG"].values[j]) <= WGT_TOL) \
            & (np.abs(g["FOLLOWUP_DAY"].values[i] - g["FOLLOWUP_DAY"].values[j]) >= MIN_DAY_GAP) \
            & (g["TOTAL_CLUSTER"].values[i] != g["TOTAL_CLUSTER"].values[j])
        i, j = i[m], j[m]
        if not len(i):
            continue
        nd = np.zeros(len(i), int)
        for v in CATEGORICAL:
            if cols[v]:
                nd += (g[cols[v]].astype(str).values[i] != g[cols[v]].astype(str).values[j])
        for v, gap in NUMERIC_GAP.items():
            if cols[v]:
                nd += (np.abs(g[cols[v]].astype(float).values[i] - g[cols[v]].astype(float).values[j]) >= gap)
        spread = np.abs(g[dom].values[i] - g[dom].values[j]).sum(axis=1)
        dpred = np.abs(g["PRED_BMI_30D__XGBoost"].values[i] - g["PRED_BMI_30D__XGBoost"].values[j])
        cand.append(pd.DataFrame({"a": g["PATIENT_KEY"].values[i], "b": g["PATIENT_KEY"].values[j], "n_diff": nd, "spread": spread, "dpred": dpred}))
    if not cand:
        raise SystemExit("No pair satisfies the matching rule -- loosen BMI_TOL / WGT_TOL / ACC_QUANTILE.")
    c = pd.concat(cand).sort_values(["n_diff", "spread", "dpred"], ascending=False).reset_index(drop=True)
    c.head(25).to_csv(os.path.join(out_dir, "pair_shortlist.csv"), index=False)
    utils.log(f"{len(c):,} matched pairs; best differs on {int(c.loc[0, 'n_diff'])} of {sum(1 for v in cols.values() if v)} counted variables")
    best = c.iloc[0]; pk = pool.set_index("PATIENT_KEY"); pair = {}
    for lab, k in (("X", best["a"]), ("Y", best["b"])):
        r = pk.loc[k]
        pair[lab] = {"PATIENT_KEY": str(k), "FOLLOWUP_DAY": int(r["FOLLOWUP_DAY"]), "SEX": str(r["SEX__STD"]), "AGE": int(r["AGE__STD"]),
                     "BASELINE_BMI": float(r["BASELINE_BMI"]), "BASELINE_WEIGHT": float(r["BASELINE_WEIGHT_KG"]),
                     "OUTCOME_BMI": float(r["OUTCOME_BMI_30D"]), "OUTCOME_WEIGHT": float(r["OUTCOME_WEIGHT_30D_KG"]),
                     "PRED_BMI": float(r["PRED_BMI_30D__XGBoost"]), "PRED_WEIGHT": float(r["PRED_WEIGHT_30D__XGBoost"]),
                     "TOTAL_CLUSTER": int(r["TOTAL_CLUSTER"]),
                     "values": {v: (str(r[cols[v]]) if v in CATEGORICAL else float(r[cols[v]])) for v in cols if cols[v]}}
    pair["not_different"] = [v for v in CATEGORICAL if cols[v] and pair["X"]["values"][v] == pair["Y"]["values"][v]] + \
                            [v for v, gap in NUMERIC_GAP.items() if cols[v] and abs(pair["X"]["values"][v] - pair["Y"]["values"][v]) < gap]
    json.dump(pair, open(os.path.join(out_dir, "patient_pair.json"), "w"), indent=2)
    utils.log("variables that could not be made to differ: " + (", ".join(pair["not_different"]) or "none"))
    utils.log("pair: " + json.dumps({k: {x: (round(y, 2) if isinstance(y, float) else y) for x, y in pair[k].items() if x not in ("values", "PATIENT_KEY")} for k in ("X", "Y")}))


if __name__ == "__main__":
    main()
