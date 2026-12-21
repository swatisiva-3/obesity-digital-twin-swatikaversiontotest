"""
09_flag_increment_learning.py
==============================
STEP 9 -- year-ahead FLAG-INCREMENT weight learning (the "flag-increment weights" claim).

This ADDS to, and never changes, the clinical definitions, flag rules and base weights in
config.py / 02_preprocessing.py / scoring_engine.py. It asks: is nudging a variable's weight
according to how its flag relates to real outcomes logical, and does it generalise forward in time?

Protocol (leakage-safe, chronological):
  for every learn-year N in config.YEARS (except the held-out temporal year):
      1. use ONLY patients operated in year N
      2. for every flag-eligible variable compute
            - flag prevalence in year N
            - odds ratio (with 95% CI) of the flag for ANY 30-day complication
              (REOP30 / READ30 / INTV30 -- see COMPLICATION_COLUMNS; change it there if the team
              defines "outcome relevance" differently)
      3. a variable is ELIGIBLE for an increment only if prevalence >= MIN_PREVALENCE and the
         OR CI excludes 1; the increment is  sign * FLAG_WEIGHT_STEP * min(1, |ln OR| / LN_OR_CAP)
         (so the largest possible nudge is exactly config.FLAG_WEIGHT_STEP, as in the existing rule)
      4. the weight change is capped at MAX_WITHIN_DOMAIN_CHANGE (50 %) of the base weight, and
         each domain is re-normalised to sum to 100
      5. weights learned on year N are APPLIED to year N+1 (never to N itself)
  The held-out temporal year (config.TEMPORAL_HOLDOUT_YEAR) is never used for learning; weights
  learned on the year before it are applied to it.

Validation of the weights (written to the Excel):
  - weight stability between consecutive learn-years (Spearman rho; claim passes at >= 0.90)
  - outcome relevance: AUC of the TOTAL phenotype score for any complication in year N+1, using
    (a) clinical base weights, (b) the existing count-based nudge, (c) year-ahead learned weights
  - rank agreement of patients' total scores between (a) and (c)

INPUT : outputs/03_scored.parquet (needs __SEVERITY, __FLAG, REOP30/READ30/INTV30 from Steps 1-3)
OUTPUT: outputs/excel/09_flag_increment_learning.xlsx
        outputs/09_year_ahead_scored_totals.parquet
        outputs/figures/09_flag_increment_weights.png
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import scoring_engine as se
import utils

COMPLICATION_COLUMNS = ["REOP30", "READ30", "INTV30"]
MIN_PREVALENCE = 0.01          # a flag must be present in >= 1 % of that year's patients
LN_OR_CAP = np.log(2.0)        # |ln OR| at/above which the full FLAG_WEIGHT_STEP is applied
MAX_WITHIN_DOMAIN_CHANGE = 0.50  # a weight may move by at most 50 % of its base value
STABILITY_THRESHOLD = 0.90


def _is_yes(s):
    """REOP30/READ30/INTV30 come as text ('Yes'/'No'/'Unknown'...) -> 1/0/NaN."""
    t = s.astype("string").str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index)
    out[t.isin(["yes", "1", "true"])] = 1.0
    out[t.isin(["no", "0", "false"])] = 0.0
    return out


def any_complication(df):
    cols = [c for c in COMPLICATION_COLUMNS if c in df.columns]
    if not cols:
        raise SystemExit("None of REOP30/READ30/INTV30 are in the scored data -- re-run Steps 1-3.")
    m = pd.concat([_is_yes(df[c]) for c in cols], axis=1)
    y = m.max(axis=1)                  # any 'Yes'
    y[m.isna().all(axis=1)] = np.nan   # unknown if every component unknown
    return y


def odds_ratio(flag, y):
    """Haldane-corrected OR with Woolf 95% CI."""
    f, y = np.asarray(flag, bool), np.asarray(y, float)
    m = np.isfinite(y)
    f, y = f[m], y[m].astype(bool)
    a, b = np.sum(f & y) + .5, np.sum(f & ~y) + .5
    c, d = np.sum(~f & y) + .5, np.sum(~f & ~y) + .5
    lor = np.log(a * d / (b * c))
    se_ = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return lor, lor - 1.96 * se_, lor + 1.96 * se_, int(np.sum(f)), int(m.sum())


def learn_year(sub, y, base):
    """Learn increments from ONE year's data. Returns (weights, table)."""
    rows, weights = [], {d: dict(w) for d, w in base.items()}
    for domain, vw in base.items():
        avail = se.available_variables(domain)
        for v in vw:
            fc = f"{v}__FLAG"
            if fc not in sub.columns or v in config.FLAG_INELIGIBLE_VARIABLES:
                continue
            flag = sub[fc].fillna(False).astype(bool).values
            lor, lo, hi, n_flag, n = odds_ratio(flag, y.values)
            prev = n_flag / max(n, 1)
            eligible = prev >= MIN_PREVALENCE and (lo > 0 or hi < 0)
            inc = 0.0
            if eligible:
                inc = np.sign(lor) * config.FLAG_WEIGHT_STEP * min(1.0, abs(lor) / LN_OR_CAP)
            cap = MAX_WITHIN_DOMAIN_CHANGE * base[domain][v]
            inc = float(np.clip(inc, -cap, cap))
            weights[domain][v] = max(0.0, base[domain][v] + inc)
            if prev < MIN_PREVALENCE:
                reason = f"excluded: flag prevalence {prev:.2%} < {MIN_PREVALENCE:.0%}"
            elif not (lo > 0 or hi < 0):
                reason = "excluded: odds-ratio 95% CI includes 1"
            else:
                reason = "eligible: increment = sign x step x min(1, |lnOR|/cap), capped at 50% of baseline"
            rows.append({"domain": domain, "variable": v,
                         "reference_weight_raw": config.VARIABLE_RATIONALE[domain]["variables"][v]["weight"],
                         "base_weight": base[domain][v], "flag_prevalence": prev, "n_flagged": n_flag,
                         "n_unflagged": n - n_flag,
                         "odds_ratio": float(np.exp(lor)), "OR_CI_low": float(np.exp(lo)), "OR_CI_high": float(np.exp(hi)),
                         "eligible": bool(eligible), "increment": inc, "reason": reason})
        weights[domain] = se.renormalize_weights(weights[domain])
    table = pd.DataFrame(rows)
    table["updated_weight"] = [weights[d][v] for d, v in zip(table["domain"], table["variable"])]
    return weights, table


def total_score(df, w):
    ds = se.compute_domain_scores(df, w)
    return se.compute_total_score(ds, se.default_domain_weights())


def safe_auc(y, s):
    m = np.isfinite(y) & np.isfinite(s)
    if m.sum() < 100 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


def main():
    utils.log("=" * 70)
    utils.log("STEP 9: YEAR-AHEAD FLAG-INCREMENT WEIGHT LEARNING")
    utils.log("=" * 70)
    df = utils.read_model_columns(config.SCORED_PATH, extra_suffixes=("__FLAG",))
    df["OPYEAR"] = df["OPYEAR"].astype(str)
    df["ANY_COMPLICATION"] = any_complication(df)
    years = sorted(df["OPYEAR"].unique())
    base = se.default_variable_weights()
    count_nudge = se.apply_flag_count_weight_nudge(df, base)   # existing rule, for comparison
    utils.log(f"years in data: {years}; complication rate (known): "
              f"{df['ANY_COMPLICATION'].mean():.4f} over {df['ANY_COMPLICATION'].notna().sum():,} patients")

    learned, tables, perf, scored_parts = {}, [], [], []
    for yr in years:
        if yr == config.TEMPORAL_HOLDOUT_YEAR:
            continue    # never learn from the held-out year
        sub = df[df["OPYEAR"] == yr]
        learned[yr], t = learn_year(sub, sub["ANY_COMPLICATION"], base)
        tables.append(t.assign(learn_year=yr))
        nxt = [y for y in years if y > yr]
        tag = f"weights_{yr}_learned_for_{nxt[0]}" if nxt else f"weights_{yr}_learned"
        wdir = os.path.join(config.OUTPUT_DIR, "yearly_weights"); os.makedirs(wdir, exist_ok=True)
        t.rename(columns={"base_weight": "baseline_weight_pct", "odds_ratio": "effect_size_OR"}).to_csv(
            os.path.join(wdir, tag + ".csv"), index=False)

    # apply weights learned in year N to year N+1 (the next year present in the data)
    for i, yr in enumerate(years[:-1]):
        nxt = years[i + 1]
        if yr not in learned:
            continue
        tgt = df[df["OPYEAR"] == nxt]
        y = tgt["ANY_COMPLICATION"].values
        s_clin, s_nudge, s_learn = total_score(tgt, base), total_score(tgt, count_nudge), total_score(tgt, learned[yr])
        perf.append({"learn_year": yr, "apply_year": nxt, "n_apply": len(tgt),
                     "AUC_clinical_weights": safe_auc(y, s_clin.values),
                     "AUC_count_nudge_weights": safe_auc(y, s_nudge.values),
                     "AUC_year_ahead_learned": safe_auc(y, s_learn.values),
                     "rank_corr_clinical_vs_learned": float(spearmanr(s_clin, s_learn, nan_policy="omit")[0]),
                     "mean_total_clinical": float(s_clin.mean()), "mean_total_learned": float(s_learn.mean())})
        scored_parts.append(pd.DataFrame({"PATIENT_KEY": tgt["PATIENT_KEY"].values, "OPYEAR": nxt,
                                          "TOTAL_CLINICAL": s_clin.values, "TOTAL_YEAR_AHEAD": s_learn.values}))
    perf = pd.DataFrame(perf)

    # stability of the learned weight vector between consecutive learn-years
    flat = {yr: pd.Series({(d, v): w for d, vw in learned[yr].items() for v, w in vw.items()}) for yr in learned}
    stab = []
    ly = sorted(flat)
    for a, b in zip(ly[:-1], ly[1:]):
        rho = spearmanr(flat[a], flat[b])[0]
        stab.append({"year_a": a, "year_b": b, "spearman_weight_stability": float(rho),
                     "passes_0.90": bool(rho >= STABILITY_THRESHOLD)})
    stab = pd.DataFrame(stab)

    tab = pd.concat(tables, ignore_index=True)
    wide_w = pd.DataFrame(flat).reset_index().rename(columns={"level_0": "domain", "level_1": "variable"})
    wide_w.insert(2, "base_weight", [base[d][v] for d, v in zip(wide_w["domain"], wide_w["variable"])])
    wide_w["count_nudge_weight"] = [count_nudge[d][v] for d, v in zip(wide_w["domain"], wide_w["variable"])]

    utils.save_excel_sheets(utils.excel_path("09_flag_increment_learning.xlsx"), {
        "1_learned_weights_by_year": wide_w, "2_flag_stats_by_year": tab,
        "3_stability": stab, "4_outcome_relevance": perf,
        "notes": pd.DataFrame({"note": [
            f"Outcome = any of {COMPLICATION_COLUMNS} == Yes within 30 days (unknown if all unknown).",
            f"Eligible: prevalence >= {MIN_PREVALENCE:.0%} and OR 95% CI excludes 1. Largest increment = config.FLAG_WEIGHT_STEP.",
            f"Per-variable change capped at {MAX_WITHIN_DOMAIN_CHANGE:.0%} of base weight; domains re-normalised to 100.",
            f"Learn year N -> apply year N+1. Held-out year {config.TEMPORAL_HOLDOUT_YEAR} is never learned from.",
            "Clinical definitions, flag rules and base weights are untouched; this is an additive analysis.",
        ]})})
    if scored_parts:
        pd.concat(scored_parts).to_parquet(os.path.join(config.OUTPUT_DIR, "09_year_ahead_scored_totals.parquet"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    mean_inc = tab.groupby("variable")["increment"].mean().sort_values()
    ax.barh(mean_inc.index, mean_inc.values, color=["firebrick" if x > 0 else "steelblue" for x in mean_inc.values])
    ax.axvline(0, color="k", lw=.6); ax.set_xlabel("mean learned increment across learn-years (weight points)")
    ax.set_title("Flag-increment direction and size")
    ax = axes[1]
    if len(perf):
        x = np.arange(len(perf)); wd = .27
        for k, (c, lab) in enumerate([("AUC_clinical_weights", "clinical"), ("AUC_count_nudge_weights", "count nudge"),
                                      ("AUC_year_ahead_learned", "year-ahead")]):
            ax.bar(x + (k - 1) * wd, perf[c], wd, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([f"{a}->{b}" for a, b in zip(perf.learn_year, perf.apply_year)], rotation=45)
        lo = np.nanmin(perf[["AUC_clinical_weights", "AUC_count_nudge_weights", "AUC_year_ahead_learned"]].values)
        ax.set_ylim(max(0.4, lo - .02), None); ax.set_ylabel("AUC, total score vs any 30-day complication")
        ax.set_title("Outcome relevance on the NEXT year"); ax.legend()
    fig.tight_layout()
    utils.save_fig(fig, "09_flag_increment_weights")
    utils.log("Stability:\n" + stab.round(4).to_string(index=False))
    utils.log("Outcome relevance:\n" + perf.round(4).to_string(index=False))
    utils.log("Step 9 complete.")


if __name__ == "__main__":
    main()
