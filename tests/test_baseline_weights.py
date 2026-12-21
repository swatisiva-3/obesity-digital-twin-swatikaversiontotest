"""Checks config.VARIABLE_RATIONALE against the weights printed in
NHANES_MBSAQIP_Coder_Reference.pdf, Part 1 (MBSAQIP, pages 1-3).
Run:  python -m pytest tests/   (or: python tests/test_baseline_weights.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# domain -> {config variable name: weight % in the reference}.  BMI is an alias of BMI_HIGH_BAR there,
# so it carries no weight of its own; HGT / race / sex / hispanic / opyear / specialty are weighted in
# the reference but are context-only (contributes_to_severity_score False) in this pipeline.
REFERENCE = {
    "Adiposity": {"BMI_HIGH_BAR": 30, "WGT_HIGH_BAR": 25, "WGT_CLOSEST": 20, "HGT": 10, "VENOUS_STASIS": 8, "MOBILITY_DEVICE": 4},
    "Metabolic": {"DIABETES": 25, "HTN_MEDS": 18, "HYPERLIPIDEMIA": 15, "SLEEP_APNEA": 12, "RENAL_INSUFFICIENCY": 10,
                  "DIALYSIS": 7, "GERD": 6, "ALBUMIN": 4, "CREATININE": 3},
    "Behavioral": {"FUNSTATPRESURG": 30, "SMOKER": 25, "CHRONIC_STEROIDS": 15, "PREVIOUS_SURGERY": 10, "PRIORITY": 10},
    "Socio-Environmental": {"AGE": 20, "ASACLASS": 20, "RACE": 20, "SEX": 15, "HISPANIC": 10, "OPYEAR": 10, "SURGSPECIALTY_BAR": 5},
}

def test_weights_match_reference():
    for dom, ref in REFERENCE.items():
        have = {v: s["weight"] for v, s in config.VARIABLE_RATIONALE[dom]["variables"].items() if s["weight"] > 0}
        assert have == ref, f"{dom}: config {have} != reference {ref}"

def test_era_limited_variables_have_columns():
    for dom in config.VARIABLE_RATIONALE.values():
        for v in config.ERA_LIMITED_VARIABLES & set(dom["variables"]):
            assert dom["variables"][v]["column"] == v

if __name__ == "__main__":
    test_weights_match_reference(); test_era_limited_variables_have_columns(); print("OK")
