"""Risk adjustment: logistic models for mortality and readmission.

Expected events per department come from patient-level predicted
probabilities (age, severity, diagnosis, length of stay). A sensitivity
model without LOS is also fitted, because LOS is partly a consequence of
care rather than a pure admission-time risk factor.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from p6_common import TABLES, funnel_limits, load_admissions, oe_ci, overdispersion


def design(df, with_los=True):
    cols = ["Age", "severity_weight"]
    if with_los:
        cols.append("los_days")
    X = pd.get_dummies(df[cols + ["Diagnosis", "Gender"]],
                       columns=["Diagnosis", "Gender"], drop_first=True, dtype=float)
    return sm.add_constant(X)


def fit_expected(df, outcome, with_los=True):
    X = design(df, with_los)
    y = df[outcome].astype(float)
    model = sm.Logit(y, X).fit(disp=0, maxiter=500, method="lbfgs")
    assert model.mle_retvals.get("converged", True), f"{outcome} model did not converge"
    return model, model.predict(X)


def oe_table(df, outcome, expected, label):
    d = df.assign(expected=expected)
    g = d.groupby("Department").agg(
        admissions=("Patient_ID", "size"), observed=(outcome, "sum"),
        expected=("expected", "sum")).reset_index()
    g["oe_ratio"] = (g["observed"] / g["expected"]).round(3)
    cis = [oe_ci(o, e) for o, e in zip(g["observed"], g["expected"])]
    g["oe_ci_low"] = [round(c[0], 3) for c in cis]
    g["oe_ci_high"] = [round(c[1], 3) for c in cis]
    phi = overdispersion(g["observed"], g["expected"])
    for z, name in [(1.96, "95"), (3.09, "998")]:
        lo, hi = funnel_limits(g["expected"], z, phi=max(phi, 1.0))
        g[f"funnel_{name}_low"] = np.round(lo, 3)
        g[f"funnel_{name}_high"] = np.round(hi, 3)
    g["inside_95"] = (g["oe_ratio"] >= g["funnel_95_low"]) & (g["oe_ratio"] <= g["funnel_95_high"])
    g["inside_998"] = (g["oe_ratio"] >= g["funnel_998_low"]) & (g["oe_ratio"] <= g["funnel_998_high"])
    g["outcome"] = label
    g["overdispersion_phi"] = round(phi, 3)
    return g, phi


def main():
    df = load_admissions()
    results = {}
    ors_all = []
    for outcome, label in [("mortality", "Mortality"), ("readmission", "Readmission")]:
        model, exp_main = fit_expected(df, outcome, with_los=True)
        _, exp_nolos = fit_expected(df, outcome, with_los=False)
        auc = roc_auc_score(df[outcome], exp_main)
        auc_nolos = roc_auc_score(df[outcome], exp_nolos)
        g, phi = oe_table(df, outcome, exp_main, label)
        g.to_csv(TABLES / f"oe_{outcome}.csv", index=False)
        g2, phi2 = oe_table(df, outcome, exp_nolos, label)
        g2.to_csv(TABLES / f"oe_{outcome}_no_los.csv", index=False)
        ors = pd.DataFrame({"outcome": label, "term": model.params.index,
                            "odds_ratio": np.exp(model.params).round(3),
                            "ci_low": np.exp(model.conf_int()[0]).round(3),
                            "ci_high": np.exp(model.conf_int()[1]).round(3),
                            "p_value": model.pvalues})
        ors_all.append(ors)
        results[outcome] = {
            "events": int(df[outcome].sum()),
            "rate_pct": round(100 * df[outcome].mean(), 2),
            "auc_with_los": round(float(auc), 3),
            "auc_without_los": round(float(auc_nolos), 3),
            "overdispersion_phi": round(phi, 3),
            "phi_no_los": round(phi2, 3),
            "departments_inside_95": int(g["inside_95"].sum()),
            "departments_inside_998": int(g["inside_998"].sum()),
            "oe_range": [float(g["oe_ratio"].min()), float(g["oe_ratio"].max())],
            "oe_range_no_los": [float(g2["oe_ratio"].min()), float(g2["oe_ratio"].max())],
        }
        print(label, results[outcome])
        print(g[["Department", "observed", "expected", "oe_ratio", "inside_95"]]
              .to_string(index=False))
    pd.concat(ors_all).to_csv(TABLES / "risk_model_odds_ratios.csv", index=False)
    (TABLES / "risk_adjustment_summary.json").write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
