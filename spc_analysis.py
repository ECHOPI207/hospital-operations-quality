"""Statistical process control: monthly p-charts and a census run chart.

Special-cause rules applied (annotated on charts and exported):
  R1 point beyond 3-sigma limits
  R2 8 consecutive points on the same side of the centre line
  R3 6 consecutive points steadily increasing or decreasing
  R4 2 of 3 consecutive points beyond 2-sigma on the same side
The first and last calendar months are partial (data edges) and are
excluded from the p-charts.
"""
import json

import numpy as np
import pandas as pd

from p6_common import TABLES, load_admissions, load_census, pchart_limits


def apply_rules(p, pbar, n):
    lo3, hi3 = pchart_limits(pbar, n, 3.0)
    lo2, hi2 = pchart_limits(pbar, n, 2.0)
    p = np.asarray(p, dtype=float)
    flags = []
    for i in range(len(p)):
        rules = []
        if p[i] > hi3[i] or p[i] < lo3[i]:
            rules.append("R1")
        if i >= 7:
            w = p[i - 7:i + 1]
            if np.all(w > pbar) or np.all(w < pbar):
                rules.append("R2")
        if i >= 5:
            w = p[i - 5:i + 1]
            if np.all(np.diff(w) > 0) or np.all(np.diff(w) < 0):
                rules.append("R3")
        if i >= 2:
            w = p[i - 2:i + 1]
            if np.sum(w > hi2[i - 2:i + 1]) >= 2 or np.sum(w < lo2[i - 2:i + 1]) >= 2:
                rules.append("R4")
        flags.append("+".join(rules))
    return flags, lo3, hi3, lo2, hi2


def pchart(df, outcome):
    monthly = df.groupby("month").agg(n=("Patient_ID", "size"),
                                      events=(outcome, "sum")).reset_index()
    monthly = monthly.iloc[1:-1].reset_index(drop=True)  # drop partial edge months
    monthly["p"] = monthly["events"] / monthly["n"]
    pbar = monthly["events"].sum() / monthly["n"].sum()
    flags, lo3, hi3, lo2, hi2 = apply_rules(monthly["p"], pbar, monthly["n"])
    monthly["pbar"] = round(pbar, 5)
    monthly["ucl"] = np.round(hi3, 5)
    monthly["lcl"] = np.round(lo3, 5)
    monthly["special_cause"] = flags
    return monthly, pbar


def main():
    df = load_admissions()
    summary = {}
    for outcome in ["readmission", "mortality"]:
        m, pbar = pchart(df, outcome)
        m.to_csv(TABLES / f"pchart_{outcome}.csv", index=False)
        flagged = m[m["special_cause"] != ""]
        summary[outcome] = {
            "pbar_pct": round(100 * pbar, 2),
            "months": int(len(m)),
            "special_cause_months": flagged[["month", "special_cause"]]
            .to_dict("records"),
        }
        print(outcome, summary[outcome])

    # Per-department SPC status (readmission p-charts, special-cause count)
    rows = []
    for dept, g in df.groupby("Department"):
        m, _ = pchart(g, "readmission")
        sc = int((m["special_cause"] != "").sum())
        rows.append({"department": dept, "special_cause_months": sc,
                     "spc_status": "Stable" if sc == 0 else "Review"})
    pd.DataFrame(rows).to_csv(TABLES / "spc_status_by_department.csv", index=False)

    census = load_census()
    total = census.groupby("date")["census"].sum().reset_index()
    total.to_csv(TABLES / "census_run_chart.csv", index=False)
    # steady-state window: drop first/last 30 days (ramp edges)
    steady = total.iloc[30:-30]
    summary["census"] = {
        "median_steady": float(steady["census"].median()),
        "mean_steady": round(float(steady["census"].mean()), 1),
        "p95_steady": float(steady["census"].quantile(0.95)),
        "max_steady": int(steady["census"].max()),
    }
    (TABLES / "spc_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary["census"])
    print(pd.DataFrame(rows).to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
