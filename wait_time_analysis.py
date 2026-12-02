"""Wait-time distribution and triage-compliance proxy.

Triage logic says Critical patients should wait less than Low-severity
patients. This module tests whether the data show that gradient
(Kruskal-Wallis across severities, Spearman trend, share waiting > 4h)
and reports the result as found.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

from p6_common import SEVERITY_ORDER, TABLES, load_admissions


def main():
    df = load_admissions()
    g = df.groupby("severity", observed=True)["Wait_Time_Minutes"]
    stats = g.agg(["count", "mean", "median",
                   lambda s: s.quantile(0.75), lambda s: s.quantile(0.90),
                   lambda s: 100 * (s > 240).mean()]).reset_index()
    stats.columns = ["severity", "n", "mean_min", "median_min", "p75_min",
                     "p90_min", "pct_over_4h"]
    stats = stats.round(1)
    stats.to_csv(TABLES / "wait_by_severity.csv", index=False)
    by_dept = df.groupby("Department")["Wait_Time_Minutes"].agg(
        ["count", "mean", "median"]).round(1).reset_index()
    by_dept.to_csv(TABLES / "wait_by_department.csv", index=False)

    groups = [df.loc[df["severity"] == s, "Wait_Time_Minutes"] for s in SEVERITY_ORDER]
    kw_stat, kw_p = kruskal(*groups)
    rho, rho_p = spearmanr(df["severity_weight"], df["Wait_Time_Minutes"])
    med = stats.set_index("severity")["median_min"]
    summary = {
        "overall_mean_min": round(float(df["Wait_Time_Minutes"].mean()), 1),
        "overall_median_min": float(df["Wait_Time_Minutes"].median()),
        "pct_over_4h": round(100 * float((df["Wait_Time_Minutes"] > 240).mean()), 1),
        "kruskal_H": round(float(kw_stat), 2), "kruskal_p": float(kw_p),
        "spearman_rho": round(float(rho), 4), "spearman_p": float(rho_p),
        "median_low": float(med["Low"]), "median_critical": float(med["Critical"]),
        "critical_waits_less": bool(med["Critical"] < med["Low"]),
        "triage_gradient_present": bool(rho < 0 and rho_p < 0.05),
        "by_severity": stats.to_dict("records"),
    }
    (TABLES / "wait_time_summary.json").write_text(json.dumps(summary, indent=1))
    print(stats.to_string(index=False))
    print({k: summary[k] for k in ["kruskal_H", "kruskal_p", "spearman_rho",
                                   "spearman_p", "critical_waits_less",
                                   "triage_gradient_present"]})
    return summary


if __name__ == "__main__":
    main()
