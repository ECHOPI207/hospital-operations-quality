"""Department quality scorecard with defined RAG thresholds.

RAG rules (defined before looking at department results):
- O/E metrics: Green = inside 95% funnel limits; Amber = outside 95% but
  inside 99.8%; Red = outside 99.8%.
- SPC: Green = no special-cause months; Amber = 1-2; Red = 3+.
- Occupancy (modeled): Green <= 85%; Amber 85-92%; Red > 92%.
- CMI is shown for context (case-mix), not RAG-rated.
"""
import json

import pandas as pd

from p6_common import TABLES, load_admissions, load_census


def rag_oe(inside95, inside998):
    return "Green" if inside95 else "Amber" if inside998 else "Red"


def rag_spc(n):
    return "Green" if n == 0 else "Amber" if n <= 2 else "Red"


def rag_occ(pct):
    return "Green" if pct <= 85 else "Amber" if pct <= 92 else "Red"


def main():
    mort = pd.read_csv(TABLES / "oe_mortality.csv").set_index("Department")
    readm = pd.read_csv(TABLES / "oe_readmission.csv").set_index("Department")
    spc = pd.read_csv(TABLES / "spc_status_by_department.csv").set_index("department")
    census = load_census()
    occ = census.groupby("department").agg(
        mean_occupancy_pct=("occupancy_pct", "mean"),
        peak_occupancy_pct=("occupancy_pct", "max")).round(1)
    df = load_admissions()
    cmi = df.groupby("Department")["severity_weight"].mean().round(2)
    rows = []
    for dept in mort.index:
        rows.append({
            "department": dept,
            "admissions": int(mort.loc[dept, "admissions"]),
            "oe_mortality": mort.loc[dept, "oe_ratio"],
            "rag_mortality": rag_oe(mort.loc[dept, "inside_95"], mort.loc[dept, "inside_998"]),
            "oe_readmission": readm.loc[dept, "oe_ratio"],
            "rag_readmission": rag_oe(readm.loc[dept, "inside_95"], readm.loc[dept, "inside_998"]),
            "spc_special_cause_months": int(spc.loc[dept, "special_cause_months"]),
            "rag_spc": rag_spc(int(spc.loc[dept, "special_cause_months"])),
            "mean_occupancy_pct": float(occ.loc[dept, "mean_occupancy_pct"]),
            "peak_occupancy_pct": float(occ.loc[dept, "peak_occupancy_pct"]),
            "rag_occupancy": rag_occ(float(occ.loc[dept, "mean_occupancy_pct"])),
            "case_mix_index": float(cmi[dept]),
        })
    sc = pd.DataFrame(rows)
    sc.to_csv(TABLES / "quality_scorecard.csv", index=False)
    summary = {
        "green_cells": int((sc[["rag_mortality", "rag_readmission", "rag_spc",
                                 "rag_occupancy"]] == "Green").sum().sum()),
        "amber_cells": int((sc[["rag_mortality", "rag_readmission", "rag_spc",
                                 "rag_occupancy"]] == "Amber").sum().sum()),
        "red_cells": int((sc[["rag_mortality", "rag_readmission", "rag_spc",
                               "rag_occupancy"]] == "Red").sum().sum()),
        "amber_departments": sc.loc[sc[["rag_mortality", "rag_readmission",
                                        "rag_spc", "rag_occupancy"]]
                                    .eq("Amber").any(axis=1), "department"].tolist(),
    }
    (TABLES / "scorecard_summary.json").write_text(json.dumps(summary, indent=1))
    print(sc.to_string(index=False))
    print(summary)
    return summary


if __name__ == "__main__":
    main()
