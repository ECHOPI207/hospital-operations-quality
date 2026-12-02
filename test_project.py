"""Offline verification tests for P6 (fixtures + recomputation, no network)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from capacity_simulation import SCENARIOS, estimate_inputs, simulate_one
from p6_common import funnel_limits, load_admissions, oe_ci, overdispersion, pchart_limits
from scorecard import rag_occ, rag_oe, rag_spc
from spc_analysis import apply_rules


def check(cond, msg):
    print(("PASS" if cond else "FAIL"), "-", msg)
    if not cond:
        raise AssertionError(msg)


def main():
    # Funnel limits on a fixture: E=100, z=1.96 -> 1 +/- 0.196
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    check(abs(lo - 0.804) < 1e-9 and abs(hi - 1.196) < 1e-9,
          "funnel limits exact on fixture")
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    check(abs((hi2 - 1) - 2 * (hi - 1)) < 1e-9, "overdispersion widens limits by sqrt(phi)")
    lo, hi = oe_ci(100, 100)
    check(lo < 1.0 < hi, "Byar CI brackets 1.0 when O=E")
    check(abs(overdispersion([100, 100], [100, 100])) < 1e-9, "phi=0 when O=E exactly")

    # p-chart limits on a fixture: pbar=0.1, n=100 -> 0.1 +/- 3*0.03
    lo, hi = pchart_limits(0.1, 100, 3.0)
    check(abs(hi - 0.19) < 1e-9 and abs(lo - 0.01) < 1e-9, "p-chart limits exact on fixture")

    # SPC rules on fixtures
    p = np.array([0.10] * 10 + [0.30])  # last point far beyond limits
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    check("R1" in flags[-1], "R1 fires beyond 3-sigma")
    p = np.array([0.11] * 8)  # 8 above centre
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    check("R2" in flags[-1], "R2 fires on 8 same-side points")
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    check("R3" in flags[-1], "R3 fires on 6-point trend")

    # O/E recomputation from raw data and stored expected counts
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    check((obs == mort["observed"]).all(), "observed mortality recomputes from data")
    check(abs(mort["expected"].sum() - df["mortality"].sum()) < 1.0,
          "expected events sum to observed total (calibration)")
    check(abs(mort.loc["Cardiology", "oe_ratio"]
              - mort.loc["Cardiology", "observed"] / mort.loc["Cardiology", "expected"]) < 0.001,
          "O/E arithmetic recomputes")

    # Simulation seeded reproducibility + Little's law
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    check(np.array_equal(c1, c2), "simulation reproducible under same seed")
    check(abs(c1.mean() - lam * df["los_days"].mean()) / (lam * df["los_days"].mean()) < 0.06,
          "simulated census within 6% of Little's law")
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    check(sim.loc["Demand +20%", "beds_p95"] > sim.loc["Base", "beds_p95"],
          "demand growth needs more beds")
    check(sim.loc["LOS -10% all", "beds_p95"] < sim.loc["Base", "beds_p95"],
          "LOS reduction frees beds")

    # RAG rules
    check(rag_oe(True, True) == "Green" and rag_oe(False, True) == "Amber"
          and rag_oe(False, False) == "Red", "O/E RAG thresholds")
    check(rag_spc(0) == "Green" and rag_spc(2) == "Amber" and rag_spc(3) == "Red",
          "SPC RAG thresholds")
    check(rag_occ(85) == "Green" and rag_occ(90) == "Amber" and rag_occ(95) == "Red",
          "occupancy RAG thresholds")

    s = json.loads((HERE / "summary.json").read_text())
    check(s["scorecard"]["amber_departments"] == ["Cardiology"],
          "only Cardiology amber in scorecard")
    check(s["wait_time"]["triage_gradient_present"] is False,
          "wait-time null finding recorded")
    for f in ["CASE_STUDY.pdf", "REPORT.md", "DATA_DICTIONARY.md", "README.md",
              "figures/funnel_mortality.png", "figures/funnel_readmission.png",
              "figures/pchart_readmission.png", "figures/pchart_mortality.png",
              "figures/simulation_beds.png", "figures/scorecard_heatmap.png",
              "tables/quality_scorecard.csv"]:
        check((HERE / f).exists(), f"deliverable {f} exists")
    print("\nAll P6 tests passed.")


if __name__ == "__main__":
    main()
