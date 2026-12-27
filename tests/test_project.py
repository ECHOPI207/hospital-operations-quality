"""Offline verification tests for P6 (fixtures + recomputation, no network)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from capacity_simulation import SCENARIOS, estimate_inputs, simulate_one
from p6_common import funnel_limits, load_admissions, oe_ci, overdispersion, pchart_limits
from scorecard import rag_occ, rag_oe, rag_spc
from spc_analysis import apply_rules

# Converted to pytest: one test per original check() assertion.

def test_01_funnel_limits_exact_on_fixture():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    assert (abs(lo - 0.804) < 1e-9 and abs(hi - 1.196) < 1e-9), "funnel limits exact on fixture"

def test_02_overdispersion_widens_limits_by_sqrt_phi():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    assert (abs((hi2 - 1) - 2 * (hi - 1)) < 1e-9), "overdispersion widens limits by sqrt(phi)"

def test_03_byar_ci_brackets_1_0_when_o_e():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    assert (lo < 1.0 < hi), "Byar CI brackets 1.0 when O=E"

def test_04_phi_0_when_o_e_exactly():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    assert (abs(overdispersion([100, 100], [100, 100])) < 1e-9), "phi=0 when O=E exactly"

def test_05_p_chart_limits_exact_on_fixture():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    assert (abs(hi - 0.19) < 1e-9 and abs(lo - 0.01) < 1e-9), "p-chart limits exact on fixture"

def test_06_r1_fires_beyond_3_sigma():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    assert ("R1" in flags[-1]), "R1 fires beyond 3-sigma"

def test_07_r2_fires_on_8_same_side_points():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    assert ("R2" in flags[-1]), "R2 fires on 8 same-side points"

def test_08_r3_fires_on_6_point_trend():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    assert ("R3" in flags[-1]), "R3 fires on 6-point trend"

def test_09_observed_mortality_recomputes_from_data():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    assert ((obs == mort["observed"]).all()), "observed mortality recomputes from data"

def test_10_expected_events_sum_to_observed_total_calibration():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    assert (abs(mort["expected"].sum() - df["mortality"].sum()) < 1.0), "expected events sum to observed total (calibration)"

def test_11_o_e_arithmetic_recomputes():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    assert (abs(mort.loc["Cardiology", "oe_ratio"] - mort.loc["Cardiology", "observed"] / mort.loc["Cardiology", "expected"]) < 0.001), "O/E arithmetic recomputes"

def test_12_simulation_reproducible_under_same_seed():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    assert (np.array_equal(c1, c2)), "simulation reproducible under same seed"

def test_13_simulated_census_within_6_of_little_s_law():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    assert (abs(c1.mean() - lam * df["los_days"].mean()) / (lam * df["los_days"].mean()) < 0.06), "simulated census within 6% of Little's law"

def test_14_demand_growth_needs_more_beds():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    assert (sim.loc["Demand +20%", "beds_p95"] > sim.loc["Base", "beds_p95"]), "demand growth needs more beds"

def test_15_los_reduction_frees_beds():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    assert (sim.loc["LOS -10% all", "beds_p95"] < sim.loc["Base", "beds_p95"]), "LOS reduction frees beds"

def test_16_o_e_rag_thresholds():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    assert (rag_oe(True, True) == "Green" and rag_oe(False, True) == "Amber" and rag_oe(False, False) == "Red"), "O/E RAG thresholds"

def test_17_spc_rag_thresholds():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    assert (rag_spc(0) == "Green" and rag_spc(2) == "Amber" and rag_spc(3) == "Red"), "SPC RAG thresholds"

def test_18_occupancy_rag_thresholds():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    assert (rag_occ(85) == "Green" and rag_occ(90) == "Amber" and rag_occ(95) == "Red"), "occupancy RAG thresholds"

def test_19_only_cardiology_amber_in_scorecard():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    s = json.loads((HERE / "summary.json").read_text())
    assert (s["scorecard"]["amber_departments"] == ["Cardiology"]), "only Cardiology amber in scorecard"

def test_20_wait_time_null_finding_recorded():
    lo, hi = funnel_limits(100, 1.96, phi=1.0)
    lo2, hi2 = funnel_limits(100, 1.96, phi=4.0)
    lo, hi = oe_ci(100, 100)
    lo, hi = pchart_limits(0.1, 100, 3.0)
    p = np.array([0.10] * 10 + [0.30])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 1000))
    p = np.array([0.11] * 8)
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 10000))
    p = np.array([0.10, 0.101, 0.102, 0.103, 0.104, 0.105])
    flags, *_ = apply_rules(p, 0.10, np.full(len(p), 100000))
    df = load_admissions()
    mort = pd.read_csv(HERE / "tables/oe_mortality.csv").set_index("Department")
    obs = df.groupby("Department")["mortality"].sum()
    lam, mix, los_by_sev = estimate_inputs(df)
    c1 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    c2 = simulate_one(np.random.default_rng(7), lam, mix, los_by_sev, SCENARIOS["Base"])
    sim = pd.read_csv(HERE / "tables/simulation_scenarios.csv").set_index("scenario")
    s = json.loads((HERE / "summary.json").read_text())
    assert (s["wait_time"]["triage_gradient_present"] is False), "wait-time null finding recorded"


# --- what the source file can and cannot support --------------------------
# The analyses here compare departments and track readmission. These tests
# record what the data actually contains, so the README's caveats cannot drift
# away from it, and so a real dataset dropped in later fails loudly instead of
# inheriting the caveats.

def test_no_patient_is_admitted_twice():
    import json as _json
    from pathlib import Path as _Path
    root = _Path(__file__).resolve().parents[1]
    c = _json.loads((root / "data_characterisation.json").read_text())
    assert c["distinct_patients"] == c["rows"], (
        "every row is a different patient, so nothing in this file is a readmission "
        "in the sense the measure means")
    assert c["patients_with_more_than_one_admission"] == 0


def test_departments_are_one_population():
    import json as _json
    from pathlib import Path as _Path
    root = _Path(__file__).resolve().parents[1]
    c = _json.loads((root / "data_characterisation.json").read_text())
    assert c["median_age_spread_years"] <= 2, (
        "median age spans %s years across the departments, Paediatrics included, so "
        "there is no case-mix difference for a funnel plot to find"
        % c["median_age_spread_years"])
    assert c["pct_male_spread"] <= 3, (
        "the male share spans %s points, Gynaecology included"
        % c["pct_male_spread"])


def test_readmission_is_a_function_of_severity():
    import json as _json
    from pathlib import Path as _Path
    root = _Path(__file__).resolve().parents[1]
    c = _json.loads((root / "data_characterisation.json").read_text())
    assert set(c["severities_with_no_readmission"]) == {"Low", "Medium"}, (
        "readmission is 0% for Low and Medium by construction")


def test_readme_states_what_the_data_is():
    from pathlib import Path as _Path
    text = (_Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "What this data is" in text
    assert "not a bed recommendation" in text, (
        "the simulation result is given as a model demonstration")


def test_p_charts_flag_only_months_with_a_rule():
    from build_report import flagged_months
    for outcome in ("readmission", "mortality"):
        m = pd.read_csv(HERE / "tables" / f"pchart_{outcome}.csv")
        assert len(m) == 23 and flagged_months(m).empty, outcome
    m["special_cause"] = m["special_cause"].astype(object)
    m.loc[3, "special_cause"] = "R1"
    assert flagged_months(m).index.tolist() == [3]
