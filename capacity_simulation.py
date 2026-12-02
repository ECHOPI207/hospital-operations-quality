"""Capacity simulation: Monte Carlo bed-need under demand and LOS scenarios.

Model (documented assumptions):
- Arrivals: Poisson with daily rate lambda estimated from the steady-state
  window (first/last 30 days of the source excluded as ramp edges).
- Severity mix and LOS: resampled empirically per severity from the data.
- Census: each simulated patient occupies a bed from arrival day for LOS
  days (discharge day excluded), matching the P10 census definition.
- Warm-up: 60 simulated days discarded before measuring census.
- Beds for the 85% occupancy target are reported two ways: beds_mean85
  (mean census / 0.85) and beds_p95 (95th-percentile census, so overflow
  days stay under ~5%). Intervals are the 10th-90th percentiles across
  replicates.
Analytic check: Little's law, mean census = lambda * E[LOS].
"""
import json

import numpy as np
import pandas as pd

from p6_common import SEVERITY_ORDER, TABLES, load_admissions

SEED = 20261202
REPLICATES = 200
DAYS = 365
WARMUP = 60

SCENARIOS = {
    "Base": {"demand": 1.00, "los_all": 1.00, "los_hc": 1.00},
    "Demand +10%": {"demand": 1.10, "los_all": 1.00, "los_hc": 1.00},
    "Demand +20%": {"demand": 1.20, "los_all": 1.00, "los_hc": 1.00},
    "LOS -10% all": {"demand": 1.00, "los_all": 0.90, "los_hc": 1.00},
    "LOS -20% High/Critical": {"demand": 1.00, "los_all": 1.00, "los_hc": 0.80},
    "Demand +20% & LOS -10%": {"demand": 1.20, "los_all": 0.90, "los_hc": 1.00},
}


def estimate_inputs(df):
    days = pd.date_range(df["admission_date"].min(), df["admission_date"].max())
    steady_days = days[30:-30]
    arrivals = df[df["admission_date"].isin(steady_days)]
    lam = len(arrivals) / len(steady_days)
    mix = df["severity"].value_counts(normalize=True).reindex(SEVERITY_ORDER)
    los_by_sev = {s: df.loc[df["severity"] == s, "los_days"].to_numpy()
                  for s in SEVERITY_ORDER}
    return lam, mix.to_numpy(), los_by_sev


def simulate_one(rng, lam, mix, los_by_sev, scen):
    horizon = WARMUP + DAYS
    arrivals = rng.poisson(lam * scen["demand"], size=horizon)
    starts = np.repeat(np.arange(horizon), arrivals)
    sev_idx = rng.choice(4, size=len(starts), p=mix)
    los = np.empty(len(starts), dtype=int)
    for si, sev in enumerate(SEVERITY_ORDER):
        mask = sev_idx == si
        raw = rng.choice(los_by_sev[sev], size=int(mask.sum()))
        factor = scen["los_all"] * (scen["los_hc"] if sev in ("High", "Critical") else 1.0)
        los[mask] = np.maximum(1, np.round(raw * factor).astype(int))
    total_days = horizon + 40
    diff = np.zeros(total_days + 1, dtype=int)
    np.add.at(diff, starts, 1)
    np.add.at(diff, np.minimum(starts + los, total_days), -1)
    census = np.cumsum(diff)[:total_days]
    return census[WARMUP:WARMUP + DAYS]


def main():
    df = load_admissions()
    lam, mix, los_by_sev = estimate_inputs(df)
    e_los = float(df["los_days"].mean())
    little = lam * e_los
    rows = []
    for name, scen in SCENARIOS.items():
        rng = np.random.default_rng(SEED)
        means, p95s, beds85, beds95 = [], [], [], []
        for _ in range(REPLICATES):
            c = simulate_one(rng, lam, mix, los_by_sev, scen)
            means.append(c.mean())
            p95s.append(np.quantile(c, 0.95))
            beds85.append(np.ceil(c.mean() / 0.85))
            beds95.append(np.ceil(np.quantile(c, 0.95)))
        rows.append({
            "scenario": name,
            "mean_census": round(float(np.mean(means)), 1),
            "mean_census_p10": round(float(np.quantile(means, 0.10)), 1),
            "mean_census_p90": round(float(np.quantile(means, 0.90)), 1),
            "p95_census": round(float(np.mean(p95s)), 1),
            "beds_for_85pct_mean": int(np.mean(beds85)),
            "beds_p95": int(np.mean(beds95)),
            "beds_p95_p10": int(np.quantile(beds95, 0.10)),
            "beds_p95_p90": int(np.quantile(beds95, 0.90)),
        })
        print(rows[-1])
    out = pd.DataFrame(rows)
    base_beds = out.loc[out["scenario"] == "Base", "beds_p95"].iloc[0]
    out["extra_beds_vs_base"] = out["beds_p95"] - base_beds
    out.to_csv(TABLES / "simulation_scenarios.csv", index=False)
    summary = {
        "lambda_per_day": round(float(lam), 2),
        "expected_los": round(e_los, 2),
        "littles_law_census": round(float(little), 1),
        "severity_mix": {s: round(float(m), 4) for s, m in zip(SEVERITY_ORDER, mix)},
        "replicates": REPLICATES, "seed": SEED,
        "scenarios": out.to_dict("records"),
    }
    (TABLES / "simulation_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in
                      ["lambda_per_day", "expected_los", "littles_law_census"]}, indent=1))
    return summary


if __name__ == "__main__":
    main()
