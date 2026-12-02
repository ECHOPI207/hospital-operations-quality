# Data dictionary — Operations & Quality Intelligence

Source: P10 cleaned admissions (Kaggle Hospital Operations, 100,000 synthetic
records, Apache 2.0), reused read-only.

## Risk adjustment
| Item | Definition |
|---|---|
| Expected events | sum of patient-level logistic probabilities per department |
| Predictors | age, severity weight (1-4), diagnosis, gender, LOS (sensitivity: without LOS) |
| O/E ratio | observed events / expected events |
| O/E 95% CI | Byar approximation to the Poisson CI on observed |
| Funnel limits | 1 +/- z*sqrt(phi/E), z=1.96 (95%) and 3.09 (99.8%); phi = overdispersion, floored at 1 |
| phi | sum((O-E)^2/E)/(k-1) across departments; <1 means under-dispersion |

## SPC
| Item | Definition |
|---|---|
| p-chart centre | overall event proportion over 23 full months (edge months excluded) |
| Limits | pbar +/- 3*sqrt(pbar(1-pbar)/n_i), per-month n |
| R1 / R2 / R3 / R4 | beyond 3-sigma / 8 same side / 6 trending / 2-of-3 beyond 2-sigma same side |

## Simulation
| Item | Definition |
|---|---|
| lambda | admissions/day in steady-state window (edges +/-30 days excluded) |
| LOS sampling | empirical resample within severity; scenario factor applied, rounded, min 1 |
| beds_p95 | ceil(95th-percentile daily census) — overflow on <5% of days |
| beds_for_85pct_mean | ceil(mean census / 0.85) |
| Intervals | 10th-90th percentiles across 200 seeded replicates |

## Scorecard RAG thresholds (pre-defined)
| Domain | Green | Amber | Red |
|---|---|---|---|
| O/E mortality & readmission | inside 95% funnel | outside 95%, inside 99.8% | outside 99.8% |
| SPC | 0 special-cause months | 1-2 | 3+ |
| Occupancy (modeled) | <=85% | 85-92% | >92% |
| Case-mix index | shown for context, not rated | | |
