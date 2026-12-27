# Operations & Quality Intelligence — report

## Question
Are department outcome differences real or case-mix noise, is the process in
control over time, and how many beds does the hospital need if demand grows
or stays shorten? This project is the quality-improvement layer on top of the
P10 KPI dashboard, using the same 100,000-admission dataset (read-only).

## Risk adjustment (funnel plots)
Logistic models (age, severity, diagnosis, LOS; sensitivity without LOS)
predict mortality (2.43%, AUC 0.574)
and readmission (7.48%, AUC 0.905 —
high because severity nearly determines the flag in this synthetic source).
Expected events per department give O/E ratios with Spiegelhalter funnel
limits (95% and 99.8%, overdispersion-adjusted):
- **Mortality:** O/E ranges 0.891–1.101;
  **all 10 departments inside the 95% limits** (phi = 0.763,
  under-dispersed — less variation than Poisson, a synthetic-generator signature).
- **Readmission:** O/E 0.953–1.073;
  9 of 10 inside 95%; **Cardiology (O/E 1.073) sits just outside 95% and
  inside 99.8%**. Across twenty comparisons about one such crossing is expected
  by chance, so this is noise, not a finding. The no-LOS sensitivity gives the
  same picture.
Honest reading: there is no department-level quality signal to chase in this
data, Cardiology's readmission included. The value delivered is the
method — in a real feed this is exactly how a genuine outlier would surface.

## SPC (p-charts, 23 full months)
Monthly readmission (centre 7.48%) and mortality
(2.43%) p-charts show **zero special-cause signals**
under four standard rules (3-sigma, 8-in-a-row, trend of 6, 2-of-3 beyond
2-sigma), hospital-wide and in every department. The process is statistically
stable — again consistent with a stationary synthetic generator. Census run
chart: steady-state median 735 patients/day,
95th percentile 773, max 805.

## Capacity simulation (Monte Carlo, 200 replicates, seeded)
Arrivals Poisson (lambda = 137.08/day, steady-state window),
LOS resampled empirically per severity. Little's-law check: lambda x E[LOS]
= 734.4 vs observed steady census 734.6 —
the simulator reproduces the observed system before scenarios are trusted.
- Base: 778 beds cover the 95th-percentile census
  (864 beds at 85% mean occupancy).
- Demand +10%: 852 beds
  (+74); +20%:
  928 beds
  (+150).
- LOS -10% for all: 711 beds
  (-67 vs base) — flow
  improvement offsets roughly a 10% demand rise.
- LOS -20% in High/Critical only: 693 beds
  (-85 vs base) — targeted
  discharge work on complex cases buys almost as much capacity as a blanket
  LOS programme, at a fraction of the change effort.
- Combined +20% demand with -10% LOS: 848 beds.
Intervals (10-90th percentile across replicates) are in
`tables/simulation_scenarios.csv`.

## Wait time and triage
Mean wait 152.0 minutes; 20.2% wait over 4 hours.
Triage proxy test: Critical median wait 152 min vs Low
152 min; Kruskal-Wallis p = 0.77, Spearman
rho = -0.001. **No triage gradient exists in this data** —
wait time behaves like a uniform random field. Reported as a data finding:
a real triage system must show Critical << Low, and this metric is the
audit that would catch its absence.

## Scorecard
10 departments x 4 RAG domains (thresholds pre-defined in the dictionary):
**39 green, 1 amber (Cardiology readmission),
0 red.** Case-mix index is nearly identical across departments
(1.88-1.92), which is why risk adjustment barely moves the rankings here.

## Limits
Synthetic source data (Apache 2.0): stationary generator, uniform waits,
severity-driven readmission flag, under-dispersed department variation.
Methods transfer directly to a real feed; the specific numbers do not.
Occupancy uses P10's modeled capacity. Not for operational decisions as-is.

## Reproduce
```bash
python3 risk_adjustment.py && python3 spc_analysis.py
python3 capacity_simulation.py && python3 wait_time_analysis.py
python3 scorecard.py && python3 build_report.py && python3 test_project.py
```
