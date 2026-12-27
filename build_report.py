"""Build P6 figures, summary.json, report, dictionary and short case-study PDF."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from p6_common import FIGURES, HERE, TABLES, funnel_limits

NAVY, TEAL, GREY, RUST, AMBER = "#14304d", "#1b7f7a", "#5a6b7a", "#b4552d", "#c9a227"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIGURES / name, dpi=200); plt.close(fig)


def funnel(oe, title, name):
    phi = max(float(oe["overdispersion_phi"].iloc[0]), 1.0)
    grid = np.linspace(oe["expected"].min() * 0.7, oe["expected"].max() * 1.15, 200)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for z, style, lab in [(1.96, "-", "95% limits"), (3.09, "--", "99.8% limits")]:
        lo, hi = funnel_limits(grid, z, phi)
        ax.plot(grid, lo, color=RUST, ls=style, lw=1.2)
        ax.plot(grid, hi, color=RUST, ls=style, lw=1.2, label=lab)
    ax.axhline(1.0, color=GREY, lw=1)
    inside = oe["inside_95"]
    ax.scatter(oe.loc[inside, "expected"], oe.loc[inside, "oe_ratio"], color=TEAL,
               s=55, zorder=3, label="Inside 95%")
    ax.scatter(oe.loc[~inside, "expected"], oe.loc[~inside, "oe_ratio"], color=AMBER,
               edgecolor=NAVY, s=80, zorder=3, label="Outside 95% (alert)")
    for _, r in oe.iterrows():
        ax.annotate(r["Department"], (r["expected"], r["oe_ratio"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("expected events (risk-adjusted)"); ax.set_ylabel("O/E ratio")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, name)


def flagged_months(m):
    """Months with a special-cause rule. A blank cell reads back from CSV as NaN."""
    return m[m["special_cause"].fillna("") != ""]


def pchart_fig(m, title, name):
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = range(len(m))
    ax.plot(x, 100 * m["p"], color=TEAL, marker="o", ms=4, label="Monthly rate %")
    ax.axhline(100 * m["pbar"].iloc[0], color=NAVY, lw=1.2,
               label=f"Centre {100 * m['pbar'].iloc[0]:.2f}%")
    ax.plot(x, 100 * m["ucl"], color=RUST, ls="--", lw=1.2, label="3-sigma limits")
    ax.plot(x, 100 * m["lcl"], color=RUST, ls="--", lw=1.2)
    flagged = flagged_months(m)
    if len(flagged):
        ax.scatter(flagged.index, 100 * flagged["p"], color=RUST, s=90, zorder=4,
                   label="Special cause")
        for _, r in flagged.iterrows():
            ax.annotate(r["special_cause"], (r.name, 100 * r["p"]), fontsize=7,
                        xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xticks(list(x)); ax.set_xticklabels(m["month"], rotation=60, fontsize=7)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 0.1))
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, name)


def main():
    risk = json.loads((TABLES / "risk_adjustment_summary.json").read_text())
    spc = json.loads((TABLES / "spc_summary.json").read_text())
    sim = json.loads((TABLES / "simulation_summary.json").read_text())
    wait = json.loads((TABLES / "wait_time_summary.json").read_text())
    card = json.loads((TABLES / "scorecard_summary.json").read_text())
    mort = pd.read_csv(TABLES / "oe_mortality.csv")
    readm = pd.read_csv(TABLES / "oe_readmission.csv")
    simdf = pd.read_csv(TABLES / "simulation_scenarios.csv")
    sc = pd.read_csv(TABLES / "quality_scorecard.csv")
    census = pd.read_csv(TABLES / "census_run_chart.csv", parse_dates=["date"])

    funnel(mort, "Funnel plot — risk-adjusted mortality O/E by department",
           "funnel_mortality.png")
    funnel(readm, "Funnel plot — risk-adjusted readmission O/E by department",
           "funnel_readmission.png")
    pchart_fig(pd.read_csv(TABLES / "pchart_readmission.csv"),
               "p-chart — monthly 30-day readmission", "pchart_readmission.png")
    pchart_fig(pd.read_csv(TABLES / "pchart_mortality.csv"),
               "p-chart — monthly mortality", "pchart_mortality.png")

    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(census["date"], census["census"], color=TEAL, lw=0.9)
    ax.axhline(spc["census"]["median_steady"], color=NAVY, ls="--",
               label=f"Steady-state median {spc['census']['median_steady']:.0f}")
    ax.set_title("Run chart — daily census (all departments)", loc="left", fontweight="bold")
    ax.set_ylabel("patients in beds"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False); save(fig, "census_run_chart.png")

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = range(len(simdf))
    ax.bar(x, simdf["beds_p95"], color=TEAL,
           yerr=[simdf["beds_p95"] - simdf["beds_p95_p10"],
                 simdf["beds_p95_p90"] - simdf["beds_p95"]],
           capsize=3, error_kw={"ecolor": GREY})
    for i, r in simdf.iterrows():
        ax.text(i, r["beds_p95"] + 12, f"{int(r['beds_p95'])}", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(simdf["scenario"], rotation=25,
                                              ha="right", fontsize=8)
    ax.set_title("Beds required (95th-percentile census) by scenario — MC 10-90% interval",
                 loc="left", fontweight="bold")
    ax.set_ylabel("beds"); ax.set_ylim(0, simdf["beds_p95_p90"].max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False); save(fig, "simulation_beds.png")

    # Scorecard heatmap-style figure
    rag_cols = [("rag_mortality", "Mortality\nO/E"), ("rag_readmission", "Readmission\nO/E"),
                ("rag_spc", "SPC"), ("rag_occupancy", "Occupancy")]
    val_cols = {"rag_mortality": "oe_mortality", "rag_readmission": "oe_readmission",
                "rag_spc": "spc_special_cause_months", "rag_occupancy": "mean_occupancy_pct"}
    cmap = {"Green": "#2e8b6e", "Amber": AMBER, "Red": RUST}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for i, (_, r) in enumerate(sc.iterrows()):
        for j, (rc, _) in enumerate(rag_cols):
            ax.add_patch(plt.Rectangle((j, len(sc) - 1 - i), 1, 1,
                                       facecolor=cmap[r[rc]], edgecolor="white"))
            v = r[val_cols[rc]]
            txt = f"{v:.2f}" if rc.startswith("rag_") and "oe" in val_cols[rc] else \
                (f"{int(v)}" if rc == "rag_spc" else f"{v:.1f}%")
            ax.text(j + 0.5, len(sc) - 0.5 - i, txt, ha="center", va="center",
                    fontsize=9, color="white", fontweight="bold")
    ax.set_xlim(0, 4); ax.set_ylim(0, len(sc))
    ax.set_xticks([0.5, 1.5, 2.5, 3.5]); ax.set_xticklabels([c[1] for c in rag_cols])
    ax.set_yticks([len(sc) - 0.5 - i for i in range(len(sc))])
    ax.set_yticklabels(sc["department"])
    ax.set_title("Quality scorecard (RAG thresholds pre-defined)", loc="left",
                 fontweight="bold")
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    save(fig, "scorecard_heatmap.png")

    summary = {"risk_adjustment": risk, "spc": spc, "simulation": sim,
               "wait_time": wait, "scorecard": card}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    sim_rows = simdf.set_index("scenario")
    report = f"""# Operations & Quality Intelligence — report

## Question
Are department outcome differences real or case-mix noise, is the process in
control over time, and how many beds does the hospital need if demand grows
or stays shorten? This project is the quality-improvement layer on top of the
P10 KPI dashboard, using the same 100,000-admission dataset (read-only).

## Risk adjustment (funnel plots)
Logistic models (age, severity, diagnosis, LOS; sensitivity without LOS)
predict mortality ({risk['mortality']['rate_pct']}%, AUC {risk['mortality']['auc_with_los']})
and readmission ({risk['readmission']['rate_pct']}%, AUC {risk['readmission']['auc_with_los']} —
high because severity nearly determines the flag in this synthetic source).
Expected events per department give O/E ratios with Spiegelhalter funnel
limits (95% and 99.8%, overdispersion-adjusted):
- **Mortality:** O/E ranges {risk['mortality']['oe_range'][0]}–{risk['mortality']['oe_range'][1]};
  **all 10 departments inside the 95% limits** (phi = {risk['mortality']['overdispersion_phi']},
  under-dispersed — less variation than Poisson, a synthetic-generator signature).
- **Readmission:** O/E {risk['readmission']['oe_range'][0]}–{risk['readmission']['oe_range'][1]};
  9 of 10 inside 95%; **Cardiology (O/E 1.073) sits just outside 95% and
  inside 99.8%**. Across twenty comparisons about one such crossing is expected
  by chance, so this is noise, not a finding. The no-LOS sensitivity gives the
  same picture.
Honest reading: there is no department-level quality signal to chase in this
data, Cardiology's readmission included. The value delivered is the
method — in a real feed this is exactly how a genuine outlier would surface.

## SPC (p-charts, 23 full months)
Monthly readmission (centre {spc['readmission']['pbar_pct']}%) and mortality
({spc['mortality']['pbar_pct']}%) p-charts show **zero special-cause signals**
under four standard rules (3-sigma, 8-in-a-row, trend of 6, 2-of-3 beyond
2-sigma), hospital-wide and in every department. The process is statistically
stable — again consistent with a stationary synthetic generator. Census run
chart: steady-state median {spc['census']['median_steady']:.0f} patients/day,
95th percentile {spc['census']['p95_steady']:.0f}, max {spc['census']['max_steady']}.

## Capacity simulation (Monte Carlo, {sim['replicates']} replicates, seeded)
Arrivals Poisson (lambda = {sim['lambda_per_day']}/day, steady-state window),
LOS resampled empirically per severity. Little's-law check: lambda x E[LOS]
= {sim['littles_law_census']} vs observed steady census {spc['census']['mean_steady']} —
the simulator reproduces the observed system before scenarios are trusted.
- Base: {int(sim_rows.loc['Base', 'beds_p95'])} beds cover the 95th-percentile census
  ({int(sim_rows.loc['Base', 'beds_for_85pct_mean'])} beds at 85% mean occupancy).
- Demand +10%: {int(sim_rows.loc['Demand +10%', 'beds_p95'])} beds
  (+{int(sim_rows.loc['Demand +10%', 'extra_beds_vs_base'])}); +20%:
  {int(sim_rows.loc['Demand +20%', 'beds_p95'])} beds
  (+{int(sim_rows.loc['Demand +20%', 'extra_beds_vs_base'])}).
- LOS -10% for all: {int(sim_rows.loc['LOS -10% all', 'beds_p95'])} beds
  ({int(sim_rows.loc['LOS -10% all', 'extra_beds_vs_base'])} vs base) — flow
  improvement offsets roughly a 10% demand rise.
- LOS -20% in High/Critical only: {int(sim_rows.loc['LOS -20% High/Critical', 'beds_p95'])} beds
  ({int(sim_rows.loc['LOS -20% High/Critical', 'extra_beds_vs_base'])} vs base) — targeted
  discharge work on complex cases buys almost as much capacity as a blanket
  LOS programme, at a fraction of the change effort.
- Combined +20% demand with -10% LOS: {int(sim_rows.loc['Demand +20% & LOS -10%', 'beds_p95'])} beds.
Intervals (10-90th percentile across replicates) are in
`tables/simulation_scenarios.csv`.

## Wait time and triage
Mean wait {wait['overall_mean_min']} minutes; {wait['pct_over_4h']}% wait over 4 hours.
Triage proxy test: Critical median wait {wait['median_critical']:.0f} min vs Low
{wait['median_low']:.0f} min; Kruskal-Wallis p = {wait['kruskal_p']:.2f}, Spearman
rho = {wait['spearman_rho']}. **No triage gradient exists in this data** —
wait time behaves like a uniform random field. Reported as a data finding:
a real triage system must show Critical << Low, and this metric is the
audit that would catch its absence.

## Scorecard
10 departments x 4 RAG domains (thresholds pre-defined in the dictionary):
**{card['green_cells']} green, {card['amber_cells']} amber (Cardiology readmission),
{card['red_cells']} red.** Case-mix index is nearly identical across departments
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
"""
    (HERE / "REPORT.md").write_text(report)

    dictionary = """# Data dictionary — Operations & Quality Intelligence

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
"""
    (HERE / "DATA_DICTIONARY.md").write_text(dictionary)

    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], textColor=colors.HexColor(NAVY), fontSize=17)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor(NAVY))
    body = ParagraphStyle("b", parent=styles["BodyText"], leading=15)
    doc = SimpleDocTemplate(str(HERE / "CASE_STUDY_SHORT.pdf"), pagesize=A4,
                            leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="Operations & Quality Intelligence — Case Study", author="")
    story = [Paragraph("Hospital Operations & Quality Intelligence", title),
             Paragraph("Biomedical Informatics portfolio — case study", body), Spacer(1, 8),
             Paragraph("Question", h2),
             Paragraph("Are department outcome differences real or case-mix noise, is the "
                       "process in control, and how many beds are needed if demand grows "
                       "or stays shorten?", body),
             Paragraph("Method", h2),
             Paragraph("Risk-adjusted O/E ratios with funnel plots (logistic models on age, "
                       "severity, diagnosis, LOS), monthly SPC p-charts with four "
                       "special-cause rules, a seeded Monte Carlo capacity simulation "
                       "(empirical arrivals and LOS by severity, Little's-law validated), "
                       "wait-time triage audit, and a RAG scorecard with pre-defined "
                       "thresholds. Same 100,000-admission dataset as the KPI dashboard.", body),
             Paragraph("Findings", h2),
             Paragraph(f"Mortality: all 10 departments inside 95% funnel limits "
                       f"(O/E {risk['mortality']['oe_range'][0]}–{risk['mortality']['oe_range'][1]}) — "
                       "no outlier signal, honestly reported. Readmission: Cardiology "
                       "O/E 1.073 is just past 95% and inside 99.8%, which chance "
                       "alone explains across twenty comparisons. SPC: "
                       "zero special-cause months in 23 months — a stable process. "
                       f"Simulation: base need {int(sim_rows.loc['Base', 'beds_p95'])} beds "
                       f"(p95 census); +20% demand needs "
                       f"{int(sim_rows.loc['Demand +20%', 'beds_p95'])}; a 10% LOS cut offsets "
                       "about a 10% demand rise; -20% LOS in High/Critical alone buys "
                       "nearly the same capacity. Wait times show no triage gradient "
                       "(Critical waits as long as Low) — a synthetic-data artifact "
                       "caught by the audit metric.", body)]
    tdata = [["Scenario", "Mean census", "Beds (p95)", "Extra vs base"]]
    for _, r in simdf.iterrows():
        tdata.append([r["scenario"], f"{r['mean_census']:.0f}", f"{int(r['beds_p95'])}",
                      f"{int(r['extra_beds_vs_base']):+d}"])
    tt = Table(tdata, colWidths=[5.5 * cm, 3.5 * cm, 3 * cm, 3 * cm])
    tt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(GREY)),
                            ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story += [Spacer(1, 6), tt, Spacer(1, 10),
              Image(str(FIGURES / "funnel_readmission.png"), width=15 * cm, height=8.5 * cm),
              Image(str(FIGURES / "scorecard_heatmap.png"), width=15 * cm, height=8.9 * cm),
              Paragraph("What this proves", h2),
              Paragraph("Quality-improvement analytics done properly: case-mix adjustment "
                        "before judgement, funnel limits instead of league tables, SPC "
                        "discipline over time, capacity planning with uncertainty "
                        "intervals, and null findings reported as findings.", body),
              Paragraph("Limits", h2),
              Paragraph("Synthetic source data: methods transfer to a real feed, specific "
                        "numbers do not. Modeled bed capacity inherited from the KPI "
                        "dashboard. Not for operational decisions as-is.", body),
              Paragraph("Reproduce", h2),
              Paragraph("python3 risk_adjustment.py → spc_analysis.py → "
                        "capacity_simulation.py → wait_time_analysis.py → scorecard.py → "
                        "build_report.py → test_project.py", body)]
    doc.build(story)
    print("built figures, summary.json, REPORT.md, DATA_DICTIONARY.md, CASE_STUDY_SHORT.pdf")


if __name__ == "__main__":
    main()
