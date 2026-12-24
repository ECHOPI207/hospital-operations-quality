# Hospital Operations & Quality Intelligence

[![CI](https://github.com/ECHOPI207/hospital-operations-quality/actions/workflows/ci.yml/badge.svg)](https://github.com/ECHOPI207/hospital-operations-quality/actions/workflows/ci.yml)

Funnel plots, SPC and a bed-demand simulation, built correctly on data that has nothing for them to find — and that is said here rather than written up as a hospital finding.

## What it does
Department-level quality surveillance on 100,000 admissions: funnel plots with 95% limits for readmission and mortality, statistical process control over time, and a discrete demand simulation for bed capacity.

## What this data is
The 100,000 admissions are synthetic, and `characterise_data.py` measures what that means here. It runs from a clone.

- **No patient is ever admitted twice.** 100,000 rows, 100,000 distinct Patient_IDs — and the file still carries a readmission flag.
- **Readmission is a function of severity alone:** 0.0% for Low and Medium, 30.2% for High, 28.7% for Critical. Not a process, a lookup.
- **The departments are one population.** Median age spans 1.0 year across all ten, Paediatrics included, at 48. The male share spans 1.2 points, Gynaecology included, at 50.8%.

So there is no between-department difference in this file to detect. That is worth being plain about, because the analyses below are built to detect exactly that.

## Key results (executed)
- All departments sit inside the 95% funnel limits. With the departments drawn from one population, that is what the generator guarantees, not a quality finding — the figures show the funnel method working, not that this hospital's departments are alike.
- Cardiology readmission O/E **1.073** is the largest departure, and it is noise: one 95% crossing would be expected by chance across twenty comparisons, and readmission here is fixed by severity.
- Simulation: +20% demand needs **928 beds against 778** at base, +150. That is a queueing result conditional on this file's arrival rate and length-of-stay distribution. It shows the model runs and is reproducible under seed; it is not a bed recommendation for any hospital.

## Reproduce
```bash
pip install -r requirements.txt
python build_report.py    # funnel/SPC figures + simulation
python test_project.py
```

---

**Author:** Mohamed Mostafa Mohamed — Health & Biomedical Informatics
**Portfolio:** https://echopi207.github.io/biomedical-informatics-portfolio/
