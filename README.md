# Hospital Operations & Quality Intelligence

[![CI](https://github.com/ECHOPI207/hospital-operations-quality/actions/workflows/ci.yml/badge.svg)](https://github.com/ECHOPI207/hospital-operations-quality/actions/workflows/ci.yml)

Funnel plots, SPC and a bed-demand simulation: which departments truly differ, and what +20% demand costs.

## What it does
Department-level quality surveillance on 100,000 admissions: funnel plots with 95% limits for readmission and mortality, statistical process control over time, and a discrete demand simulation for bed capacity.

## Key results (executed)
- All departments inside 95% funnel limits — no department is an outlier once volume is accounted for.
- Cardiology readmission O/E **1.073** flagged as an alert-level signal, not an outlier verdict.
- Simulation: +20% demand requires **928 beds vs 778** base (+150).

## Reproduce
```bash
pip install -r requirements.txt
python build_report.py    # funnel/SPC figures + simulation
python test_project.py
```

---

**Author:** Mohamed Mostafa Mohamed — Health & Biomedical Informatics
**Portfolio:** https://echopi207.github.io/biomedical-informatics-portfolio/
