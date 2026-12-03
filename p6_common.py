"""Shared data loading and statistical helpers for P6.

Data are reused read-only from the P10 project (Kaggle Hospital Operations,
100,000 synthetic admissions, Apache 2.0).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
P10_CLEAN = HERE / "data"
if not (P10_CLEAN / "admissions_clean.csv.gz").exists():  # fallback: sibling checkout
    P10_CLEAN = HERE.parent / "p10-hospital-kpi-dashboard" / "data" / "clean"
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]


def load_admissions():
    df = pd.read_csv(P10_CLEAN / "admissions_clean.csv.gz",
                     parse_dates=["admission_date", "discharge_date"])
    df["mortality"] = (df["Outcome"] == "Deceased").astype(int)
    df["readmission"] = df["Readmission_Flag"].astype(int)
    df["severity"] = pd.Categorical(df["Severity_Level"], categories=SEVERITY_ORDER,
                                    ordered=True)
    return df


def load_census():
    return pd.read_csv(P10_CLEAN / "daily_census.csv", parse_dates=["date"])


def funnel_limits(expected, z, phi=1.0):
    """Spiegelhalter funnel limits for an O/E ratio at expected count E.

    Limits are 1 +/- z * sqrt(phi / E); phi is the overdispersion factor
    (1 = pure Poisson variation).
    """
    e = np.asarray(expected, dtype=float)
    half = z * np.sqrt(phi / e)
    return 1 - half, 1 + half


def oe_ci(observed, expected):
    """95% CI for O/E using Byar's approximation to the Poisson CI on O."""
    o = float(observed)
    if o == 0:
        lo, hi = 0.0, 3.689
    else:
        lo = o * (1 - 1 / (9 * o) - 1.96 / (3 * np.sqrt(o))) ** 3
        hi = (o + 1) * (1 - 1 / (9 * (o + 1)) + 1.96 / (3 * np.sqrt(o + 1))) ** 3
    return lo / expected, hi / expected


def overdispersion(observed, expected):
    """Pearson dispersion phi = sum((O-E)^2/E) / (k-1) across k units."""
    o = np.asarray(observed, dtype=float)
    e = np.asarray(expected, dtype=float)
    return float(np.sum((o - e) ** 2 / e) / (len(o) - 1))


def pchart_limits(pbar, n, k=3.0):
    """Binomial p-chart limits for subgroup sizes n."""
    se = np.sqrt(pbar * (1 - pbar) / np.asarray(n, dtype=float))
    return np.maximum(0, pbar - k * se), np.minimum(1, pbar + k * se)
