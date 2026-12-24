"""Measure what the admissions file actually contains, before reading anything into it.

The analyses here compare departments and track readmission over time. Whether
either can mean anything depends on how the source records were generated, and
this is a synthetic file. This script answers that from the data rather than
from the dataset's description, and writes data_characterisation.json.

It reads only the committed file, so it runs from a clone:
    python characterise_data.py
"""
import json

from p6_common import HERE, load_admissions


def characterise(df):
    age = df.groupby("Department")["Age"].median()
    male = df.groupby("Department")["Gender"].apply(lambda s: (s == "Male").mean() * 100)
    readm = df.groupby("Severity_Level")["readmission"].mean() * 100
    return {
        "rows": int(len(df)),
        "distinct_patients": int(df["Patient_ID"].nunique()),
        "patients_with_more_than_one_admission": int(
            (df["Patient_ID"].value_counts() > 1).sum()),
        "median_age_by_department": {k: float(v) for k, v in age.round(1).items()},
        "median_age_spread_years": float(round(age.max() - age.min(), 1)),
        "pct_male_by_department": {k: float(v) for k, v in male.round(1).items()},
        "pct_male_spread": float(round(male.max() - male.min(), 1)),
        "readmission_pct_by_severity": {k: float(v) for k, v in readm.round(1).items()},
        "severities_with_no_readmission": sorted(readm[readm == 0].index.tolist()),
    }


def main():
    result = characterise(load_admissions())
    (HERE / "data_characterisation.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
