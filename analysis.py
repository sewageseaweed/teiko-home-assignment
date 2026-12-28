"""Part 3: responders vs non-responders, per cell population.

Usage:
    python analysis.py                                    # melanoma, miraclib
    python analysis.py --condition carcinoma --treatment phauximab
"""

import argparse
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from frequencies import FREQUENCIES_CTE

DB_PATH = Path(__file__).parent / "cell-count.db"

ALPHA = 0.05

# The cohort from the assignment: the command-line default. The dashboard
# lets the user choose the condition, treatment and sample type instead.
COHORT = {"condition": "melanoma", "treatment": "miraclib", "sample_type": "PBMC"}

# The (condition, treatment, sample type) combinations that can be compared:
# those with both responders and non-responders. This leaves out untreated
# subjects (healthy, treatment 'none'), whose response is NULL.
COMPARABLE_COHORTS_QUERY = """
SELECT su.condition, su.treatment, sa.sample_type
FROM subjects su
JOIN samples sa ON sa.subject_id = su.subject_id
GROUP BY su.condition, su.treatment, sa.sample_type
HAVING SUM(su.response = 'yes') > 0
   AND SUM(su.response = 'no')  > 0
ORDER BY su.condition, su.treatment, sa.sample_type
"""

# Relative frequency comes from FREQUENCIES_CTE, the definition the Part 2
# table uses, so the two tabs can't drift apart. The cohort filter runs on the
# CTE's output, so each sample's total always covers every population it has.
COHORT_QUERY = FREQUENCIES_CTE + """
SELECT
    sa.sample_id,
    sa.subject_id,
    sa.time_from_treatment_start,
    su.response,
    f.population,
    f.percentage
FROM frequencies f
JOIN samples  sa ON sa.sample_id  = f.sample_id
JOIN subjects su ON su.subject_id = sa.subject_id
WHERE su.condition   = ?
  AND su.treatment   = ?
  AND sa.sample_type = ?
ORDER BY sa.sample_id, f.population
"""

# Observation units: what one data point in a test is. subject_mean is the
# primary analysis: one value per subject, so the samples from one person
# aren't counted as independent observations. "sample" pools every sample, and
# "day_<n>" keeps only the samples taken n days from treatment start. The days
# come from the cohort (see units), not a fixed list.
DAY_UNIT = re.compile(r"day_(\d+)")

# Treatment start. Not an assumption about the data: time_from_treatment_start
# is measured from it, so day 0 is the pre-treatment baseline by definition.
BASELINE_DAY = 0

RESULT_COLUMNS = [
    "population",
    "n_responders",
    "n_non_responders",
    "median_responders",
    "median_non_responders",
    "median_diff",
    "effect_size",
    "p_value",
    "q_value",
    "significant",
    "fdr_significant",
]


def list_comparable_cohorts(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(COMPARABLE_COHORTS_QUERY, conn)


def load_cohort(
    conn: sqlite3.Connection,
    condition: str = COHORT["condition"],
    treatment: str = COHORT["treatment"],
    sample_type: str = COHORT["sample_type"],
) -> pd.DataFrame:
    return pd.read_sql_query(
        COHORT_QUERY, conn, params=(condition, treatment, sample_type)
    )


def day_unit(day: int) -> str:
    return f"day_{day}"


def unit_day(unit: str) -> Optional[int]:
    """The day of a single-day unit ("day_7" -> 7); None for any other unit."""
    match = DAY_UNIT.fullmatch(unit)
    return int(match.group(1)) if match else None


def timepoints(cohort: pd.DataFrame) -> List[int]:
    return sorted(int(d) for d in cohort["time_from_treatment_start"].unique())


def format_days(days: List[int]) -> str:
    """[0] -> "day 0"; [0, 7, 14] -> "days 0, 7, 14"."""
    return ("day " if len(days) == 1 else "days ") + ", ".join(map(str, days))


def units(cohort: pd.DataFrame) -> Dict[str, str]:
    """The observation units for this cohort, key -> label, in display order:
    one single-day unit per timepoint present in the cohort."""
    days = timepoints(cohort)
    mean_label = f"Per-subject mean ({format_days(days)})" if days else "Per-subject mean"
    out = {"subject_mean": mean_label, "sample": "All samples, pooled"}
    out.update({day_unit(d): f"Day {d} only" for d in days})
    return out


def aggregate(cohort: pd.DataFrame, unit: str) -> pd.DataFrame:
    """One row per (observation, population); all-zero samples are dropped."""
    df = cohort.dropna(subset=["percentage"])
    if unit == "subject_mean":
        out = df.groupby(["subject_id", "response", "population"], as_index=False)[
            "percentage"
        ].mean()
        out = out.rename(columns={"subject_id": "observation_id"})
    elif unit == "sample":
        out = df.rename(columns={"sample_id": "observation_id"})
    elif unit_day(unit) is not None:
        out = df[df["time_from_treatment_start"] == unit_day(unit)]
        out = out.rename(columns={"sample_id": "observation_id"})
    else:
        raise ValueError(
            f"unknown unit {unit!r}; expected 'subject_mean', 'sample' or 'day_<n>'"
        )
    return out[["observation_id", "response", "population", "percentage"]].reset_index(
        drop=True
    )


def compare_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Mann-Whitney U per population. effect_size is rank-biserial; positive = responders higher."""
    rows: List[dict] = []
    for population, group in df.groupby("population", sort=True):
        yes = group.loc[group["response"] == "yes", "percentage"]
        no = group.loc[group["response"] == "no", "percentage"]
        if yes.empty or no.empty:
            continue
        u, p = mannwhitneyu(yes, no, alternative="two-sided")
        rows.append(
            {
                "population": population,
                "n_responders": len(yes),
                "n_non_responders": len(no),
                "median_responders": yes.median(),
                "median_non_responders": no.median(),
                "median_diff": yes.median() - no.median(),
                "effect_size": 2 * u / (len(yes) * len(no)) - 1,
                "p_value": p,
            }
        )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS[:8])


def add_q_values(results: pd.DataFrame) -> pd.DataFrame:
    out = results.copy()
    out["q_value"] = (
        false_discovery_control(out["p_value"], method="bh") if len(out) else []
    )
    out["significant"] = out["p_value"] < ALPHA
    out["fdr_significant"] = out["q_value"] < ALPHA
    return out


def analyze(cohort: pd.DataFrame, unit: str) -> pd.DataFrame:
    """For a single day, BH corrects across all days x populations, not that day alone.

    "All days" means every timepoint in the cohort, plus the requested day.
    """
    day = unit_day(unit)
    if day is not None:
        per_day = []
        for d in sorted(set(timepoints(cohort)) | {day}):
            res = compare_groups(aggregate(cohort, day_unit(d)))
            res["unit"] = day_unit(d)
            per_day.append(res)
        # A day with no comparable populations adds no tests to the family.
        tested = [res for res in per_day if not res.empty]
        combined = pd.concat(tested, ignore_index=True) if tested else per_day[0]
        results = add_q_values(combined)
        results = results[results["unit"] == unit].drop(columns="unit")
    else:
        results = add_q_values(compare_groups(aggregate(cohort, unit)))
    results = results[RESULT_COLUMNS]
    return results.sort_values("p_value", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--condition", default=COHORT["condition"])
    parser.add_argument("--treatment", default=COHORT["treatment"])
    parser.add_argument("--sample-type", default=COHORT["sample_type"])
    args = parser.parse_args()

    if not DB_PATH.exists():
        raise SystemExit(
            f"error: database not found at {DB_PATH}; run `make pipeline` first"
        )
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        cohort = load_cohort(conn, args.condition, args.treatment, args.sample_type)
    finally:
        conn.close()

    if not {"yes", "no"} <= set(cohort["response"].dropna()):
        raise SystemExit(
            f"error: {args.condition} / {args.treatment} has no {args.sample_type} "
            "samples from both responders and non-responders"
        )
    subjects = cohort.groupby("response")["subject_id"].nunique()
    samples = cohort.groupby("response")["sample_id"].nunique()
    print(f"Cohort: {args.condition}, {args.treatment}, {args.sample_type} samples")
    print(
        f"  responders: {subjects.get('yes', 0)} subjects, {samples.get('yes', 0)} samples"
    )
    print(
        f"  non-responders: {subjects.get('no', 0)} subjects, {samples.get('no', 0)} samples"
    )

    with pd.option_context(
        "display.width", 200, "display.max_columns", None, "display.precision", 4
    ):
        for unit, label in units(cohort).items():
            print(f"\n== {label}")
            print(analyze(cohort, unit).to_string(index=False))


if __name__ == "__main__":
    main()
