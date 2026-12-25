"""Part 3: compare cell population relative frequencies between responders and
non-responders (melanoma, miraclib, PBMC samples).

This module has no Streamlit dependency, so the dashboard and the command line
share the same numbers. See part3-stat-analysis.md for the design.

Usage:
    python analysis.py       # or: make analysis
"""

import sqlite3
from pathlib import Path
from typing import Dict, List

import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

DB_PATH = Path(__file__).parent / "cell-count.db"

ALPHA = 0.05

# The cohort from the assignment. Passed to the query as parameters so other
# cohorts can be analyzed with the same code.
COHORT = {"condition": "melanoma", "treatment": "miraclib", "sample_type": "PBMC"}

# The percentage is computed in a CTE before the cohort filter, so each
# sample's total always covers every population it has.
COHORT_QUERY = """
WITH frequencies AS (
    SELECT
        sample_id,
        population,
        100.0 * count
            / NULLIF(SUM(count) OVER (PARTITION BY sample_id), 0) AS percentage
    FROM cell_counts
)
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

# Observation units: what one data point in a test is. Key -> label.
# subject_mean is the primary analysis: one value per subject, so the three
# samples from one person aren't counted as independent observations.
UNITS: Dict[str, str] = {
    "subject_mean": "Per-subject mean (days 0, 7, 14)",
    "sample": "All samples, pooled",
    "day_0": "Day 0 only",
    "day_7": "Day 7 only",
    "day_14": "Day 14 only",
}
TIMEPOINT_UNITS = {"day_0": 0, "day_7": 7, "day_14": 14}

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


def load_cohort(
    conn: sqlite3.Connection,
    condition: str = COHORT["condition"],
    treatment: str = COHORT["treatment"],
    sample_type: str = COHORT["sample_type"],
) -> pd.DataFrame:
    """One row per (sample, population) in the cohort."""
    return pd.read_sql_query(
        COHORT_QUERY, conn, params=(condition, treatment, sample_type)
    )


def aggregate(cohort: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Reduce the cohort to one row per (observation, population) for a unit.

    Returns columns: observation_id, response, population, percentage.
    Samples whose percentage is NULL (all counts zero) are dropped.
    """
    df = cohort.dropna(subset=["percentage"])
    if unit == "subject_mean":
        out = df.groupby(["subject_id", "response", "population"], as_index=False)[
            "percentage"
        ].mean()
        out = out.rename(columns={"subject_id": "observation_id"})
    elif unit == "sample":
        out = df.rename(columns={"sample_id": "observation_id"})
    elif unit in TIMEPOINT_UNITS:
        out = df[df["time_from_treatment_start"] == TIMEPOINT_UNITS[unit]]
        out = out.rename(columns={"sample_id": "observation_id"})
    else:
        raise ValueError(f"unknown unit {unit!r}; expected one of {list(UNITS)}")
    return out[["observation_id", "response", "population", "percentage"]].reset_index(
        drop=True
    )


def compare_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Two-sided Mann-Whitney U test per population, responders vs non-responders.

    Takes the output of aggregate(). Returns one row per population with raw
    p-values; q-values are added by add_q_values() so the caller decides the
    family of tests they are corrected over.

    effect_size is the rank-biserial correlation, 2U/(n1*n2) - 1, with U for
    responders: positive means responders tend to be higher.
    """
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
    """Add Benjamini-Hochberg q-values over every row of results, and the
    significance flags (raw p and FDR-corrected)."""
    out = results.copy()
    out["q_value"] = (
        false_discovery_control(out["p_value"], method="bh") if len(out) else []
    )
    out["significant"] = out["p_value"] < ALPHA
    out["fdr_significant"] = out["q_value"] < ALPHA
    return out


def analyze(cohort: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Test every population for one unit, sorted by p-value.

    For a single timepoint, the BH correction runs over all timepoints'
    tests together (3 days x populations), since those are one family of
    comparisons. Otherwise it runs over the populations alone.
    """
    if unit in TIMEPOINT_UNITS:
        per_day = []
        for day_unit in TIMEPOINT_UNITS:
            res = compare_groups(aggregate(cohort, day_unit))
            res["unit"] = day_unit
            per_day.append(res)
        results = add_q_values(pd.concat(per_day, ignore_index=True))
        results = results[results["unit"] == unit].drop(columns="unit")
    else:
        results = add_q_values(compare_groups(aggregate(cohort, unit)))
    results = results[RESULT_COLUMNS]
    return results.sort_values("p_value", ignore_index=True)


def main() -> None:
    if not DB_PATH.exists():
        raise SystemExit(
            f"error: database not found at {DB_PATH}; run `make pipeline` first"
        )
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        cohort = load_cohort(conn)
    finally:
        conn.close()

    subjects = cohort.groupby("response")["subject_id"].nunique()
    samples = cohort.groupby("response")["sample_id"].nunique()
    print(
        f"Cohort: {COHORT['condition']}, {COHORT['treatment']}, "
        f"{COHORT['sample_type']} samples"
    )
    print(
        f"  responders: {subjects.get('yes', 0)} subjects, {samples.get('yes', 0)} samples"
    )
    print(
        f"  non-responders: {subjects.get('no', 0)} subjects, {samples.get('no', 0)} samples"
    )

    with pd.option_context(
        "display.width", 200, "display.max_columns", None, "display.precision", 4
    ):
        for unit, label in UNITS.items():
            print(f"\n== {label}")
            print(analyze(cohort, unit).to_string(index=False))


if __name__ == "__main__":
    main()
