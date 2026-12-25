"""Part 4: pick a subset of samples by project, condition, treatment, sample
type and time from treatment start, then count samples per project and subjects by
response and by sex.

This module has no Streamlit dependency, so the dashboard and the command line
share the same numbers. See part4-data-subset-analysis.md for the design.

Usage:
    python subset.py                       # melanoma, miraclib, PBMC, day 0
    python subset.py --condition carcinoma --time 0 --time 7
        # once any filter is given, filters not given are not applied (all values)
"""

import argparse
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

DB_PATH = Path(__file__).parent / "cell-count.db"

# The filter columns, in display order: name -> (qualified column, table,
# Python type of its values). This is the only place the filter columns are
# named; the SQL is assembled from it, never from user input.
FILTERS: Dict[str, Tuple[str, str, type]] = {
    "project": ("su.project", "subjects", str),
    "condition": ("su.condition", "subjects", str),
    "treatment": ("su.treatment", "subjects", str),
    "sample_type": ("sa.sample_type", "samples", str),
    "time_from_treatment_start": ("sa.time_from_treatment_start", "samples", int),
}

# The assignment's subset: preselected in the dashboard, and the command-line
# default. No project is selected, so every project is included.
DEFAULT_FILTERS: Dict[str, List] = {
    "project": [],
    "condition": ["melanoma"],
    "treatment": ["miraclib"],
    "sample_type": ["PBMC"],
    "time_from_treatment_start": [0],
}

# Stored value -> readable label. None is the NULL response of untreated
# subjects. A value with no label is shown as stored.
LABELS: Dict[str, Dict[Optional[str], str]] = {
    "response": {"yes": "Responder", "no": "Non-responder", None: "Untreated (no response)"},
    "sex": {"F": "Female", "M": "Male"},
}

# A filter selection: name -> selected values. A missing or empty list means
# no filter on that column (all values).
Filters = Dict[str, Sequence]

SUBSET_CTE = """
WITH subset AS (
    SELECT
        sa.sample_id,
        sa.subject_id,
        su.project,
        su.condition,
        su.treatment,
        su.response,
        su.sex,
        sa.sample_type,
        sa.time_from_treatment_start
    FROM samples sa
    JOIN subjects su ON su.subject_id = sa.subject_id
    {where}
)
"""

SAMPLES_QUERY = """
SELECT * FROM subset ORDER BY sample_id
"""

# UNION ALL with GROUP BY has no guaranteed order, so it is fixed here:
# projects alphabetically; Responder, Non-responder, Untreated; Female, Male.
# Percentages are of the subset's distinct subjects; each subject is in
# exactly one project, response group and sex, so each summary adds to 100%.
SUMMARY_QUERY = """
, totals AS (
    SELECT COUNT(DISTINCT subject_id) AS n FROM subset
)
SELECT
    dimension,
    value,
    n_samples,
    n_subjects,
    100.0 * n_subjects / NULLIF(totals.n, 0) AS pct_subjects
FROM (
    SELECT 1 AS dimension_order, 'project' AS dimension,
           project AS value, 0 AS value_order,
           COUNT(*) AS n_samples,
           COUNT(DISTINCT subject_id) AS n_subjects
    FROM subset GROUP BY project
    UNION ALL
    SELECT 2, 'response', response,
           CASE response WHEN 'yes' THEN 1 WHEN 'no' THEN 2 ELSE 3 END,
           COUNT(*), COUNT(DISTINCT subject_id)
    FROM subset GROUP BY response
    UNION ALL
    SELECT 3, 'sex', sex,
           CASE sex WHEN 'F' THEN 1 WHEN 'M' THEN 2 ELSE 3 END,
           COUNT(*), COUNT(DISTINCT subject_id)
    FROM subset GROUP BY sex
) AS s
CROSS JOIN totals
ORDER BY dimension_order, value_order, value
"""


def label(dimension: str, value) -> str:
    """The readable label for a stored value; the value itself if it has none.
    SQL NULL may arrive as None or NaN; both mean NULL."""
    if pd.isna(value):
        value = None
    return LABELS.get(dimension, {}).get(value, value)


def list_filter_options(conn: sqlite3.Connection) -> Dict[str, list]:
    """The distinct values of each filter column, sorted."""
    options = {}
    for name, (qualified, table, _) in FILTERS.items():
        column = qualified.split(".", 1)[1]
        rows = conn.execute(
            f"SELECT DISTINCT {column} FROM {table} ORDER BY {column}"
        ).fetchall()
        options[name] = [row[0] for row in rows]
    return options


def build_subset_cte(filters: Filters) -> Tuple[str, list]:
    """The subset CTE and its parameters: one IN (...) per filter with values
    selected. A blank filter adds no clause. Only the placeholder count depends
    on the selection; the values are always parameters."""
    unknown = set(filters) - set(FILTERS)
    if unknown:
        raise ValueError(f"unknown filter(s) {sorted(unknown)}; expected {list(FILTERS)}")
    clauses, params = [], []
    for name, (qualified, _, cast) in FILTERS.items():
        values = list(filters.get(name) or [])
        if not values:
            continue
        clauses.append(f"{qualified} IN ({', '.join('?' * len(values))})")
        params.extend(cast(v) for v in values)
    where = "WHERE " + "\n      AND ".join(clauses) if clauses else ""
    return SUBSET_CTE.format(where=where), params


def load_samples(conn: sqlite3.Connection, filters: Filters) -> pd.DataFrame:
    """Every sample in the subset, with response and sex as readable labels."""
    cte, params = build_subset_cte(filters)
    df = pd.read_sql_query(cte + SAMPLES_QUERY, conn, params=params)
    for column in LABELS:
        df[column] = [label(column, v) for v in df[column]]
    return df


def load_summary(conn: sqlite3.Connection, filters: Filters) -> pd.DataFrame:
    """Samples per project, subjects by response and by sex, in display order.

    Columns: dimension, value (as stored), label (readable), n_samples,
    n_subjects, pct_subjects."""
    cte, params = build_subset_cte(filters)
    df = pd.read_sql_query(cte + SUMMARY_QUERY, conn, params=params)
    df.insert(
        2, "label", [label(d, v) for d, v in zip(df["dimension"], df["value"])]
    )
    return df


def _subjects(summary: pd.DataFrame, dimension: str, value: str) -> int:
    """n_subjects for one stored value of one dimension (0 if absent)."""
    rows = summary[(summary["dimension"] == dimension) & (summary["value"] == value)]
    return int(rows["n_subjects"].sum())


def response_rate(summary: pd.DataFrame) -> Optional[float]:
    """Responders as a percentage of treated subjects (responders plus
    non-responders). Untreated subjects have no response, so they are left
    out. None if the subset has no treated subjects."""
    responders = _subjects(summary, "response", "yes")
    treated = responders + _subjects(summary, "response", "no")
    return 100.0 * responders / treated if treated else None


def sex_ratio(summary: pd.DataFrame) -> Optional[float]:
    """Males per female. None if the subset has no females."""
    females = _subjects(summary, "sex", "F")
    return _subjects(summary, "sex", "M") / females if females else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=(
            "With no filter options, the assignment's subset is used (all projects, "
            "melanoma, miraclib, PBMC, day 0). Once any filter is given, filters not given "
            "are not applied. Each option can be repeated."
        ),
    )
    parser.add_argument("--project", action="append")
    parser.add_argument("--condition", action="append")
    parser.add_argument("--treatment", action="append")
    parser.add_argument("--sample-type", action="append", dest="sample_type")
    parser.add_argument(
        "--time", action="append", type=int, dest="time_from_treatment_start",
        help="days from treatment start",
    )
    args = vars(parser.parse_args())
    given = {name: args[name] for name in FILTERS if args[name]}
    filters = given if given else DEFAULT_FILTERS

    if not DB_PATH.exists():
        raise SystemExit(
            f"error: database not found at {DB_PATH}; run `make pipeline` first"
        )
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        samples = load_samples(conn, filters)
        summary = load_summary(conn, filters)
    finally:
        conn.close()

    described = ", ".join(
        f"{name} = {', '.join(map(str, filters[name]))}" if filters.get(name) else f"{name} = all"
        for name in FILTERS
    )
    print(f"Subset: {described}")
    print(f"  {len(samples):,} samples from {samples['subject_id'].nunique():,} subjects")
    if samples.empty:
        return

    titles = {"project": "Samples per project", "response": "Subjects by response",
              "sex": "Subjects by sex"}
    for dimension, title in titles.items():
        table = summary.loc[
            summary["dimension"] == dimension,
            ["label", "n_samples", "n_subjects", "pct_subjects"],
        ]
        print(f"\n== {title}")
        print(table.to_string(index=False, float_format="%.1f"))

    rate, ratio = response_rate(summary), sex_ratio(summary)
    print()
    print("Response rate (treated subjects): " + (f"{rate:.1f}%" if rate is not None else "—"))
    print("Male-to-female ratio: " + (f"{ratio:.2f} : 1" if ratio is not None else "—"))


if __name__ == "__main__":
    main()
