"""Relative frequency of each cell population in each sample: the one
definition shared by the Part 2 table and the Part 3 statistics.

A population's relative frequency is its count as a percentage of the
sample's total count, summed over every population the sample has. Both
tabs build their queries on FREQUENCIES_CTE, so a change to the definition
reaches both, and the two can't disagree.

No Streamlit dependency, so it can be imported by app.py, analysis.py and
scripts alike.
"""

import sqlite3

import pandas as pd

# One row per (sample, population). The total is a window over each sample,
# so the denominator is always every population the sample has; populations
# come from the data, not a hardcoded list. 100.0 forces floating-point
# division, and NULLIF avoids dividing by zero for a sample whose counts are
# all zero (its percentage is NULL).
#
# Queries filter the CTE's output, never cell_counts inside it: the window is
# computed first, so filtering rows can't shrink a sample's total.
FREQUENCIES_CTE = """
WITH frequencies AS (
    SELECT
        sample_id,
        population,
        count,
        SUM(count) OVER (PARTITION BY sample_id) AS total_count,
        100.0 * count
            / NULLIF(SUM(count) OVER (PARTITION BY sample_id), 0) AS percentage
    FROM cell_counts
)
"""

# Part 2: every sample, with its total and each population's percentage.
FREQUENCY_QUERY = (
    FREQUENCIES_CTE
    + """
SELECT
    sample_id AS sample,
    total_count,
    population,
    count,
    percentage
FROM frequencies
ORDER BY sample_id, population
"""
)


def load_frequencies(conn: sqlite3.Connection) -> pd.DataFrame:
    """Part 2 table: sample, total_count, population, count, percentage."""
    return pd.read_sql_query(FREQUENCY_QUERY, conn)
