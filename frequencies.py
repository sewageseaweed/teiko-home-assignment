"""Relative frequency of each population per sample, shared by Parts 2 and 3."""

import sqlite3

import pandas as pd

# One row per (sample, population); the denominator is the sample's total
# over all its populations. NULLIF gives NULL instead of dividing by zero.
# Filter the CTE's output, not cell_counts inside it, so a filter can't
# shrink a sample's total.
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
    f.sample_id AS sample,
    sa.subject_id AS subject,
    f.total_count,
    f.population,
    f.count,
    f.percentage
FROM frequencies f
JOIN samples sa ON sa.sample_id = f.sample_id
ORDER BY f.sample_id, f.population
"""
)


def load_frequencies(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(FREQUENCY_QUERY, conn)
