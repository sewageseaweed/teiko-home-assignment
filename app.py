"""Streamlit dashboard for cell-count.db.

Answers: what is the frequency of each cell type in each sample?

One row per (sample, population), with the sample's total cell count and the
population's share of it as a percentage. Populations are read from the
database, not hardcoded, so a population added to the CSV appears here with no
code change.

Usage:
    python load_data.py      # build cell-count.db first (or: make pipeline)
    streamlit run app.py     # or: make dashboard
"""

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB_PATH = Path(__file__).parent / "cell-count.db"

# Total and percentage are computed with a window over each sample, so the
# denominator is always every population the sample has. 100.0 forces
# floating-point division; NULLIF avoids dividing by zero for a sample whose
# counts are all zero.
FREQUENCY_QUERY = """
SELECT
    sample_id                                AS sample,
    SUM(count) OVER (PARTITION BY sample_id) AS total_count,
    population,
    count,
    100.0 * count
        / NULLIF(SUM(count) OVER (PARTITION BY sample_id), 0) AS percentage
FROM cell_counts
ORDER BY sample_id, population
"""


@st.cache_data
def load_frequencies(db_mtime: float) -> pd.DataFrame:
    """Run the frequency query. db_mtime is only a cache key: when load_data.py
    rebuilds the database, its mtime changes and the query runs again."""
    # Read-only: the app must never write to the database.
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(FREQUENCY_QUERY, conn)
    finally:
        conn.close()


def main() -> None:
    st.set_page_config(page_title="Cell type frequency per sample", layout="wide")
    st.title("Cell type frequency per sample")

    if not DB_PATH.exists():
        st.error(
            f"Database not found at {DB_PATH}. "
            "Build it first with `make pipeline` (or `python load_data.py`)."
        )
        st.stop()

    df = load_frequencies(DB_PATH.stat().st_mtime)

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "sample": st.column_config.TextColumn("sample"),
            "total_count": st.column_config.NumberColumn("total_count", format="%d"),
            "population": st.column_config.TextColumn("population"),
            "count": st.column_config.NumberColumn("count", format="%d"),
            "percentage": st.column_config.NumberColumn("percentage", format="%.2f%%"),
        },
    )


main()
