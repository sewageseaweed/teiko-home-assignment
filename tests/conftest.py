"""Shared fixtures.

No test may open a database file, so no test can read or change cell-count.db.
Tests that need SQL get an in-memory database built from tests/sample_data.py
by the memory_db fixture.
"""

import csv
import sqlite3

import pandas as pd
import pytest

import load_data
import sample_data

_real_connect = sqlite3.connect

COHORT_COLUMNS = [
    "sample_id",
    "subject_id",
    "time_from_treatment_start",
    "response",
    "population",
    "percentage",
]


@pytest.fixture(autouse=True)
def no_database_file(monkeypatch):
    def guarded(database, *args, **kwargs):
        if database != ":memory:":
            pytest.fail(
                f"tests must not open a database file ({database!r}); "
                "use the memory_db fixture"
            )
        return _real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded)


@pytest.fixture
def memory_db(tmp_path):
    """An in-memory database holding tests/sample_data.py, built by the real
    schema and loader. check_same_thread=False lets the dashboard tests use it
    from Streamlit's script thread."""
    csv_path = tmp_path / "sample.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(sample_data.csv_rows())

    conn = _real_connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(load_data.SCHEMA)
    with conn:
        load_data.insert_rows(conn, csv_path)
    yield conn
    conn.close()


def build_cohort(rows) -> pd.DataFrame:
    records = [
        {
            "sample_id": f"{subject}_d{day}",
            "subject_id": subject,
            "time_from_treatment_start": day,
            "response": response,
            "population": population,
            "percentage": percentage,
        }
        for subject, response, day, population, percentage in rows
    ]
    return pd.DataFrame(records, columns=COHORT_COLUMNS)


def build_groups(yes, no, population="pop_a", day=0) -> pd.DataFrame:
    rows = [(f"y{i}", "yes", day, population, v) for i, v in enumerate(yes)]
    rows += [(f"n{i}", "no", day, population, v) for i, v in enumerate(no)]
    return build_cohort(rows)


@pytest.fixture
def cohort_df():
    return build_cohort


@pytest.fixture
def groups_df():
    return build_groups


@pytest.fixture
def results_df():
    def make(p_values):
        n = len(p_values)
        return pd.DataFrame(
            {
                "population": [f"pop_{i}" for i in range(n)],
                "n_responders": [10] * n,
                "n_non_responders": [10] * n,
                "median_responders": [1.0] * n,
                "median_non_responders": [1.0] * n,
                "median_diff": [0.0] * n,
                "effect_size": [0.0] * n,
                "p_value": list(p_values),
            }
        )

    return make
