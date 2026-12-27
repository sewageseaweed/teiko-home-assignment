"""Shared fixtures. Unit tests only: no test may open a database."""

import sqlite3

import pandas as pd
import pytest

COHORT_COLUMNS = [
    "sample_id",
    "subject_id",
    "time_from_treatment_start",
    "response",
    "population",
    "percentage",
]


@pytest.fixture(autouse=True)
def no_database(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("unit tests must not open a database (sqlite3.connect called)")

    monkeypatch.setattr(sqlite3, "connect", refuse)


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
