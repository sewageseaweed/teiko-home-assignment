"""The dashboard pages, run with Streamlit's AppTest against the in-memory
database of tests/sample_data.py.

These cover the glue the unit tests can't: query results reaching the
widgets. The duplicated Part 3 treatment list was a bug of exactly this kind.
"""

from contextlib import contextmanager

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
import db
from sample_data import N_SAMPLES, POPULATIONS

APP = str(__import__("pathlib").Path(__file__).parent.parent / "app.py")


@pytest.fixture
def run_app(monkeypatch, tmp_path, memory_db):
    """Run app.py with db.connect_readonly serving memory_db. config.DB_PATH
    points at an empty file that exists, so the app's existence check and
    cache key work, but nothing ever opens it."""
    placeholder = tmp_path / "placeholder.db"
    placeholder.touch()
    monkeypatch.setattr(config, "DB_PATH", placeholder)

    @contextmanager
    def connect_readonly():
        yield memory_db

    monkeypatch.setattr(db, "connect_readonly", connect_readonly)
    st.cache_data.clear()  # results cached by an earlier test's data

    def run() -> AppTest:
        at = AppTest.from_file(APP, default_timeout=30).run()
        assert not at.exception, at.exception
        return at

    yield run
    st.cache_data.clear()


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def cohort_line(at):
    return next(m.value for m in at.markdown if m.value.startswith("**Cohort:**"))


# Part 3's selectboxes, in page order. (Parts 2 and 4 use multiselects.)
CONDITION, TREATMENT, SAMPLE_TYPE = 0, 1, 2


def test_missing_database(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "missing.db")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "make pipeline" in at.error[0].value
    assert len(at.tabs) == 0


class TestPart2:
    def test_table_has_every_sample_and_population(self, run_app):
        at = run_app()
        assert len(at.dataframe[0].value) == N_SAMPLES * len(POPULATIONS)


class TestPart3:
    def test_opens_on_the_assignment_cohort(self, run_app):
        at = run_app()
        assert at.selectbox[CONDITION].value == "melanoma"
        assert at.selectbox[TREATMENT].value == "miraclib"
        assert at.selectbox[SAMPLE_TYPE].value == "PBMC"
        assert "melanoma patients treated with miraclib, PBMC samples" in cohort_line(at)
        assert "(2 subjects, 6 samples)" in cohort_line(at)

    def test_every_option_listed_once(self, run_app):
        # Regression: melanoma's miraclib is comparable in PBMC and WB, and
        # used to be listed once per sample type.
        at = run_app()
        assert at.selectbox[CONDITION].options == ["carcinoma", "melanoma"]
        assert at.selectbox[TREATMENT].options == ["miraclib"]
        assert at.selectbox[SAMPLE_TYPE].options == ["PBMC", "WB"]

    def test_healthy_and_one_sided_cohorts_not_offered(self, run_app):
        at = run_app()
        assert "healthy" not in at.selectbox[CONDITION].options
        assert "phauximab" not in at.selectbox[TREATMENT].options  # melanoma: s5 only

    def test_choosing_a_sample_type(self, run_app):
        at = run_app()
        at.selectbox[SAMPLE_TYPE].set_value("WB").run()
        assert not at.exception
        assert "WB samples" in cohort_line(at)

    def test_units_come_from_the_cohorts_days(self, run_app):
        at = run_app()
        assert at.radio[0].options[0] == "Per-subject mean (days 0, 7, 14)"
        assert at.radio[0].options[2:] == ["Day 0 only", "Day 7 only", "Day 14 only"]

    def test_a_default_the_condition_lacks_leaves_a_prompt(self, run_app):
        # Carcinoma has no miraclib cohort, so the treatment box starts empty.
        at = run_app()
        at.selectbox[CONDITION].set_value("carcinoma").run()
        assert at.selectbox[TREATMENT].options == ["phauximab"]
        assert at.selectbox[TREATMENT].value is None
        assert "Choose a condition, a treatment and a sample type" in at.info[0].value

    def test_cascade_to_a_two_day_cohort(self, run_app):
        at = run_app()
        at.selectbox[CONDITION].set_value("carcinoma").run()
        at.selectbox[TREATMENT].set_value("phauximab").run()
        assert at.selectbox[SAMPLE_TYPE].options == ["WB"]
        at.selectbox[SAMPLE_TYPE].set_value("WB").run()
        assert not at.exception
        assert "(2 subjects, 4 samples)" in cohort_line(at)
        assert at.radio[0].options[2:] == ["Day 0 only", "Day 7 only"]


class TestPart4:
    def test_opens_on_the_assignment_subset(self, run_app):
        at = run_app()
        assert metric(at, "Samples") == "2"
        assert metric(at, "Subjects") == "2"
        assert metric(at, "Response rate (treated subjects)") == "50.0%"
        assert metric(at, "Male-to-female ratio") == "1.00 : 1"

    def test_filter_options_from_the_database(self, run_app):
        at = run_app()
        conditions = next(m for m in at.multiselect if m.label == "Condition")
        assert conditions.options == ["carcinoma", "healthy", "melanoma"]
