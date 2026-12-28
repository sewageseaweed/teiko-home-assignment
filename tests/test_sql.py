"""The SQL queries, run against an in-memory database of tests/sample_data.py.

Expected values come from the table in sample_data.py, not from running the
code under test.
"""

import pandas as pd
import pytest

import sqlite3

import analysis
import domain
import frequencies
import load_data
import subset
from conftest import COHORT_COLUMNS
from sample_data import ALL_ZERO_SAMPLE, N_SAMPLES, N_SUBJECTS, PERCENTAGES, POPULATIONS

# ---------------------------------------------------------------------------
# The fixture itself, as loaded by load_data
# ---------------------------------------------------------------------------


def test_loader_builds_every_row(memory_db):
    count = lambda table: memory_db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    assert count("subjects") == N_SUBJECTS
    assert count("samples") == N_SAMPLES
    assert count("cell_counts") == N_SAMPLES * len(POPULATIONS)


def test_untreated_subject_has_null_response(memory_db):
    row = memory_db.execute("SELECT response FROM subjects WHERE subject_id = 'h1'").fetchone()
    assert row == (None,)


# ---------------------------------------------------------------------------
# domain.py agrees with the schema's CHECK constraints
# ---------------------------------------------------------------------------


def insert_subject(conn, sex, treatment, response):
    conn.execute(
        load_data.INSERT_SUBJECT, ("new", "prj1", "melanoma", 50, sex, treatment, response)
    )


class TestDomainMatchesSchema:
    @pytest.mark.parametrize("sex", [domain.FEMALE, domain.MALE])
    @pytest.mark.parametrize("response", [domain.RESPONDER, domain.NON_RESPONDER])
    def test_every_treated_code_loads(self, memory_db, sex, response):
        insert_subject(memory_db, sex, "miraclib", response)

    def test_untreated_code_loads_with_no_response(self, memory_db):
        insert_subject(memory_db, domain.FEMALE, domain.UNTREATED, None)

    @pytest.mark.parametrize(
        "sex, treatment, response",
        [
            ("X", "miraclib", domain.RESPONDER),  # unknown sex
            (domain.FEMALE, "miraclib", "maybe"),  # unknown response
            (domain.FEMALE, "miraclib", None),  # treated, no response
            (domain.FEMALE, domain.UNTREATED, domain.RESPONDER),  # untreated with one
        ],
    )
    def test_schema_rejects_anything_else(self, memory_db, sex, treatment, response):
        with pytest.raises(sqlite3.IntegrityError):
            insert_subject(memory_db, sex, treatment, response)

    def test_labels_cover_exactly_the_codes(self):
        assert set(domain.LABELS["response"]) == {
            domain.RESPONDER, domain.NON_RESPONDER, None,
        }
        assert set(domain.LABELS["sex"]) == {domain.FEMALE, domain.MALE}


# ---------------------------------------------------------------------------
# frequencies.py: relative frequency (Part 2)
# ---------------------------------------------------------------------------


@pytest.fixture
def freq(memory_db):
    return frequencies.load_frequencies(memory_db)


class TestFrequencies:
    def test_one_row_per_sample_and_population(self, freq):
        assert len(freq) == N_SAMPLES * len(POPULATIONS)
        assert list(freq.columns) == [
            "sample", "subject", "total_count", "population", "count", "percentage",
        ]

    def test_hand_computed_percentages(self, freq):
        rows = freq[freq["sample"] == "s2_d0"].set_index("population")
        assert rows["total_count"].unique().tolist() == [200]
        assert rows["percentage"].to_dict() == pytest.approx(PERCENTAGES)

    def test_each_sample_sums_to_100(self, freq):
        sums = freq.dropna(subset=["percentage"]).groupby("sample")["percentage"].sum()
        assert len(sums) == N_SAMPLES - 1  # every sample but the all-zero one
        assert sums.tolist() == pytest.approx([100.0] * len(sums))

    def test_all_zero_sample_is_null_not_an_error(self, freq):
        rows = freq[freq["sample"] == ALL_ZERO_SAMPLE]
        assert rows["total_count"].unique().tolist() == [0]
        assert rows["percentage"].isna().all()

    def test_subject_joined_from_samples(self, freq):
        assert freq.loc[freq["sample"] == "s6_d7", "subject"].unique().tolist() == ["s6"]

    def test_ordered_by_sample_then_population(self, freq):
        expected = freq.sort_values(["sample", "population"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(freq, expected)


# ---------------------------------------------------------------------------
# analysis.py: cohorts (Part 3)
# ---------------------------------------------------------------------------


class TestComparableCohorts:
    def test_only_combinations_with_both_response_groups(self, memory_db):
        out = analysis.list_comparable_cohorts(memory_db)
        assert list(out.itertuples(index=False, name=None)) == [
            ("carcinoma", "phauximab", "WB"),
            ("melanoma", "miraclib", "PBMC"),
            ("melanoma", "miraclib", "WB"),
        ]

    def test_columns(self, memory_db):
        out = analysis.list_comparable_cohorts(memory_db)
        assert list(out.columns) == ["condition", "treatment", "sample_type"]


class TestLoadCohort:
    def test_filters_condition_treatment_and_sample_type(self, memory_db):
        out = analysis.load_cohort(memory_db, "melanoma", "miraclib", "PBMC")
        assert sorted(out["subject_id"].unique()) == ["s1", "s2"]
        assert len(out) == 6 * len(POPULATIONS)  # 2 subjects x 3 days

    def test_columns_match_the_unit_test_fixture(self, memory_db):
        # conftest.build_cohort fakes this query's output for the unit tests;
        # this keeps the fake honest.
        out = analysis.load_cohort(memory_db, "melanoma", "miraclib", "WB")
        assert list(out.columns) == COHORT_COLUMNS

    def test_agrees_with_part_2(self, memory_db, freq):
        cohort = analysis.load_cohort(memory_db, "melanoma", "miraclib", "PBMC")
        merged = cohort.merge(
            freq, left_on=["sample_id", "population"], right_on=["sample", "population"]
        )
        assert len(merged) == len(cohort)
        pd.testing.assert_series_equal(
            merged["percentage_x"], merged["percentage_y"], check_names=False
        )

    def test_no_match_is_empty(self, memory_db):
        assert analysis.load_cohort(memory_db, "melanoma", "miraclib", "serum").empty

    def test_timepoints_come_from_the_query(self, memory_db):
        cohort = analysis.load_cohort(memory_db, "carcinoma", "phauximab", "WB")
        assert analysis.timepoints(cohort) == [0, 7]
        assert list(analysis.units(cohort)) == ["subject_mean", "sample", "day_0", "day_7"]


# ---------------------------------------------------------------------------
# subset.py: filtered subsets (Part 4)
# ---------------------------------------------------------------------------


def summary_rows(summary, dimension):
    rows = summary[summary["dimension"] == dimension]
    return list(rows[["label", "n_samples", "n_subjects"]].itertuples(index=False, name=None))


class TestFilterOptions:
    def test_values_come_from_the_database(self, memory_db):
        assert subset.list_filter_options(memory_db) == {
            "project": ["prj1", "prj2", "prj3"],
            "condition": ["carcinoma", "healthy", "melanoma"],
            "treatment": ["miraclib", "none", "phauximab"],
            "sample_type": ["PBMC", "WB"],
            "time_from_treatment_start": [0, 7, 14],
        }


class TestSubset:
    def test_assignment_default(self, memory_db):
        samples = subset.load_samples(memory_db, subset.DEFAULT_FILTERS)
        assert samples["sample_id"].tolist() == ["s1_d0", "s2_d0"]

    def test_labels_replace_codes(self, memory_db):
        samples = subset.load_samples(memory_db, subset.DEFAULT_FILTERS)
        assert samples["response"].tolist() == ["Responder", "Non-responder"]
        assert samples["sex"].tolist() == ["Male", "Female"]

    def test_blank_filters_mean_everything(self, memory_db):
        assert len(subset.load_samples(memory_db, {})) == N_SAMPLES

    def test_values_within_a_filter_are_or(self, memory_db):
        samples = subset.load_samples(memory_db, {"project": ["prj2", "prj3"]})
        assert samples["subject_id"].nunique() == 4  # s3, s4, s5, h1

    def test_time_values_cast_to_int(self, memory_db):
        # Values from a text source still match the INTEGER column.
        samples = subset.load_samples(memory_db, {"time_from_treatment_start": ["7"]})
        assert len(samples) == 7  # every subject but h1 has a day 7 sample

    def test_filter_values_are_parameters_not_sql(self, memory_db):
        injected = {"condition": ["melanoma' OR '1'='1"]}
        assert subset.load_samples(memory_db, injected).empty
        assert subset.load_summary(memory_db, injected).empty

    def test_unknown_filter_rejected(self, memory_db):
        with pytest.raises(ValueError, match="unknown filter"):
            subset.load_samples(memory_db, {"age": [50]})


class TestSummary:
    @pytest.fixture
    def everything(self, memory_db):
        return subset.load_summary(memory_db, {})

    def test_projects(self, everything):
        assert summary_rows(everything, "project") == [
            ("prj1", 10, 4),  # s1, s2 (3 samples each), s6, s7 (2 each)
            ("prj2", 9, 3),
            ("prj3", 1, 1),
        ]

    def test_response_in_fixed_order_with_untreated_last(self, everything):
        assert summary_rows(everything, "response") == [
            ("Responder", 11, 4),  # s1, s3, s5 (3 samples each), s6 (2)
            ("Non-responder", 8, 3),  # s2, s4, s7
            ("Untreated (no response)", 1, 1),  # h1
        ]

    def test_sex_female_first(self, everything):
        assert summary_rows(everything, "sex") == [("Female", 9, 4), ("Male", 11, 4)]

    def test_percentages_of_subjects_sum_to_100(self, everything):
        totals = everything.groupby("dimension")["pct_subjects"].sum()
        assert totals.tolist() == pytest.approx([100.0, 100.0, 100.0])

    def test_samples_and_subjects_differ_over_several_days(self, memory_db):
        summary = subset.load_summary(
            memory_db, {"condition": ["melanoma"], "treatment": ["miraclib"], "sample_type": ["PBMC"]}
        )
        assert summary_rows(summary, "project") == [("prj1", 6, 2)]

    def test_rate_and_ratio_for_the_default_subset(self, memory_db):
        summary = subset.load_summary(memory_db, subset.DEFAULT_FILTERS)
        assert subset.response_rate(summary) == 50.0  # s1 yes, s2 no
        assert subset.sex_ratio(summary) == 1.0  # s1 M, s2 F

    def test_untreated_left_out_of_response_rate(self, everything):
        assert subset.response_rate(everything) == pytest.approx(100 * 4 / 7)

    def test_empty_subset(self, memory_db):
        summary = subset.load_summary(memory_db, {"condition": ["lymphoma"]})
        assert summary.empty
        assert subset.response_rate(summary) is None
        assert subset.sex_ratio(summary) is None
