"""Unit tests for the dashboard's own logic in app.py.

Importing app only defines its functions: main() runs under `streamlit run`,
not on import.
"""

import pandas as pd
import pytest

import app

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


def build_results(rows) -> pd.DataFrame:
    """A results frame shaped like analysis.analyze() output.

    Each row is a dict; anything not given gets a neutral default."""
    defaults = {
        "n_responders": 10,
        "n_non_responders": 10,
        "median_responders": 10.0,
        "median_non_responders": 10.0,
        "median_diff": 0.0,
        "effect_size": 0.0,
        "p_value": 0.5,
        "q_value": 0.5,
        "significant": False,
        "fdr_significant": False,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows], columns=RESULT_COLUMNS)


# ---------------------------------------------------------------------------
# format_p
# ---------------------------------------------------------------------------


class TestFormatP:
    @pytest.mark.parametrize(
        "p, expected",
        [
            (0.0004, "p < 0.001"),
            (0.0, "p < 0.001"),
            (0.001, "p = 0.001"),  # boundary: the rule is strict p < 0.001
            (0.0123, "p = 0.012"),
            (0.5, "p = 0.500"),
        ],
    )
    def test_format(self, p, expected):
        assert app.format_p(p) == expected


# ---------------------------------------------------------------------------
# default_index
# ---------------------------------------------------------------------------


class TestDefaultIndex:
    def test_value_present(self):
        assert app.default_index(["carcinoma", "melanoma"], "melanoma") == 1

    def test_value_absent_gives_empty_box(self):
        assert app.default_index(["carcinoma"], "melanoma") is None


# ---------------------------------------------------------------------------
# cohort_options (Part 3 selectors)
# ---------------------------------------------------------------------------


@pytest.fixture
def comparable():
    """Shaped like COMPARABLE_COHORTS_QUERY output: every treatment appears
    once per sample type, and melanoma has no phauximab WB cohort."""
    rows = [
        ("carcinoma", "miraclib", "PBMC"),
        ("carcinoma", "miraclib", "WB"),
        ("melanoma", "miraclib", "PBMC"),
        ("melanoma", "miraclib", "WB"),
        ("melanoma", "phauximab", "PBMC"),
    ]
    return pd.DataFrame(rows, columns=["condition", "treatment", "sample_type"])


class TestCohortOptions:
    def test_conditions_deduplicated(self, comparable):
        assert app.cohort_options(comparable, "condition") == ["carcinoma", "melanoma"]

    def test_treatments_deduplicated(self, comparable):
        # Regression: miraclib was listed once per sample type.
        assert app.cohort_options(comparable, "treatment", condition="melanoma") == [
            "miraclib",
            "phauximab",
        ]

    def test_sample_types_depend_on_both_choices(self, comparable):
        options = app.cohort_options(
            comparable, "sample_type", condition="melanoma", treatment="phauximab"
        )
        assert options == ["PBMC"]

    def test_no_choice_yet_gives_no_options(self, comparable):
        # Before a condition is chosen, the treatment box is empty.
        assert app.cohort_options(comparable, "treatment", condition=None) == []


# ---------------------------------------------------------------------------
# natural_key and filter_frequencies (Part 2 filters)
# ---------------------------------------------------------------------------


class TestNaturalKey:
    def test_numbers_sort_by_value(self):
        ids = ["sbj10", "sbj2", "sbj1000", "sbj999", "sbj000"]
        assert sorted(ids, key=app.natural_key) == [
            "sbj000", "sbj2", "sbj10", "sbj999", "sbj1000",
        ]


def build_frequencies() -> pd.DataFrame:
    """Two samples from two subjects, two populations each, shaped like the
    Part 2 table. Each sample's percentages add up to 100."""
    return pd.DataFrame(
        {
            "sample": ["s1", "s1", "s2", "s2"],
            "subject": ["sbj1", "sbj1", "sbj2", "sbj2"],
            "total_count": [100, 100, 200, 200],
            "population": ["b_cell", "nk_cell", "b_cell", "nk_cell"],
            "count": [25, 75, 50, 150],
            "percentage": [25.0, 75.0, 25.0, 75.0],
        }
    )


class TestFilterFrequencies:
    def test_blank_filters_keep_every_row(self):
        df = build_frequencies()
        pd.testing.assert_frame_equal(app.filter_frequencies(df), df)

    def test_subject_filter(self):
        out = app.filter_frequencies(build_frequencies(), subjects=["sbj2"])
        assert set(out["subject"]) == {"sbj2"}
        assert len(out) == 2

    def test_sample_filter(self):
        out = app.filter_frequencies(build_frequencies(), samples=["s2"])
        assert set(out["sample"]) == {"s2"}
        assert list(out["population"]) == ["b_cell", "nk_cell"]

    def test_sample_and_subject_that_dont_match_give_empty_table(self):
        # s1 belongs to sbj1, so asking for s1 and sbj2 together matches nothing.
        out = app.filter_frequencies(build_frequencies(), samples=["s1"], subjects=["sbj2"])
        assert out.empty

    def test_population_filter(self):
        out = app.filter_frequencies(build_frequencies(), populations=["nk_cell"])
        assert list(out["population"]) == ["nk_cell", "nk_cell"]

    def test_filters_combine(self):
        out = app.filter_frequencies(build_frequencies(), subjects=["sbj1"], populations=["b_cell"])
        assert list(out["sample"]) == ["s1"]
        assert list(out["population"]) == ["b_cell"]

    def test_filtering_never_changes_percentages(self):
        # Hiding a population must not rescale the others: the denominator is
        # still the sample's total over all populations.
        out = app.filter_frequencies(build_frequencies(), populations=["b_cell"])
        assert list(out["total_count"]) == [100, 200]
        assert list(out["percentage"]) == [25.0, 25.0]

    def test_no_match_gives_empty_table(self):
        out = app.filter_frequencies(build_frequencies(), subjects=["sbj9"])
        assert out.empty
        assert list(out.columns) == list(build_frequencies().columns)


# ---------------------------------------------------------------------------
# boxplots
# ---------------------------------------------------------------------------


class TestBoxplots:
    @pytest.fixture
    def chart(self):
        data = pd.DataFrame(
            {
                "observation_id": ["s1", "s2", "s1", "s2"],
                "response": ["yes", "no", "yes", "no"],
                "population": ["nk", "nk", "cd4", "cd4"],
                "percentage": [14.0, 15.0, 30.0, 29.0],
            }
        )
        results = build_results(
            [
                {"population": "nk", "p_value": 0.2},
                {"population": "cd4", "p_value": 0.012, "significant": True},
            ]
        )
        return app.boxplots(data, results)

    def test_star_exactly_on_significant_panels(self, chart):
        panels = set(chart.data["panel"])
        assert panels == {"cd4  p = 0.012 *", "nk  p = 0.200"}

    def test_panels_sorted_by_population(self, chart):
        assert chart.to_dict()["facet"]["column"]["sort"] == [
            "cd4  p = 0.012 *",
            "nk  p = 0.200",
        ]

    def test_groups_get_readable_labels(self, chart):
        assert set(chart.data["group"]) == {"Responder", "Non-responder"}
