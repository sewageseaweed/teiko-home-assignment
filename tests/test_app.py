"""Unit tests for the dashboard's own logic in app.py.

Importing app only defines its functions: main() runs under `streamlit run`,
not on import. Functions that write to the page are tested by capturing what
they pass to st.markdown.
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


@pytest.fixture
def markdown(monkeypatch):
    """Everything written with st.markdown during the test, joined as one string."""
    written = []
    monkeypatch.setattr(app.st, "markdown", lambda text, *a, **k: written.append(text))
    return lambda: "\n".join(written)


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
# render_findings: direction of each significant difference
# ---------------------------------------------------------------------------


class TestFindingsDirection:
    # unit="day_0" skips the timing analysis, which needs a cohort.
    def render(self, results, markdown):
        app.render_findings(pd.DataFrame(), results, "day_0")
        return markdown()

    def test_follows_effect_size_not_median(self, markdown):
        # The pooled cd8 case: the medians point one way, the ranks the other.
        results = build_results(
            [{"population": "cd8", "median_diff": 0.125, "effect_size": -0.2,
              "p_value": 0.01, "significant": True}]
        )
        assert "lower in responders" in self.render(results, markdown)

    def test_positive_effect_is_higher(self, markdown):
        results = build_results(
            [{"population": "cd4", "median_diff": -0.1, "effect_size": 0.2,
              "p_value": 0.01, "significant": True}]
        )
        assert "higher in responders" in self.render(results, markdown)

    def test_equal_medians_use_effect_size(self, markdown):
        # The old rule said "lower" whenever median_diff wasn't positive.
        results = build_results(
            [{"population": "b_cell", "median_diff": 0.0, "effect_size": 0.3,
              "p_value": 0.01, "significant": True}]
        )
        assert "higher in responders" in self.render(results, markdown)

    def test_only_significant_populations_are_listed(self, markdown):
        results = build_results(
            [
                {"population": "cd4", "effect_size": 0.2, "p_value": 0.01, "significant": True},
                {"population": "nk", "effect_size": 0.1, "p_value": 0.30},
            ]
        )
        text = self.render(results, markdown)
        assert "**cd4** differs significantly" in text
        assert "**nk** differs significantly" not in text

    def test_nothing_significant(self, markdown):
        results = build_results([{"population": "cd4", "p_value": 0.3}])
        assert "No population differs significantly" in self.render(results, markdown)


# ---------------------------------------------------------------------------
# render_findings: caveats
# ---------------------------------------------------------------------------


class TestFindingsCaveats:
    def test_names_populations_surviving_fdr(self, markdown):
        results = build_results(
            [
                {"population": "cd4", "effect_size": 0.4, "p_value": 0.001,
                 "q_value": 0.005, "significant": True, "fdr_significant": True},
                {"population": "nk", "effect_size": 0.2, "p_value": 0.03,
                 "q_value": 0.07, "significant": True},
            ]
        )
        app.render_findings(pd.DataFrame(), results, "day_0")
        assert "Surviving Benjamini–Hochberg FDR correction (q < 0.05): cd4." in markdown()

    def test_says_when_nothing_survives_fdr(self, markdown):
        results = build_results([{"population": "cd4", "p_value": 0.03, "q_value": 0.07,
                                  "significant": True, "effect_size": 0.2}])
        app.render_findings(pd.DataFrame(), results, "day_0")
        assert "No population survives Benjamini–Hochberg FDR correction" in markdown()

    @pytest.mark.parametrize("unit", ["day_0", "day_14"])
    def test_timepoint_caveat_for_single_days(self, markdown, unit):
        # Nothing significant, so timing_caveat doesn't need a cohort.
        results = build_results([{"population": "cd4", "p_value": 0.3}])
        app.render_findings(pd.DataFrame(), results, unit)
        assert "**Timepoints.**" in markdown()

    @pytest.mark.parametrize("unit", ["subject_mean", "sample"])
    def test_no_timepoint_caveat_otherwise(self, markdown, unit):
        # Nothing significant, so timing_caveat doesn't need a cohort.
        results = build_results([{"population": "cd4", "p_value": 0.3}])
        app.render_findings(pd.DataFrame(), results, unit)
        assert "**Timepoints.**" not in markdown()


# ---------------------------------------------------------------------------
# effect_size_caveat
# ---------------------------------------------------------------------------


class TestEffectSizeCaveat:
    def test_empty(self):
        assert app.effect_size_caveat(build_results([])) == (
            "**Effect size.** No populations to compare."
        )

    def test_picks_largest_by_absolute_value(self):
        results = build_results(
            [
                {"population": "cd4", "effect_size": 0.15, "median_diff": 0.4},
                {"population": "nk", "effect_size": -0.25, "median_diff": -0.6},
            ]
        )
        text = app.effect_size_caveat(results)
        assert "largest difference is in nk" in text
        assert "effect size -0.250" in text
        assert "median difference -0.60 percentage points" in text

    def test_small_effects_flagged(self):
        results = build_results([{"population": "cd4", "effect_size": 0.29}])
        assert "All differences are small" in app.effect_size_caveat(results)

    @pytest.mark.parametrize("effect", [0.3, -0.3, 0.6])
    def test_not_small_at_or_above_threshold(self, effect):
        # The rule is strict: |effect| < 0.3 is small.
        results = build_results([{"population": "cd4", "effect_size": effect}])
        assert "All differences are small" not in app.effect_size_caveat(results)


# ---------------------------------------------------------------------------
# timing_caveat
# ---------------------------------------------------------------------------

FRAMING = "These are differences between the groups, not predictors of response."

SEPARATED = ([6.0, 7.0, 8.0, 9.0, 10.0], [1.0, 2.0, 3.0, 4.0, 5.0])  # exact p = 0.0079
IDENTICAL = ([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0])  # p = 1


def cohort(groups_df, **populations) -> pd.DataFrame:
    """A cohort with the same (responder, non-responder) values at days 0, 7
    and 14 for each population, as every real cohort has all three days."""
    return pd.concat(
        [
            groups_df(yes, no, population=name, day=day)
            for name, (yes, no) in populations.items()
            for day in (0, 7, 14)
        ],
        ignore_index=True,
    )


def significant(*names) -> pd.DataFrame:
    return pd.DataFrame({"population": list(names)})


class TestTimingCaveat:
    def test_nothing_significant(self, groups_df):
        data = cohort(groups_df, pop_a=SEPARATED)
        assert app.timing_caveat(data, significant(), "sample") == f"**Timing.** {FRAMING}"

    def test_day_0_view_skips_the_check(self, groups_df):
        data = cohort(groups_df, pop_a=SEPARATED)
        assert app.timing_caveat(data, significant("pop_a"), "day_0") == (
            f"**Timing.** {FRAMING}"
        )

    def test_already_differs_at_day_0(self, groups_df):
        data = cohort(groups_df, pop_a=SEPARATED)
        text = app.timing_caveat(data, significant("pop_a"), "sample")
        assert "pop_a already differs at day 0 (p = 0.008)" in text
        assert text.endswith(FRAMING)

    def test_appears_on_treatment(self, groups_df):
        data = cohort(groups_df, pop_b=IDENTICAL)
        text = app.timing_caveat(data, significant("pop_b"), "subject_mean")
        assert "pop_b does not differ at day 0 (p = 1.000)" in text
        assert "the difference appears on treatment" in text

    def test_one_clause_per_population(self, groups_df):
        data = cohort(groups_df, pop_a=SEPARATED, pop_b=IDENTICAL)
        text = app.timing_caveat(data, significant("pop_a", "pop_b"), "sample")
        assert "pop_a already differs at day 0" in text
        assert "pop_b does not differ at day 0" in text

    def test_no_baseline_samples(self, groups_df):
        # A cohort sampled only on treatment can't say what was there at day 0.
        data = cohort(groups_df, pop_a=SEPARATED)
        on_treatment = data[data["time_from_treatment_start"] != 0]
        assert app.timing_caveat(on_treatment, significant("pop_a"), "sample") == (
            f"**Timing.** {FRAMING}"
        )

    def test_population_missing_at_day_0_is_skipped(self, groups_df):
        data = cohort(groups_df, pop_a=SEPARATED)
        assert app.timing_caveat(data, significant("pop_z"), "sample") == (
            f"**Timing.** {FRAMING}"
        )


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
