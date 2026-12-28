"""Unit tests for analysis.py. Expected values are worked out by hand."""

import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

import analysis
import config


def reference_bh(p_values):
    """q_(i) = min over j >= i of p_(j) * m / j, capped at 1."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


# ---------------------------------------------------------------------------
# 2.1 Significance flag
# ---------------------------------------------------------------------------


class TestSignificanceFlag:
    @pytest.mark.parametrize(
        "p, expected",
        [
            (0.01, True),  # clearly below
            (0.20, False),  # clearly above
            (0.05, False),  # boundary: the rule is strict p < ALPHA
            (0.0499999, True),  # just below
        ],
    )
    def test_raw_p_against_alpha(self, results_df, p, expected):
        out = analysis.add_q_values(results_df([p]))
        assert bool(out.loc[0, "significant"]) is expected

    def test_flag_follows_alpha_constant(self, results_df, monkeypatch):
        monkeypatch.setattr(analysis, "ALPHA", 0.01)
        out = analysis.add_q_values(results_df([0.03]))
        assert not out.loc[0, "significant"]

    def test_nan_p_value_is_rejected(self, results_df):
        # scipy's BH refuses NaN p-values. analyze() never produces one,
        # because aggregate() drops NaN percentages first (see TestDegenerate).
        with pytest.raises(ValueError):
            analysis.add_q_values(results_df([0.01, float("nan")]))


# ---------------------------------------------------------------------------
# 2.2 Benjamini-Hochberg q-values
# ---------------------------------------------------------------------------


class TestBenjaminiHochberg:
    @pytest.mark.parametrize(
        "p_values, q_expected, fdr_expected",
        [
            (
                [0.01, 0.02, 0.03, 0.04, 0.05],
                [0.05, 0.05, 0.05, 0.05, 0.05],
                [False] * 5,  # q = 0.05 exactly: strict q < ALPHA
            ),
            ([0.001, 0.01, 0.04], [0.003, 0.015, 0.04], [True, True, True]),
            # Raw-significant but not FDR-significant: the Findings caveat case.
            ([0.04, 0.5], [0.08, 0.5], [False, False]),
        ],
    )
    def test_known_values(self, results_df, p_values, q_expected, fdr_expected):
        out = analysis.add_q_values(results_df(p_values))
        assert out["q_value"].tolist() == pytest.approx(q_expected)
        assert out["fdr_significant"].tolist() == fdr_expected

    def test_raw_significant_but_not_fdr(self, results_df):
        out = analysis.add_q_values(results_df([0.04, 0.5]))
        assert out.loc[0, "significant"] and not out.loc[0, "fdr_significant"]

    def test_empty(self, results_df):
        out = analysis.add_q_values(results_df([]))
        assert out.empty
        assert {"q_value", "significant", "fdr_significant"} <= set(out.columns)

    def test_properties(self, results_df):
        p = [0.3, 0.001, 0.04, 0.02, 0.9, 0.011]
        q = analysis.add_q_values(results_df(p))["q_value"].to_numpy()
        assert np.all(q >= np.asarray(p) - 1e-12)
        assert np.all(q <= 1.0)
        # q keeps the order of p
        order = np.argsort(p)
        assert np.all(np.diff(q[order]) >= -1e-12)
        assert q == pytest.approx(reference_bh(p))

    def test_row_order_does_not_matter(self, results_df):
        p = [0.3, 0.001, 0.04, 0.02]
        forward = analysis.add_q_values(results_df(p)).set_index("p_value")["q_value"]
        backward = analysis.add_q_values(results_df(p[::-1])).set_index("p_value")[
            "q_value"
        ]
        pd.testing.assert_series_equal(forward.sort_index(), backward.sort_index())


# ---------------------------------------------------------------------------
# 2.3 Mann-Whitney and effect size
# ---------------------------------------------------------------------------


def compare(groups_df, yes, no):
    df = analysis.aggregate(groups_df(yes, no), "sample")
    res = analysis.compare_groups(df)
    assert len(res) == 1
    return res.iloc[0]


class TestMannWhitney:
    @pytest.mark.parametrize(
        "yes, no, effect, p",
        [
            # n = 3 per group: the smallest possible two-sided p is 2/20 = 0.1,
            # so groups this small can never be significant.
            ([4, 5, 6], [1, 2, 3], 1.0, 0.1),
            ([1, 2, 3], [4, 5, 6], -1.0, 0.1),
            # n = 5 per group, complete separation: p = 2 / C(10, 5) = 2/252.
            ([6, 7, 8, 9, 10], [1, 2, 3, 4, 5], 1.0, 2 / 252),
        ],
    )
    def test_hand_computed(self, groups_df, yes, no, effect, p):
        row = compare(groups_df, yes, no)
        assert row["effect_size"] == pytest.approx(effect)
        assert row["p_value"] == pytest.approx(p)

    def test_small_groups_never_significant(self, groups_df):
        df = analysis.aggregate(groups_df([4, 5, 6], [1, 2, 3]), "sample")
        out = analysis.add_q_values(analysis.compare_groups(df))
        assert not out.loc[0, "significant"]

    def test_separated_groups_of_five_significant(self, groups_df):
        df = analysis.aggregate(groups_df([6, 7, 8, 9, 10], [1, 2, 3, 4, 5]), "sample")
        out = analysis.add_q_values(analysis.compare_groups(df))
        assert out.loc[0, "significant"]

    def test_interleaved_groups(self, groups_df):
        # U = 0+1+2+3+4 = 10 of 25 pairs, so effect = 2*10/25 - 1 = -0.2.
        row = compare(groups_df, [1, 3, 5, 7, 9], [2, 4, 6, 8, 10])
        assert row["effect_size"] == pytest.approx(-0.2)
        assert row["p_value"] > 0.5

    def test_medians_and_counts(self, groups_df):
        row = compare(groups_df, [4, 5, 6], [1, 2, 3, 10])
        assert row["median_responders"] == 5
        assert row["median_non_responders"] == 2.5
        assert row["median_diff"] == 2.5
        assert row["n_responders"] == 3
        assert row["n_non_responders"] == 4

    def test_swapping_groups(self, groups_df):
        yes, no = [1, 4, 6, 9, 12], [2, 3, 5, 7, 8]
        a = compare(groups_df, yes, no)
        b = compare(groups_df, no, yes)
        assert b["effect_size"] == pytest.approx(-a["effect_size"])
        assert b["median_diff"] == pytest.approx(-a["median_diff"])
        assert b["p_value"] == pytest.approx(a["p_value"])

    @pytest.mark.parametrize("seed", range(5))
    def test_effect_size_bounds(self, groups_df, seed):
        rng = np.random.default_rng(seed)
        row = compare(groups_df, rng.normal(size=8), rng.normal(size=6))
        assert -1.0 <= row["effect_size"] <= 1.0

    def test_population_with_one_group_is_skipped(self, cohort_df):
        df = cohort_df(
            [
                ("y0", "yes", 0, "both", 1.0),
                ("n0", "no", 0, "both", 2.0),
                ("y0", "yes", 0, "only_yes", 5.0),
            ]
        )
        res = analysis.compare_groups(analysis.aggregate(df, "sample"))
        assert res["population"].tolist() == ["both"]

    def test_empty_has_columns(self, cohort_df):
        res = analysis.compare_groups(analysis.aggregate(cohort_df([]), "sample"))
        assert res.empty
        assert list(res.columns) == analysis.RESULT_COLUMNS[:8]


# ---------------------------------------------------------------------------
# 2.4 Observation units
# ---------------------------------------------------------------------------

DAYS = (0, 7, 14)
DAY_UNITS = [f"day_{d}" for d in DAYS]
ALL_UNITS = ["subject_mean", "sample", *DAY_UNITS]


@pytest.fixture
def units_cohort(cohort_df):
    rows = []
    subjects = [("s1", "yes"), ("s2", "yes"), ("s3", "no"), ("s4", "no")]
    for k, (subject, response) in enumerate(subjects):
        for i, day in enumerate(DAYS):
            rows.append((subject, response, day, "pop_a", 10.0 * (i + 1) + 10 * k))
            rows.append((subject, response, day, "pop_b", 50.0))
    return cohort_df(rows)


class TestAggregate:
    def test_subject_mean(self, units_cohort):
        out = analysis.aggregate(units_cohort, "subject_mean")
        assert len(out) == 4 * 2  # subjects x populations
        means = out[out["population"] == "pop_a"].set_index("observation_id")[
            "percentage"
        ]
        # s1: mean(10, 20, 30) = 20; each later subject adds 10.
        assert means.to_dict() == {"s1": 20.0, "s2": 30.0, "s3": 40.0, "s4": 50.0}

    def test_sample(self, units_cohort):
        out = analysis.aggregate(units_cohort, "sample")
        assert len(out) == 4 * 3 * 2  # samples x populations
        assert out["observation_id"].nunique() == 12
        assert sorted(out["percentage"]) == sorted(units_cohort["percentage"])

    @pytest.mark.parametrize("unit, day", zip(DAY_UNITS, DAYS))
    def test_single_day(self, units_cohort, unit, day):
        out = analysis.aggregate(units_cohort, unit)
        assert len(out) == 4 * 2
        assert out["observation_id"].str.endswith(f"_d{day}").all()

    def test_nan_sample_dropped_from_subject_mean(self, cohort_df):
        df = cohort_df(
            [
                ("s1", "yes", 0, "pop_a", 10.0),
                ("s1", "yes", 7, "pop_a", float("nan")),  # all-zero sample
                ("s1", "yes", 14, "pop_a", 30.0),
            ]
        )
        out = analysis.aggregate(df, "subject_mean")
        assert out["percentage"].tolist() == [20.0]

    def test_nan_sample_dropped_from_samples(self, cohort_df):
        df = cohort_df(
            [
                ("s1", "yes", 0, "pop_a", 10.0),
                ("s1", "yes", 7, "pop_a", float("nan")),
            ]
        )
        assert len(analysis.aggregate(df, "sample")) == 1

    @pytest.mark.parametrize("unit", ["weekly", "day_", "day_x", "day_7_extra"])
    def test_unknown_unit(self, units_cohort, unit):
        with pytest.raises(ValueError, match="unknown unit"):
            analysis.aggregate(units_cohort, unit)

    def test_any_day_in_the_data_is_a_unit(self, cohort_df):
        # Not limited to days 0, 7 and 14.
        df = cohort_df(
            [
                ("s1", "yes", 0, "pop_a", 10.0),
                ("s1", "yes", 21, "pop_a", 30.0),
            ]
        )
        out = analysis.aggregate(df, "day_21")
        assert out["observation_id"].tolist() == ["s1_d21"]

    def test_day_not_in_the_data_is_empty(self, units_cohort):
        assert analysis.aggregate(units_cohort, "day_21").empty

    @pytest.mark.parametrize("unit", ALL_UNITS)
    def test_columns(self, units_cohort, unit):
        out = analysis.aggregate(units_cohort, unit)
        assert list(out.columns) == [
            "observation_id",
            "response",
            "population",
            "percentage",
        ]


class TestUnits:
    def test_standard_cohort(self, units_cohort):
        assert analysis.units(units_cohort) == {
            "subject_mean": "Per-subject mean (days 0, 7, 14)",
            "sample": "All samples, pooled",
            "day_0": "Day 0 only",
            "day_7": "Day 7 only",
            "day_14": "Day 14 only",
        }

    def test_days_come_from_the_data_in_numeric_order(self, cohort_df):
        df = cohort_df(
            [
                ("s1", "yes", 21, "pop_a", 1.0),
                ("s1", "yes", 3, "pop_a", 1.0),
                ("s1", "yes", 0, "pop_a", 1.0),
            ]
        )
        out = analysis.units(df)
        assert list(out) == ["subject_mean", "sample", "day_0", "day_3", "day_21"]
        assert out["subject_mean"] == "Per-subject mean (days 0, 3, 21)"

    def test_empty_cohort_has_no_day_units(self, cohort_df):
        assert list(analysis.units(cohort_df([]))) == ["subject_mean", "sample"]

    def test_every_unit_aggregates(self, units_cohort):
        for unit in analysis.units(units_cohort):
            assert not analysis.aggregate(units_cohort, unit).empty

    @pytest.mark.parametrize(
        "unit, day", [("day_0", 0), ("day_21", 21), ("sample", None), ("day_x", None)]
    )
    def test_unit_day(self, unit, day):
        assert analysis.unit_day(unit) == day

    @pytest.mark.parametrize(
        "days, text", [([0], "day 0"), ([0, 7, 14], "days 0, 7, 14")]
    )
    def test_format_days(self, days, text):
        assert analysis.format_days(days) == text


# ---------------------------------------------------------------------------
# 2.5 analyze: correction family
# ---------------------------------------------------------------------------


@pytest.fixture
def family_cohort(cohort_df):
    """pop_a fully separated on day 0 (p = 2/252); everything else interleaved."""
    rows = []
    separated = {"yes": [6, 7, 8, 9, 10], "no": [1, 2, 3, 4, 5]}
    interleaved = {"yes": [1, 3, 5, 7, 9], "no": [2, 4, 6, 8, 10]}
    for response in ("yes", "no"):
        for i in range(5):
            subject = f"{response}{i}"
            for day in DAYS:
                a = separated if day == 0 else interleaved
                rows.append((subject, response, day, "pop_a", float(a[response][i])))
                rows.append(
                    (subject, response, day, "pop_b", float(interleaved[response][i]))
                )
    return cohort_df(rows)


class TestAnalyze:
    @pytest.mark.parametrize("unit", ["sample", "subject_mean"])
    def test_family_is_the_unit_alone(self, family_cohort, unit):
        raw = analysis.compare_groups(analysis.aggregate(family_cohort, unit))
        out = analysis.analyze(family_cohort, unit).set_index("population")
        expected = dict(zip(raw["population"], reference_bh(raw["p_value"])))
        for population, q in expected.items():
            assert out.at[population, "q_value"] == pytest.approx(q)

    @pytest.mark.parametrize("unit", DAY_UNITS)
    def test_single_day_corrected_over_all_days(self, family_cohort, unit):
        per_day = {
            u: analysis.compare_groups(analysis.aggregate(family_cohort, u))
            for u in DAY_UNITS
        }
        combined = pd.concat(
            [r.assign(unit=u) for u, r in per_day.items()], ignore_index=True
        )
        combined["q"] = reference_bh(combined["p_value"])
        expected = combined[combined["unit"] == unit].set_index("population")["q"]

        out = analysis.analyze(family_cohort, unit).set_index("population")["q_value"]
        assert len(out) == 2
        for population in expected.index:
            assert out[population] == pytest.approx(expected[population])

    def test_family_is_the_days_in_the_cohort(self, family_cohort):
        # Drop day 14: day 0 is corrected over 2 days x 2 populations = 4 tests.
        two_days = family_cohort[family_cohort["time_from_treatment_start"] != 14]
        out = analysis.analyze(two_days, "day_0").set_index("population")
        assert out.at["pop_a", "q_value"] == pytest.approx(2 / 252 * 4)

    def test_requested_day_missing_from_cohort(self, family_cohort):
        out = analysis.analyze(family_cohort, "day_21")
        assert out.empty
        assert list(out.columns) == analysis.RESULT_COLUMNS

    def test_day_0_differs_from_correcting_day_0_alone(self, family_cohort):
        day_0_only = analysis.add_q_values(
            analysis.compare_groups(analysis.aggregate(family_cohort, "day_0"))
        ).set_index("population")
        out = analysis.analyze(family_cohort, "day_0").set_index("population")
        # pop_a, p = 2/252, is the smallest of 6 tests: q = p * 6, not p * 2.
        assert day_0_only.at["pop_a", "q_value"] == pytest.approx(2 / 252 * 2)
        assert out.at["pop_a", "q_value"] == pytest.approx(2 / 252 * 6)

    @pytest.mark.parametrize("unit", ALL_UNITS)
    def test_sorted_with_result_columns(self, family_cohort, unit):
        out = analysis.analyze(family_cohort, unit)
        assert list(out.columns) == analysis.RESULT_COLUMNS
        assert out["p_value"].is_monotonic_increasing
        assert list(out.index) == list(range(len(out)))

    def test_sorted_by_p_not_by_name(self, cohort_df):
        # Alphabetically "a_mixed" comes first, but "z_separated" has the
        # smaller p-value, so it must come first.
        yes, no = [6, 7, 8, 9, 10], [1, 2, 3, 4, 5]
        mixed_yes, mixed_no = [1, 3, 5, 7, 9], [2, 4, 6, 8, 10]
        rows = []
        for i in range(5):
            rows.append((f"y{i}", "yes", 0, "z_separated", float(yes[i])))
            rows.append((f"n{i}", "no", 0, "z_separated", float(no[i])))
            rows.append((f"y{i}", "yes", 0, "a_mixed", float(mixed_yes[i])))
            rows.append((f"n{i}", "no", 0, "a_mixed", float(mixed_no[i])))
        out = analysis.analyze(cohort_df(rows), "sample")
        assert out["population"].tolist() == ["z_separated", "a_mixed"]


# ---------------------------------------------------------------------------
# 2.6 Degenerate data (behavior found by running it, then pinned)
# ---------------------------------------------------------------------------


class TestDegenerate:
    def test_all_values_tied(self, groups_df):
        # scipy 1.13 returns p = 1.0 (not NaN) when every value is tied.
        df = analysis.aggregate(groups_df([20.0] * 4, [20.0] * 4), "sample")
        out = analysis.add_q_values(analysis.compare_groups(df))
        assert out.loc[0, "p_value"] == 1.0
        assert out.loc[0, "effect_size"] == 0.0
        assert not out.loc[0, "significant"]

    def test_one_observation_per_group(self, groups_df):
        df = analysis.aggregate(groups_df([1.0], [2.0]), "sample")
        out = analysis.add_q_values(analysis.compare_groups(df))
        assert out.loc[0, "p_value"] == 1.0
        assert not out.loc[0, "significant"]

    def test_nan_percentage_never_reaches_the_test(self, groups_df):
        df = groups_df([6, 7, 8, 9, 10, float("nan")], [1, 2, 3, 4, 5])
        out = analysis.analyze(df, "sample")
        assert out["p_value"].notna().all()
        assert out.loc[0, "n_responders"] == 5

    @pytest.mark.parametrize("unit", ALL_UNITS)
    def test_empty_cohort(self, cohort_df, unit):
        out = analysis.analyze(cohort_df([]), unit)
        assert out.empty
        assert list(out.columns) == analysis.RESULT_COLUMNS


# ---------------------------------------------------------------------------
# 2.7 CLI
# ---------------------------------------------------------------------------


class FakePath:
    def __init__(self, exists):
        self._exists = exists

    def exists(self):
        return self._exists

    def __str__(self):
        return "/fake/cell-count.db"


class FakeConnection:
    def close(self):
        pass


@pytest.fixture
def cli(monkeypatch, family_cohort):
    calls = []

    def run(*argv, exists=True, cohort=None):
        data = family_cohort if cohort is None else cohort
        monkeypatch.setattr(config, "DB_PATH", FakePath(exists))
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: FakeConnection())

        def fake_load_cohort(conn, condition, treatment, sample_type):
            calls.append((condition, treatment, sample_type))
            return data

        monkeypatch.setattr(analysis, "load_cohort", fake_load_cohort)
        monkeypatch.setattr(sys, "argv", ["analysis.py", *argv])
        analysis.main()

    return run, calls


class TestCli:
    def test_missing_database(self, cli):
        run, calls = cli
        with pytest.raises(SystemExit, match="make pipeline"):
            run(exists=False)
        assert calls == []

    def test_cohort_without_both_groups(self, cli, cohort_df):
        run, _ = cli
        healthy = cohort_df([("h0", None, 0, "pop_a", 10.0)])
        with pytest.raises(SystemExit, match="both responders and non-responders"):
            run("--condition", "healthy", "--treatment", "none", cohort=healthy)

    def test_default_run_prints_every_unit(self, cli, capsys, family_cohort):
        run, calls = cli
        run()
        printed = capsys.readouterr().out
        for label in analysis.units(family_cohort).values():
            assert f"== {label}" in printed
        assert "== Day 14 only" in printed
        assert calls == [("melanoma", "miraclib", "PBMC")]

    def test_arguments_reach_load_cohort(self, cli):
        run, calls = cli
        run("--condition", "carcinoma", "--treatment", "phauximab")
        assert calls == [("carcinoma", "phauximab", "PBMC")]
