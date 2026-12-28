"""Streamlit dashboard for cell-count.db.

Usage:
    python load_data.py      # build cell-count.db first (or: make pipeline)
    streamlit run app.py     # or: make dashboard
"""

import re
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

import analysis
import frequencies
import subset
from config import DB_PATH


@st.cache_data
def load_frequencies(db_mtime: float) -> pd.DataFrame:
    # Read-only: the app must never write to the database.
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return frequencies.load_frequencies(conn)
    finally:
        conn.close()


def main() -> None:
    st.set_page_config(page_title="Cell type frequency per sample", layout="wide")
    st.title("Cell count analysis")

    if not DB_PATH.exists():
        st.error(
            f"Database not found at {DB_PATH}. "
            "Build it first with `make pipeline` (or `python load_data.py`)."
        )
        st.stop()

    overview_tab, stats_tab, subset_tab = st.tabs(
        [
            "Part 2 Initial Analysis - Data Overview",
            "Part 3 Statistical Analysis",
            "Part 4 Data Subset Analysis",
        ]
    )

    with overview_tab:
        render_data_overview()

    with stats_tab:
        render_statistical_analysis()

    with subset_tab:
        render_subset_analysis()


def natural_key(value: str) -> list:
    """Sort key that orders embedded numbers by value: sbj2 before sbj10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def filter_frequencies(
    df: pd.DataFrame, samples=(), subjects=(), populations=()
) -> pd.DataFrame:
    """Rows of the Part 2 table for the chosen samples, subjects and
    populations. A blank filter means all values, and the filters combine (a
    row must match all of them). Only rows are removed: total_count and
    percentage were computed over every population in the sample, so they
    don't change."""
    mask = pd.Series(True, index=df.index)
    if samples:
        mask &= df["sample"].isin(samples)
    if subjects:
        mask &= df["subject"].isin(subjects)
    if populations:
        mask &= df["population"].isin(populations)
    return df[mask]


def render_data_overview() -> None:
    st.header("Cell type frequency per sample")
    df = load_frequencies(DB_PATH.stat().st_mtime)

    col_sample, col_subject, col_population = st.columns(3)
    samples = col_sample.multiselect(
        "Sample",
        options=sorted(df["sample"].unique(), key=natural_key),
        placeholder="All samples",
        key="overview_sample",
    )
    subjects = col_subject.multiselect(
        "Subject",
        options=sorted(df["subject"].unique(), key=natural_key),
        placeholder="All subjects",
        key="overview_subject",
    )
    populations = col_population.multiselect(
        "Population",
        options=sorted(df["population"].unique()),
        placeholder="All populations",
        key="overview_population",
    )
    shown = filter_frequencies(df, samples, subjects, populations)
    st.caption(
        f"Showing {len(shown):,} of {len(df):,} rows. A blank filter includes every "
        "value. Percentages are always of the sample's total over all populations, "
        "so filtering populations doesn't change them."
    )

    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_config={
            "sample": st.column_config.TextColumn("sample"),
            "subject": st.column_config.TextColumn("subject"),
            "total_count": st.column_config.NumberColumn("total_count", format="%d"),
            "population": st.column_config.TextColumn("population"),
            "count": st.column_config.NumberColumn("count", format="%d"),
            "percentage": st.column_config.NumberColumn("percentage", format="%.2f%%"),
        },
    )


@st.cache_data
def load_comparable_cohorts(db_mtime: float) -> pd.DataFrame:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return analysis.list_comparable_cohorts(conn)
    finally:
        conn.close()


@st.cache_data
def load_cohort_cached(
    db_mtime: float, condition: str, treatment: str, sample_type: str
) -> pd.DataFrame:
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return analysis.load_cohort(conn, condition, treatment, sample_type)
    finally:
        conn.close()


#  blue/orange for responder/non-responder.
GROUP_LABELS = {"yes": "Responder", "no": "Non-responder"}
GROUP_ORDER = ["Responder", "Non-responder"]
GROUP_COLORS = ["#257de0", "#f47230"]


def cohort_options(cohorts: pd.DataFrame, column: str, **selected) -> list:
    """The distinct values of column among the comparable cohorts that match
    the choices already made, sorted. cohorts has one row per (condition,
    treatment, sample type), so a column repeats across the later columns'
    values and must be deduplicated."""
    mask = pd.Series(True, index=cohorts.index)
    for name, value in selected.items():
        mask &= cohorts[name] == value
    return sorted(cohorts.loc[mask, column].unique())


def default_index(options: list, value: str):
    return options.index(value) if value in options else None


def render_statistical_analysis() -> None:
    st.header("Responders vs non-responders")

    db_mtime = DB_PATH.stat().st_mtime
    cohorts = load_comparable_cohorts(db_mtime)
    if cohorts.empty:
        st.warning("No cohort in the database has both responders and non-responders.")
        return

    # Defaults to the assignment's cohort (analysis.COHORT: melanoma,
    # miraclib, PBMC); the user can pick any other comparable combination.
    # Each box's choices depend on the boxes before it, so only comparable
    # combinations can be chosen. A default the database doesn't have leaves
    # its box empty instead.
    col_condition, col_treatment, col_sample_type, _ = st.columns([1, 1, 1, 1])
    conditions = cohort_options(cohorts, "condition")
    condition = col_condition.selectbox(
        "Condition",
        options=conditions,
        index=default_index(conditions, analysis.COHORT["condition"]),
        placeholder="Choose a condition",
    )
    treatments = cohort_options(cohorts, "treatment", condition=condition)
    treatment = col_treatment.selectbox(
        "Treatment",
        options=treatments,
        index=default_index(treatments, analysis.COHORT["treatment"]),
        placeholder="Choose a treatment" if condition else "Choose a condition first",
        disabled=condition is None,
    )
    sample_types = cohort_options(
        cohorts, "sample_type", condition=condition, treatment=treatment
    )
    sample_type = col_sample_type.selectbox(
        "Sample type",
        options=sample_types,
        index=default_index(sample_types, analysis.COHORT["sample_type"]),
        placeholder="Choose a sample type" if treatment else "Choose a treatment first",
        disabled=treatment is None,
    )
    if condition is None or treatment is None or sample_type is None:
        st.info(
            "Choose a condition, a treatment and a sample type to compare "
            "responders and non-responders. Only combinations with both "
            "response groups are listed (healthy subjects are untreated)."
        )
        return

    cohort = load_cohort_cached(db_mtime, condition, treatment, sample_type)
    n_subjects = cohort["subject_id"].nunique()
    n_samples = cohort["sample_id"].nunique()
    days = analysis.timepoints(cohort)
    max_samples = cohort.groupby("subject_id")["sample_id"].nunique().max()

    st.markdown(
        f"**Cohort:** {condition} patients treated with {treatment}, "
        f"{sample_type} samples "
        f"only ({n_subjects:,} subjects, {n_samples:,} samples). Each population's "
        "relative frequency is compared between responders and non-responders "
        "with a two-sided Mann–Whitney U test. A population is marked significant "
        f"at p < {analysis.ALPHA}; the q-value is the Benjamini–Hochberg "
        "FDR-corrected p-value."
    )

    units = analysis.units(cohort)
    unit = st.radio(
        "Observation unit",
        options=list(units),
        format_func=units.get,
        horizontal=True,
        help=(
            f"Each subject has up to {max_samples} samples "
            f"({analysis.format_days(days)}). The per-subject mean gives one "
            "value per patient, so a patient isn't counted more than once. "
            "Pooling all samples treats them as independent, which makes "
            "p-values too small."
        ),
    )

    data = analysis.aggregate(cohort, unit)
    results = analysis.analyze(cohort, unit)

    unit_noun = "subjects" if unit == "subject_mean" else "samples"
    observations = data.drop_duplicates("observation_id")["response"].value_counts()
    col_yes, col_no, _ = st.columns([1, 1, 3])
    col_yes.metric(f"Responders ({unit_noun})", f"{observations.get('yes', 0):,}")
    col_no.metric(f"Non-responders ({unit_noun})", f"{observations.get('no', 0):,}")

    st.subheader("Relative frequency by response")
    st.altair_chart(boxplots(data, results), use_container_width=False)

    st.subheader("Test results")
    render_results_table(results)

    st.subheader("Findings")
    render_findings(cohort, results, unit)


def boxplots(data: pd.DataFrame, results: pd.DataFrame) -> alt.FacetChart:
    titles = {
        row.population: f"{row.population}  {format_p(row.p_value)}"
        + (" *" if row.significant else "")
        for row in results.itertuples()
    }
    plot_df = data.assign(
        group=data["response"].map(GROUP_LABELS),
        panel=data["population"].map(titles),
    )
    panel_order = [titles[p] for p in sorted(titles)]

    return (
        alt.Chart(plot_df)
        .mark_boxplot(size=36, extent=1.5, outliers={"size": 10, "opacity": 0.5})
        .encode(
            x=alt.X(
                "group:N",
                sort=GROUP_ORDER,
                title=None,
                axis=alt.Axis(labelAngle=0, labels=False, ticks=False),
            ),
            y=alt.Y(
                "percentage:Q",
                title="Relative frequency (%)",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "group:N",
                sort=GROUP_ORDER,
                scale=alt.Scale(domain=GROUP_ORDER, range=GROUP_COLORS),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(width=150, height=320)
        .facet(
            column=alt.Column(
                "panel:N",
                sort=panel_order,
                title=None,
                header=alt.Header(labelFontSize=12, labelFontWeight="bold"),
            )
        )
        .resolve_scale(y="independent")
    )


def render_results_table(results: pd.DataFrame) -> None:
    def highlight(row: pd.Series) -> list:
        style = "background-color: rgba(37, 125, 224, 0.15)" if row["significant"] else ""
        return [style] * len(row)

    st.dataframe(
        results.style.apply(highlight, axis=1),
        hide_index=True,
        width="stretch",
        column_config={
            "population": st.column_config.TextColumn("population"),
            "n_responders": st.column_config.NumberColumn("n responders", format="%d"),
            "n_non_responders": st.column_config.NumberColumn(
                "n non-responders", format="%d"
            ),
            "median_responders": st.column_config.NumberColumn(
                "median responders", format="%.2f%%"
            ),
            "median_non_responders": st.column_config.NumberColumn(
                "median non-responders", format="%.2f%%"
            ),
            "median_diff": st.column_config.NumberColumn(
                "median diff (pp)",
                format="%+.2f",
                help="Responders minus non-responders, in percentage points.",
            ),
            "effect_size": st.column_config.NumberColumn(
                "effect size",
                format="%+.3f",
                help=(
                    "Rank-biserial correlation, from -1 to 1. Positive means "
                    "responders tend to be higher. Near 0 means the groups "
                    "overlap almost completely."
                ),
            ),
            "p_value": st.column_config.NumberColumn("p-value", format="%.4f"),
            "q_value": st.column_config.NumberColumn(
                "q-value (BH)",
                format="%.4f",
                help="Benjamini–Hochberg FDR-corrected p-value.",
            ),
            "significant": st.column_config.CheckboxColumn(
                f"p < {analysis.ALPHA}"
            ),
            "fdr_significant": st.column_config.CheckboxColumn(
                "survives FDR correction"
            ),
        },
    )


def render_findings(cohort: pd.DataFrame, results: pd.DataFrame, unit: str) -> None:
    significant = results[results["significant"]]
    if significant.empty:
        st.markdown(
            f"No population differs significantly between responders and "
            f"non-responders (all p ≥ {analysis.ALPHA})."
        )
    for row in significant.itertuples():
        direction = "higher" if row.effect_size > 0 else "lower"
        st.markdown(
            f"- **{row.population}** differs significantly between responders and "
            f"non-responders ({format_p(row.p_value)}), {direction} in responders "
            f"(median {row.median_responders:.2f}% vs "
            f"{row.median_non_responders:.2f}%, effect size "
            f"{row.effect_size:+.3f})."
        )

    caveats = [
        "**Repeated measures.** Each subject has a sample at several timepoints. "
        "The per-subject mean is the primary result; pooling all samples counts "
        "each patient once per sample and overstates significance.",
        "**Multiple testing.** "
        + (
            "No population survives Benjamini–Hochberg FDR correction (q < "
            f"{analysis.ALPHA})."
            if not results["fdr_significant"].any()
            else "Surviving Benjamini–Hochberg FDR correction (q < "
            f"{analysis.ALPHA}): "
            + ", ".join(results.loc[results["fdr_significant"], "population"])
            + ". Populations with p < "
            f"{analysis.ALPHA} but not q < {analysis.ALPHA} are weaker evidence, "
            "because several populations are tested at once."
        ),
        effect_size_caveat(results),
        timing_caveat(cohort, significant, unit),
    ]
    if analysis.unit_day(unit) is not None:
        caveats.insert(
            2,
            "**Timepoints.** q-values for a single day are corrected over every "
            "day's tests together.",
        )
    st.markdown("\n".join(f"- {c}" for c in caveats))


def format_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# Rank-biserial correlation below this is conventionally a small effect
# (0.1 to 0.3 small, 0.3 to 0.5 medium, above 0.5 large).
SMALL_EFFECT = 0.3


def effect_size_caveat(results: pd.DataFrame) -> str:
    if results.empty:
        return "**Effect size.** No populations to compare."
    largest = results.loc[results["effect_size"].abs().idxmax()]
    text = (
        f"**Effect size.** The largest difference is in {largest.population} "
        f"(effect size {largest.effect_size:+.3f}, median difference "
        f"{largest.median_diff:+.2f} percentage points)."
    )
    if abs(largest.effect_size) < SMALL_EFFECT:
        text += (
            f" All differences are small (effect size under {SMALL_EFFECT}). "
            "A large cohort can detect differences "
            "too small to matter clinically."
        )
    return text


def timing_caveat(cohort: pd.DataFrame, significant: pd.DataFrame, unit: str) -> str:
    """Whether each significant difference is already there at baseline. A
    cohort with no baseline samples gets the framing sentence only."""
    framing = "These are differences between the groups, not predictors of response."
    baseline_unit = analysis.day_unit(analysis.BASELINE_DAY)
    if significant.empty or unit == baseline_unit:
        return f"**Timing.** {framing}"
    baseline = analysis.analyze(cohort, baseline_unit).set_index("population")
    day = f"day {analysis.BASELINE_DAY}"
    parts = []
    for population in significant["population"]:
        if population not in baseline.index:
            continue
        p = baseline.at[population, "p_value"]
        if p < analysis.ALPHA:
            parts.append(f"{population} already differs at {day} ({format_p(p)})")
        else:
            parts.append(
                f"{population} does not differ at {day} ({format_p(p)}), so the "
                "difference appears on treatment"
            )
    if not parts:
        return f"**Timing.** {framing}"
    return f"**Timing.** {'; '.join(parts)}. {framing}"


@st.cache_data
def load_filter_options(db_mtime: float, filter_names: tuple) -> dict:
    """filter_names is a cache key: st.cache_data doesn't see changes to subset.FILTERS."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return subset.list_filter_options(conn)
    finally:
        conn.close()


@st.cache_data
def load_subset_cached(db_mtime: float, filters: tuple) -> tuple:
    selection = dict(filters)
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return subset.load_samples(conn, selection), subset.load_summary(conn, selection)
    finally:
        conn.close()


# Part 4 filter widgets: name -> (label, placeholder shown when blank). A blank
# filter means all values, and the placeholder says so.
SUBSET_FILTER_WIDGETS = {
    "project": ("Project", "All projects"),
    "condition": ("Condition", "All conditions"),
    "treatment": ("Treatment", "All treatments"),
    "sample_type": ("Sample type", "All sample types"),
    "time_from_treatment_start": ("Time from treatment start (days)", "All timepoints"),
}

SUBSET_SUMMARIES = {
    "project": ("Samples per project", "Project"),
    "response": ("Subjects by response", "Response"),
    "sex": ("Subjects by sex", "Sex"),
}


def render_subset_analysis() -> None:
    st.header("Data subset analysis")

    db_mtime = DB_PATH.stat().st_mtime
    options = load_filter_options(db_mtime, tuple(subset.FILTERS))

    # Preselected with the assignment's subset; a blank filter means all values.
    filters = {}
    for column, (name, (label, placeholder)) in zip(
        st.columns(len(SUBSET_FILTER_WIDGETS)), SUBSET_FILTER_WIDGETS.items()
    ):
        filters[name] = column.multiselect(
            label,
            options=options[name],
            default=[v for v in subset.DEFAULT_FILTERS[name] if v in options[name]],
            placeholder=placeholder,
            key=f"subset_{name}",
        )
    st.caption("A blank filter is not applied: it includes every value.")

    samples, summary = load_subset_cached(
        db_mtime, tuple((name, tuple(values)) for name, values in filters.items())
    )
    if samples.empty:
        st.warning("No samples match these filters. Widen or clear a filter.")
        return

    rate, ratio = subset.response_rate(summary), subset.sex_ratio(summary)
    col_samples, col_subjects, col_rate, col_ratio = st.columns(4)
    col_samples.metric("Samples", f"{len(samples):,}")
    col_subjects.metric("Subjects", f"{samples['subject_id'].nunique():,}")
    col_rate.metric(
        "Response rate (treated subjects)",
        f"{rate:.1f}%" if rate is not None else "—",
        help="Responders ÷ (responders + non-responders). Untreated subjects "
        "have no response, so they are left out.",
    )
    col_ratio.metric(
        "Male-to-female ratio",
        f"{ratio:.2f} : 1" if ratio is not None else "—",
        help="Males per female, counted in subjects.",
    )

    for column, (dimension, (title, value_label)) in zip(
        st.columns(len(SUBSET_SUMMARIES)), SUBSET_SUMMARIES.items()
    ):
        column.subheader(title)
        column.dataframe(
            summary.loc[
                summary["dimension"] == dimension,
                ["label", "n_samples", "n_subjects", "pct_subjects"],
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "label": st.column_config.TextColumn(value_label),
                "n_samples": st.column_config.NumberColumn("samples", format="%d"),
                "n_subjects": st.column_config.NumberColumn("subjects", format="%d"),
                "pct_subjects": st.column_config.NumberColumn(
                    "% of subjects", format="%.1f%%"
                ),
            },
        )
    st.caption(
        "Projects answer how many samples; response and sex answer how many "
        "subjects. Each subject has a sample at up to three timepoints, so the "
        "two counts differ when more than one timepoint is selected. "
        "Percentages are of the subset's subjects."
    )

    st.subheader("Samples")
    st.dataframe(
        samples,
        hide_index=True,
        width="stretch",
        column_config={
            "sample_id": st.column_config.TextColumn("sample"),
            "subject_id": st.column_config.TextColumn("subject"),
            "sample_type": st.column_config.TextColumn("sample type"),
            "time_from_treatment_start": st.column_config.NumberColumn(
                "day", format="%d"
            ),
        },
    )
    st.download_button(
        "Download samples (CSV)",
        samples.to_csv(index=False).encode("utf-8"),
        file_name="subset-samples.csv",
        mime="text/csv",
    )


# `streamlit run app.py` runs this file as __main__, so the dashboard renders.
# Importing app (for example from a test) only defines the functions.
if __name__ == "__main__":
    main()
