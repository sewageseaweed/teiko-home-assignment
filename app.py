"""Streamlit dashboard for cell-count.db.

Part 2 tab: what is the frequency of each cell type in each sample? One row
per (sample, population), with the sample's total cell count and the
population's share of it as a percentage. Populations are read from the
database, not hardcoded, so a population added to the CSV appears here with no
code change.

Part 3 tab: do population frequencies differ between responders and
non-responders, for a condition and treatment the user chooses (PBMC samples)?
The statistics live in analysis.py; this file only displays them.

Part 4 tab: for a subset chosen by project, condition, treatment, sample
type and time from treatment start, how many samples come from each project,
and how many subjects are responders and of each sex? The queries live in
subset.py.

Usage:
    python load_data.py      # build cell-count.db first (or: make pipeline)
    streamlit run app.py     # or: make dashboard
"""

import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import analysis
import frequencies
import subset

DB_PATH = Path(__file__).parent / "cell-count.db"


@st.cache_data
def load_frequencies(db_mtime: float) -> pd.DataFrame:
    """The Part 2 table, from frequencies.py: the same definition of relative
    frequency that Part 3 uses. db_mtime is only a cache key: when
    load_data.py rebuilds the database, its mtime changes and the query runs
    again."""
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


def render_data_overview() -> None:
    """Part 2: frequency of each cell type in each sample."""
    st.header("Cell type frequency per sample")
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


@st.cache_data
def load_comparable_cohorts(db_mtime: float) -> pd.DataFrame:
    """The (condition, treatment) pairs with both response groups in PBMC
    samples: the choices in the Part 3 selectors. db_mtime is only a cache key."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return analysis.list_comparable_cohorts(conn)
    finally:
        conn.close()


@st.cache_data
def load_cohort_cached(db_mtime: float, condition: str, treatment: str) -> pd.DataFrame:
    """One Part 3 cohort, PBMC samples. db_mtime is only a cache key."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return analysis.load_cohort(
            conn, condition, treatment, analysis.COHORT["sample_type"]
        )
    finally:
        conn.close()


# Fixed colors per group, the same in every panel: categorical slots 1 and 2
# of the validated default palette (blue, orange).
GROUP_LABELS = {"yes": "Responder", "no": "Non-responder"}
GROUP_ORDER = ["Responder", "Non-responder"]
GROUP_COLORS = ["#257de0", "#f47230"]


def default_index(options: list, value: str):
    """Position of value in options, for a selectbox default; None (an empty
    box) if the database doesn't have it."""
    return options.index(value) if value in options else None


def render_statistical_analysis() -> None:
    """Part 3: responders vs non-responders for a chosen condition and
    treatment, PBMC samples. Every chart, table and finding below the
    selectors is computed from the chosen cohort."""
    st.header("Responders vs non-responders")

    db_mtime = DB_PATH.stat().st_mtime
    cohorts = load_comparable_cohorts(db_mtime)
    if cohorts.empty:
        st.warning("No cohort in the database has both responders and non-responders.")
        return

    # Defaults to the assignment's cohort (analysis.COHORT: melanoma,
    # miraclib); the user can pick any other comparable pair. Treatment
    # choices depend on the condition, so only comparable pairs can be chosen.
    # If the database has no such cohort, the box starts empty instead.
    col_condition, col_treatment, _ = st.columns([1, 1, 2])
    conditions = sorted(cohorts["condition"].unique())
    condition = col_condition.selectbox(
        "Condition",
        options=conditions,
        index=default_index(conditions, analysis.COHORT["condition"]),
        placeholder="Choose a condition",
    )
    treatments = sorted(cohorts.loc[cohorts["condition"] == condition, "treatment"])
    treatment = col_treatment.selectbox(
        "Treatment",
        options=treatments,
        index=default_index(treatments, analysis.COHORT["treatment"]),
        placeholder="Choose a treatment" if condition else "Choose a condition first",
        disabled=condition is None,
    )
    if condition is None or treatment is None:
        st.info(
            "Choose a condition and a treatment to compare responders and "
            "non-responders. Only conditions and treatments with both "
            "response groups are listed (healthy subjects are untreated)."
        )
        return

    cohort = load_cohort_cached(db_mtime, condition, treatment)
    n_subjects = cohort["subject_id"].nunique()
    n_samples = cohort["sample_id"].nunique()

    st.markdown(
        f"**Cohort:** {condition} patients treated with {treatment}, "
        f"{analysis.COHORT['sample_type']} samples "
        f"only ({n_subjects:,} subjects, {n_samples:,} samples). Each population's "
        "relative frequency is compared between responders and non-responders "
        "with a two-sided Mann–Whitney U test. A population is marked significant "
        f"at p < {analysis.ALPHA}; the q-value is the Benjamini–Hochberg "
        "FDR-corrected p-value."
    )

    unit = st.radio(
        "Observation unit",
        options=list(analysis.UNITS),
        format_func=analysis.UNITS.get,
        horizontal=True,
        help=(
            "Each subject has three samples (days 0, 7 and 14). The per-subject "
            "mean gives one value per patient, so a patient isn't counted three "
            "times. Pooling all samples treats them as independent, which makes "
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
    """One box plot panel per population, each with its own y-axis.

    Panel titles carry the p-value, with * when significant, so the chart and
    the table can't disagree."""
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
    """The results table, sorted by p-value, with significant rows highlighted."""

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
    """Findings written from the results table, then the caveats. The caveats
    that depend on the data (multiple testing, effect size, timing) are
    computed for the chosen cohort, not written for one cohort."""
    significant = results[results["significant"]]
    if significant.empty:
        st.markdown(
            f"No population differs significantly between responders and "
            f"non-responders (all p ≥ {analysis.ALPHA})."
        )
    for row in significant.itertuples():
        direction = "higher" if row.median_diff > 0 else "lower"
        st.markdown(
            f"- **{row.population}** differs significantly between responders and "
            f"non-responders ({format_p(row.p_value)}), {direction} in responders "
            f"(median {row.median_responders:.2f}% vs "
            f"{row.median_non_responders:.2f}%, effect size "
            f"{row.effect_size:+.3f})."
        )

    caveats = [
        "**Repeated measures.** Each subject has three samples. The per-subject "
        "mean is the primary result; pooling all samples counts each patient "
        "three times and overstates significance.",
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
    if unit in analysis.TIMEPOINT_UNITS:
        caveats.insert(
            2,
            "**Timepoints.** q-values for a single day are corrected over all "
            "three days' tests together.",
        )
    st.markdown("\n".join(f"- {c}" for c in caveats))


def format_p(p: float) -> str:
    """p-value for text: three decimals, or p < 0.001 when it would show 0.000."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# Rank-biserial correlation below this is conventionally a small effect
# (0.1 to 0.3 small, 0.3 to 0.5 medium, above 0.5 large).
SMALL_EFFECT = 0.3


def effect_size_caveat(results: pd.DataFrame) -> str:
    """How big the largest difference is, so a significant p-value isn't read
    as a large effect."""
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
    """Whether each significant population already differs at day 0, before
    treatment has had an effect."""
    framing = "These are differences between the groups, not predictors of response."
    if significant.empty or unit == "day_0":
        return f"**Timing.** {framing}"
    day_0 = analysis.analyze(cohort, "day_0").set_index("population")
    parts = []
    for population in significant["population"]:
        if population not in day_0.index:
            continue
        p = day_0.at[population, "p_value"]
        if p < analysis.ALPHA:
            parts.append(f"{population} already differs at day 0 ({format_p(p)})")
        else:
            parts.append(
                f"{population} does not differ at day 0 ({format_p(p)}), so the "
                "difference appears on treatment"
            )
    if not parts:
        return f"**Timing.** {framing}"
    return f"**Timing.** {'; '.join(parts)}. {framing}"


@st.cache_data
def load_filter_options(db_mtime: float, filter_names: tuple) -> dict:
    """The Part 4 filter choices, from the data. db_mtime and filter_names are
    only cache keys. st.cache_data keys on this function's own source, not on
    subset.py, so without filter_names a filter added to subset.FILTERS would
    get options cached before it existed (KeyError in the widget loop)."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return subset.list_filter_options(conn)
    finally:
        conn.close()


@st.cache_data
def load_subset_cached(db_mtime: float, filters: tuple) -> tuple:
    """(samples, summary) for one Part 4 selection. filters is a tuple of
    (name, values tuple) pairs so it can be hashed; db_mtime is only a cache
    key."""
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
    """Part 4: choose a subset of samples, then count samples per project and
    subjects by response and by sex. The queries live in subset.py."""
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


main()
