"""Streamlit dashboard for cell-count.db.

Part 2 tab: what is the frequency of each cell type in each sample? One row
per (sample, population), with the sample's total cell count and the
population's share of it as a percentage. Populations are read from the
database, not hardcoded, so a population added to the CSV appears here with no
code change.

Part 3 tab: do population frequencies differ between responders and
non-responders (melanoma, miraclib, PBMC)? The statistics live in analysis.py;
this file only displays them.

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
    st.title("Cell count analysis")

    if not DB_PATH.exists():
        st.error(
            f"Database not found at {DB_PATH}. "
            "Build it first with `make pipeline` (or `python load_data.py`)."
        )
        st.stop()

    overview_tab, stats_tab = st.tabs(
        ["Part 2 Initial Analysis - Data Overview", "Part 3 Statistical Analysis"]
    )

    with overview_tab:
        render_data_overview()

    with stats_tab:
        render_statistical_analysis()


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
def load_cohort_cached(db_mtime: float) -> pd.DataFrame:
    """The Part 3 cohort (see analysis.COHORT). db_mtime is only a cache key."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        return analysis.load_cohort(conn)
    finally:
        conn.close()


# Fixed colors per group, the same in every panel: categorical slots 1 and 2
# of the validated default palette (blue, orange).
GROUP_LABELS = {"yes": "Responder", "no": "Non-responder"}
GROUP_ORDER = ["Responder", "Non-responder"]
GROUP_COLORS = ["#257de0", "#f47230"]


def render_statistical_analysis() -> None:
    """Part 3: responders vs non-responders, melanoma + miraclib, PBMC samples."""
    st.header("Responders vs non-responders")

    cohort = load_cohort_cached(DB_PATH.stat().st_mtime)
    n_subjects = cohort["subject_id"].nunique()
    n_samples = cohort["sample_id"].nunique()

    st.markdown(
        f"**Cohort:** {analysis.COHORT['condition']} patients treated with "
        f"{analysis.COHORT['treatment']}, {analysis.COHORT['sample_type']} samples "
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
    render_findings(results, unit)


def boxplots(data: pd.DataFrame, results: pd.DataFrame) -> alt.FacetChart:
    """One box plot panel per population, each with its own y-axis.

    Panel titles carry the p-value, with * when significant, so the chart and
    the table can't disagree."""
    titles = {
        row.population: f"{row.population}  p = {row.p_value:.3f}"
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


def render_findings(results: pd.DataFrame, unit: str) -> None:
    """Findings written from the results table, then the fixed caveats."""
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
            f"non-responders (p = {row.p_value:.3f}), {direction} in responders "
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
            else "Check the q-value column: only populations that survive "
            "FDR correction are robust to testing several populations at once."
        ),
        "**Effect size.** The differences are small (effect sizes near 0, a "
        "fraction of a percentage point in the median). A large cohort can "
        "detect differences too small to matter clinically.",
        "**Timing.** The difference is not present at day 0; it appears on "
        "treatment. These are differences between the groups, not predictors "
        "of response.",
    ]
    if unit in analysis.TIMEPOINT_UNITS:
        caveats.insert(
            2,
            "**Timepoints.** q-values for a single day are corrected over all "
            "three days' tests together.",
        )
    st.markdown("\n".join(f"- {c}" for c in caveats))


main()
