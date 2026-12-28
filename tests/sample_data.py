"""A small, hand-designed dataset for the SQL and dashboard tests.

It is loaded by load_data's own insert_rows into an in-memory database, so the
tests also run the real schema and loader. Every expected number in
test_sql.py and test_pages.py can be worked out from the table below.

Comparable cohorts (both response groups present):
    carcinoma / phauximab / WB      s6 yes, s7 no
    melanoma  / miraclib  / PBMC    s1 yes, s2 no
    melanoma  / miraclib  / WB      s3 yes, s4 no
Not comparable:
    melanoma  / phauximab / PBMC    s5 yes only
    healthy   / none      / PBMC    h1, untreated (response NULL)

Melanoma has miraclib in two sample types, which is what made the Part 3
treatment list repeat itself before cohort_options deduplicated it.
"""

POPULATIONS = ("b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte")

# Every sample has these counts (total 200: 5%, 10%, 15%, 20%, 50%) except
# ALL_ZERO_SAMPLE, whose counts are all 0, so its percentages are NULL.
COUNTS = (10, 20, 30, 40, 100)
PERCENTAGES = {"b_cell": 5.0, "cd8_t_cell": 10.0, "cd4_t_cell": 15.0, "nk_cell": 20.0, "monocyte": 50.0}
ALL_ZERO_SAMPLE = "s1_d14"

# subject, project, condition, age, sex, treatment, response, sample type, days
SUBJECTS = [
    ("s1", "prj1", "melanoma", 50, "M", "miraclib", "yes", "PBMC", (0, 7, 14)),
    ("s2", "prj1", "melanoma", 60, "F", "miraclib", "no", "PBMC", (0, 7, 14)),
    ("s3", "prj2", "melanoma", 55, "F", "miraclib", "yes", "WB", (0, 7, 14)),
    ("s4", "prj2", "melanoma", 45, "M", "miraclib", "no", "WB", (0, 7, 14)),
    ("s5", "prj2", "melanoma", 40, "M", "phauximab", "yes", "PBMC", (0, 7, 14)),
    ("s6", "prj1", "carcinoma", 70, "F", "phauximab", "yes", "WB", (0, 7)),
    ("s7", "prj1", "carcinoma", 65, "M", "phauximab", "no", "WB", (0, 7)),
    ("h1", "prj3", "healthy", 30, "F", "none", "", "PBMC", (0,)),
]

N_SUBJECTS = len(SUBJECTS)  # 8
N_SAMPLES = sum(len(days) for *_, days in SUBJECTS)  # 20

HEADER = (
    "project", "subject", "condition", "age", "sex", "treatment", "response",
    "sample", "sample_type", "time_from_treatment_start", *POPULATIONS,
)


def csv_rows():
    """The dataset as CSV rows (header first), in cell-count.csv's format."""
    yield HEADER
    for subject, project, condition, age, sex, treatment, response, sample_type, days in SUBJECTS:
        for day in days:
            sample = f"{subject}_d{day}"
            counts = (0,) * len(POPULATIONS) if sample == ALL_ZERO_SAMPLE else COUNTS
            yield (
                project, subject, condition, age, sex, treatment, response,
                sample, sample_type, day, *counts,
            )
