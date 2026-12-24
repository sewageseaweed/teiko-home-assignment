"""Create the SQLite database and load cell-count.csv into it.

Schema (3 tables):
    subjects     one row per subject: project, condition, age, sex, treatment, response
    samples      one row per sample:  subject, sample type, time from treatment start
    cell_counts  one row per (sample, population): long format

Populations are not hardcoded. Every CSV column that isn't a subject or sample
field is treated as a population, so adding one to the CSV needs no schema or
code change.

The CSV is the source of truth, so every run rebuilds the database from it: it
is written to a temporary file and swapped in only once fully loaded. If
anything fails, the existing database is left untouched.

Usage:
    python load_data.py
"""

import csv
import os
import sqlite3
import sys
from pathlib import Path

DEFAULT_CSV = Path(__file__).parent / "cell-count.csv"
DEFAULT_DB = Path(__file__).parent / "cell-count.db"

# Subject and sample fields. Every other column in the CSV header is a cell
# population (b_cell, cd8_t_cell, ...).
METADATA_COLUMNS = (
    "project", "subject", "condition", "age", "sex", "treatment", "response",
    "sample", "sample_type", "time_from_treatment_start",
)

SCHEMA = """
CREATE TABLE subjects (
    subject_id  TEXT PRIMARY KEY,
    project     TEXT    NOT NULL,
    condition   TEXT    NOT NULL,
    age         INTEGER NOT NULL CHECK (age >= 0),
    sex         TEXT    NOT NULL CHECK (sex IN ('M', 'F')),
    treatment   TEXT    NOT NULL,
    response    TEXT             CHECK (response IN ('yes', 'no')),
    -- Untreated subjects (treatment 'none') have no response; treated ones must.
    CONSTRAINT response_iff_treated
        CHECK ((treatment = 'none') = (response IS NULL))
) STRICT;

CREATE TABLE samples (
    sample_id                  TEXT PRIMARY KEY,
    subject_id                 TEXT    NOT NULL REFERENCES subjects (subject_id),
    sample_type                TEXT    NOT NULL,
    time_from_treatment_start  INTEGER NOT NULL
) STRICT;

-- Long format: population is plain text, not a column per population or a
-- fixed list, so new populations are new rows rather than a schema change.
--
-- The primary key is the natural key (sample_id, population). WITHOUT ROWID
-- stores the table itself sorted by that key instead of keeping a hidden rowid
-- table plus a separate key index, which roughly halves its size and lets
-- lookups by sample read the table directly. A surrogate integer id was tried
-- and dropped: nothing references cell-count rows by id, and it would bring
-- the second index back.
CREATE TABLE cell_counts (
    sample_id   TEXT    NOT NULL REFERENCES samples (sample_id),
    population  TEXT    NOT NULL CHECK (population <> ''),
    count       INTEGER NOT NULL CHECK (count >= 0),
    PRIMARY KEY (sample_id, population)
) STRICT, WITHOUT ROWID;

CREATE INDEX idx_samples_subject ON samples (subject_id);
"""

INSERT_SUBJECT = "INSERT INTO subjects VALUES (?, ?, ?, ?, ?, ?, ?)"
INSERT_SAMPLE = "INSERT INTO samples VALUES (?, ?, ?, ?)"
INSERT_COUNTS = (
    "INSERT INTO cell_counts (sample_id, population, count) VALUES (?, ?, ?)"
)


class LoadError(Exception):
    """A problem in the input, reported with the CSV line it came from."""


def to_int(row: dict, column: str) -> int:
    try:
        return int(row[column])
    except ValueError:
        raise ValueError(f"column {column!r}: expected an integer, got {row[column]!r}") from None


def load(csv_path: Path, db_path: Path) -> None:
    tmp_path = db_path.with_name(db_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)

    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        with conn:  # one transaction for the whole load
            n_subjects, n_samples, populations = insert_rows(conn, csv_path)
        conn.close()
        os.replace(tmp_path, db_path)  # atomic swap
    except BaseException:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise

    print(
        f"Loaded {n_subjects} subjects and {n_samples} samples "
        f"({len(populations)} populations: {', '.join(populations)}) into {db_path}"
    )


def insert_rows(conn: sqlite3.Connection, csv_path: Path) -> tuple:
    subjects: dict = {}      # subject_id -> (attributes, line first seen)
    sample_lines: dict = {}  # sample_id -> line first seen

    # utf-8-sig strips the byte-order mark Excel adds to exported CSVs, which
    # would otherwise end up glued to the first column name ("\ufeffproject").
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is not None:
            reader.fieldnames = [name.strip() for name in reader.fieldnames]
        header = reader.fieldnames or []
        missing = [c for c in METADATA_COLUMNS if c not in header]
        if missing:
            raise LoadError(f"{csv_path}: header is missing columns {missing}")
        duplicated = sorted({c for c in header if header.count(c) > 1})
        if duplicated:
            raise LoadError(f"{csv_path}: header repeats columns {duplicated}")
        populations = [c for c in header if c not in METADATA_COLUMNS]
        if not populations:
            raise LoadError(f"{csv_path}: header has no cell population columns")

        for row in reader:
            # line_num is the physical line the record ends on, which stays
            # correct when a quoted field spans several lines.
            where = f"{csv_path}, line {reader.line_num}"
            try:
                if None in row:
                    raise ValueError("row has more fields than the header")
                if None in row.values():
                    raise ValueError("row has fewer fields than the header")
                # Trim surrounding whitespace so "M " passes the sex check and
                # " sbj000" doesn't become a second subject.
                row = {k: v.strip() for k, v in row.items()}

                sample_id = row["sample"]
                if sample_id in sample_lines:
                    raise ValueError(
                        f"duplicate sample {sample_id!r} "
                        f"(first seen on line {sample_lines[sample_id]})"
                    )
                sample_lines[sample_id] = reader.line_num

                subject_id = row["subject"]
                subject = (
                    row["project"],
                    row["condition"],
                    to_int(row, "age"),
                    row["sex"],
                    row["treatment"],
                    row["response"] or None,
                )
                # Every row for a subject must agree; otherwise the data
                # contradicts the schema, so stop rather than pick one.
                if subject_id not in subjects:
                    conn.execute(INSERT_SUBJECT, (subject_id, *subject))
                    subjects[subject_id] = (subject, reader.line_num)
                elif subjects[subject_id][0] != subject:
                    first, first_line = subjects[subject_id]
                    raise ValueError(
                        f"subject {subject_id!r} has attributes {subject}, but "
                        f"line {first_line} gave {first}"
                    )

                conn.execute(
                    INSERT_SAMPLE,
                    (
                        sample_id,
                        subject_id,
                        row["sample_type"],
                        to_int(row, "time_from_treatment_start"),
                    ),
                )
                for pop in populations:
                    count = to_int(row, pop)
                    try:
                        conn.execute(INSERT_COUNTS, (sample_id, pop, count))
                    except sqlite3.Error as e:
                        raise ValueError(f"column {pop!r}: {e}") from e
            except (ValueError, sqlite3.Error) as e:
                raise LoadError(f"{where}: {e}") from e

    return len(subjects), len(sample_lines), populations


if __name__ == "__main__":
    csv_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    db_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DB
    try:
        load(csv_arg, db_arg)
    except LoadError as e:
        sys.exit(f"error: {e}")
