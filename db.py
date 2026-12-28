"""Read-only access to the database, for the command-line tools and the dashboard.

load_data.py builds the database and is the only program that writes to it;
everything else opens it through here. The path is read from config.DB_PATH on
every call, not once at import, so CELL_COUNT_DB and tests can point it elsewhere.
"""

import sqlite3
from contextlib import contextmanager
from typing import Iterator

import config


def exists() -> bool:
    return config.DB_PATH.exists()


def missing_message() -> str:
    return (
        f"database not found at {config.DB_PATH}; "
        "build it with `make pipeline` (or `python load_data.py`)"
    )


def require() -> None:
    """For the command-line tools: exit with an error if there is no database."""
    if not exists():
        raise SystemExit(f"error: {missing_message()}")


def mtime() -> float:
    """The database file's modification time. The dashboard uses it as a cache
    key, so a rebuilt database shows up on the next page load."""
    return config.DB_PATH.stat().st_mtime


@contextmanager
def connect_readonly() -> Iterator[sqlite3.Connection]:
    """A read-only connection that is closed on exit. (A plain sqlite3
    connection used in a `with` block commits or rolls back, but stays open.)"""
    conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()
