"""
File locations, shared by the loader, the command-line tools and the dashboard.
"""

import os
from pathlib import Path

_HERE = Path(__file__).parent

# The source CSV that load_data.py reads.
CSV_PATH = Path(os.environ.get("CELL_COUNT_CSV", _HERE / "cell-count.csv"))

# The SQLite database load_data.py builds and everything else reads.
DB_PATH = Path(os.environ.get("CELL_COUNT_DB", _HERE / "cell-count.db"))
