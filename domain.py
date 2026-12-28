"""The data's vocabulary: coded values as stored, their display labels, and the
assignment's cohort. Everything else refers to these names, not the literals.

The schema in load_data.py states the same codes in its CHECK constraints,
kept as plain SQL so it reads on its own; tests/test_sql.py checks that the
schema and this module agree. If a data source ever codes these differently
(Y/N, say), translate in the loader so these codes stay as they are.
"""

from typing import Dict, Optional

# subjects.response. NULL for untreated subjects.
RESPONDER = "yes"
NON_RESPONDER = "no"

# subjects.treatment of untreated (healthy) subjects.
UNTREATED = "none"

# subjects.sex
FEMALE = "F"
MALE = "M"

# Stored value -> readable label, in display order. None is the NULL response
# of untreated subjects. A value with no label is shown as stored.
LABELS: Dict[str, Dict[Optional[str], str]] = {
    "response": {
        RESPONDER: "Responder",
        NON_RESPONDER: "Non-responder",
        None: "Untreated (no response)",
    },
    "sex": {FEMALE: "Female", MALE: "Male"},
}

# Treatment start. time_from_treatment_start is measured from it, so day 0 is
# the pre-treatment baseline by definition, not an assumption about the data.
BASELINE_DAY = 0

# The assignment's cohort: Part 3's default, and with BASELINE_DAY, Part 4's.
ASSIGNMENT_COHORT = {"condition": "melanoma", "treatment": "miraclib", "sample_type": "PBMC"}
