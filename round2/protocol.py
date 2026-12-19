"""Dates are the last observed day. No new labels used for candidate selection."""

from pathlib import Path

DEV = [
    "2016-08-15",
    "2016-10-15",
    "2017-02-06",
    "2017-03-15",
    "2017-04-15",
    "2017-05-19",
    "2017-06-14",
    "2017-07-14",
    "2017-07-30",
]
HOLD = ["2017-05-01", "2017-01-15", "2016-09-03", "2016-11-26", "2017-02-22"]
FULL = HOLD[0]
TEST = "2017-08-15"
ALL = DEV + HOLD + [TEST]
C = Path("round2/cache")
OUT = Path("round2/results")
C.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# Post-selection check on the largest sampled gain; reported separately.
FOLLOWUP = "2017-01-15"
