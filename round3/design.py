"""All dates denote end of observed history. Score only disjoint portions of new forecasts."""

from pathlib import Path

from protocol import DEV, HOLD, TEST

ARCHIVE = sorted(DEV + HOLD)
FRESH = {
    "2016-06-14": 16,
    "2016-07-30": 16,
    "2016-09-19": 16,
    "2017-06-04": 10,
    "2017-06-30": 14,
}
FULL = "2017-06-30"
ALL = sorted(ARCHIVE + list(FRESH)) + [TEST]
CACHE = Path("round3/cache")
OUT = Path("round3/results")
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
