"""Window evaluation for unadjusted inputs. Excludes synthetic stress tests."""

import numpy as np
import pandas as pd
from protocol import C, DEV, FULL, TEST, FOLLOWUP
from score import fix
import features as f
from select_model import combine


def previous(day, full=False):
    if day in DEV:
        return np.load("zero/results/predictions.npz")["blend_" + day]
    if day == TEST:
        s = pd.read_csv("zero/results/submission_zero.csv").set_index("id").sales
        return np.log1p(s.loc[f.IDS.ravel()].values.reshape(16, 54, 33))
    if full:
        assert day in [FULL, FOLLOWUP]
    first = np.load(f.C / f"{day}_{'B3' if full else 'control'}.npy").reshape(
        16, 54, 33
    )
    return combine(day, first, [0.5, 0.3, 0.2])


def candidate(day, k, suffix="x"):
    return fix(day, np.load(C / f"{day}_{suffix}_{k}.npy"))
