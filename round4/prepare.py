"""Generate the extra historical blocks required when retraining V4 in a fresh checkout."""

import analogs
import features as f
import numpy as np
import panel
from design import CACHE as C3
from protocol import C
from study import ALL

if __name__ == "__main__":
    panel.prep()
    for day in ALL:
        t = f.ix(day)
        plan, flags = panel.clean(t, f.P[t + 1 : t + 17])
        suffix = "adjusted" if flags.any() else "x"
        np.save(
            C / f"{day}_{suffix}.npy",
            np.stack([panel.make(t, t + h, plan)[0] for h in range(1, 17)]),
        )
        np.save(
            C3 / f"{day}_extra.npy",
            np.stack([analogs.extra(t, t + h, plan) for h in range(1, 17)]),
        )
