"""Regenerate old Project Zero forecasts on unseen historical dates."""

from protocol import HOLD, FULL, FOLLOWUP
import sys, subprocess, warnings
import features as f
import numpy as np
from zero_compat import baseline


def old():
    import trees, net

    f.init()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    for day in HOLD:
        t = f.ix(day)
        X = np.stack([f.build(t, t + i)[0] for i in range(1, 17)])
        np.save(f.C / f"{day}_X.npy", X)
        np.save(
            f.C / f"{day}_state.npy",
            np.stack([f.state(t, t + i) for i in range(1, 17)]),
        )
        if not (f.C / f"{day}_tree.npy").exists():
            trees.fit(day, "tree")
        if not (f.C / f"{day}_nn.npy").exists():
            net.run(day)
    days = [d for d in HOLD if not (f.C / f"{d}_control.npy").exists()]
    if days:
        subprocess.run([sys.executable, "-u", "zero/control.py", *days], check=True)


if __name__ == "__main__":
    if "full" in sys.argv:
        baseline(FULL)
        baseline(FOLLOWUP)
    else:
        old()
