"""All models operate on log(1+sales). The first day and weak-support store-days retain V2."""

import features as f
import numpy as np
from calibration import apply
from controls import control, support
from design import CACHE, TEST
from protocol import C


def deltas(z, t, x, memory, analog, peer, weights):
    gate = support(t)
    mem = np.where(gate, memory - z, 0)
    tree = np.where(gate, analog - z, 0)
    bias = np.where(gate, apply(x, z, weights) - z, 0)
    across = np.where(gate, peer - z, 0)
    return np.stack([mem * (x[..., 43] > 0), tree, across, bias], -1)


def candidates(d, full=False):
    z = control(d, full)
    x = np.load(C / f"{d}_{'adjusted' if d == TEST else 'x'}.npy")

    def read(name):
        path = CACHE / f"{d}_{name}.npy"
        return np.load(path)

    bias = CACHE / f"{d}_bias.npy"
    from design import ARCHIVE

    assert bias.exists() == (sum(f.ix(o) + 16 <= f.ix(d) for o in ARCHIVE) >= 2)
    return z, deltas(
        z,
        f.ix(d),
        x,
        read("memory73"),
        read("analog"),
        read("peer"),
        np.load(bias) if bias.exists() else None,
    )
