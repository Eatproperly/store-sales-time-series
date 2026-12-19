"""Regenerate the unchanged V3 stack for additional origins, without viewing their scores."""

import sys

import analogs
import boost
import calibration
import design
import features as f
import learn
import memory_net
import numpy as np
import panel
import peers
import previous
import reference_v2
import sequence
from candidates import candidates
from protocol import C
from selection import blend, config
from study import NEW, OUT, STRESS

dates = list(NEW) + list(STRESS)


def earlier():
    previous.HOLD = dates
    previous.old()
    for day in dates:
        if not (C / f"{day}_x_net71.npy").exists():
            learn.run(day, 71)
    boost.ALL = dates
    boost.SNAPSHOTS = [min(design.ALL)] + boost.SNAPSHOTS
    for anchor in sorted({max(k for k in boost.SNAPSHOTS if k <= d) for d in dates}):
        boost.run(anchor)
    for d in dates:
        np.save(design.CACHE / f"{d}_v2.npy", reference_v2.predict(d))


def layers():
    past = {d: calibration.moments(d) for d in design.ARCHIVE}
    for d in dates:
        t = f.ix(d)
        p = f.P[t + 1 : t + 17]
        assert not panel.clean(t, p)[1].any()
        x = np.stack([panel.make(t, t + i, p)[0] for i in range(1, 17)])
        np.save(C / f"{d}_x.npy", x)
        np.save(
            design.CACHE / f"{d}_extra.npy",
            np.stack([analogs.extra(t, t + i, p) for i in range(1, 17)]),
        )
        a, b = sequence.window(t)
        np.save(
            sequence.path(t),
            np.concatenate([a.reshape(1782, -1), b.reshape(1782, -1)], 1).astype(
                "float16"
            ),
        )
        w = calibration.coeff(d, past)
        if w is not None:
            np.save(design.CACHE / f"{d}_bias.npy", w)
    print("feature blocks ready", flush=True)


def fit():
    memory_net.ALL = peers.ALL = analogs.ALL = dates
    for d in sorted({memory_net.anchor(i) for i in dates}):
        memory_net.fit(d, 73)
    for d in sorted({max(i for i in analogs.SNAPSHOTS if i <= k) for k in dates}):
        peers.fit(d)
        analogs.fit(d)


def collect():
    output = {}
    for d in dates:
        z, diff = candidates(d)
        output[d] = blend(z, diff, config()).astype("f")
    np.savez_compressed(OUT / "new_v3.npz", **output)


if __name__ == "__main__":
    panel.prep()
    for action in sys.argv[1:] or ["layers", "earlier", "fit", "collect"]:
        {"layers": layers, "earlier": earlier, "fit": fit, "collect": collect}[action]()
