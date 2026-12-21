"""V2 controls for the new windows. Old artifacts outside round3 are left intact."""

import boost
import features as f
import learn
import numpy as np
import panel
import previous
from design import CACHE, FRESH, FULL
from ensemble import get_weights, mix
from protocol import C
from score import fix
from select_model import combine


def main():
    panel.prep()
    previous.HOLD = list(FRESH)
    previous.old()
    for day in FRESH:
        t = f.ix(day)
        p = f.P[t + 1 : t + 17]
        assert not panel.clean(t, p)[1].any()
        features = np.array([panel.make(t, t + h, p)[0] for h in range(1, 17)])
        np.save(C / f"{day}_x.npy", features)
        if not (C / f"{day}_x_net71.npy").exists():
            learn.run(day, 71)
    boost.SNAPSHOTS = sorted([min(FRESH)] + boost.SNAPSHOTS)
    boost.ALL = list(FRESH)
    for anchor in sorted(
        {max(d for d in boost.SNAPSHOTS if d <= day) for day in FRESH}
    ):
        boost.run(anchor)


def predict(day, full=False):
    t = f.ix(day)
    ref = "B3" if full else "control"
    first = np.load(f.C / f"{day}_{ref}.npy").reshape(16, 54, 33)
    v1 = combine(day, first, [0.5, 0.3, 0.2])
    enough = (np.nansum(f.Z[t - 27 : t + 1], axis=2) > 0).sum(0) >= 14
    pred = [v1]
    for name in ["net71", "boost"]:
        z = fix(day, np.load(C / f"{day}_x_{name}.npy"))
        pred.append(np.where(enough[None, :, None], z, v1))
    assert np.all(get_weights()[:, 3] == 0)
    return mix(np.stack(pred, -1), get_weights()[:, :3])


if __name__ == "__main__":
    main()
    for d in FRESH:
        np.save(CACHE / f"{d}_v2.npy", predict(d))
    from zero_compat import baseline

    baseline(FULL)
    np.save(CACHE / f"{FULL}_full.npy", predict(FULL, True))
