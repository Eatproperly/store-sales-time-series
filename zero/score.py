import pandas as pd
import numpy as np
import features as f
from features import C, DEV, EXTRA, TEST, R


def ref(day):
    if day in EXTRA:
        return np.load(C / f"{day}_B3.npy").reshape(16, 54, 33)
    if day == TEST:
        s = pd.read_csv("outputs/advanced/submission_final.csv").set_index("id").sales
        return np.log1p(s.loc[f.IDS.ravel()].values.reshape(16, 54, 33))
    old = pd.read_csv(f"outputs/advanced/oof_B3_{day}.csv.gz").sort_values(
        ["h", "store_nbr", "family"]
    )
    assert np.allclose(old.actual_log, f.actual(day).ravel(), atol=1e-6)
    return old.pred_log.values.reshape(16, 54, 33)


def fix(day, z):
    """Long all-zero promo spells vs isolated gaps. Borrow active type peers at cold starts."""
    t = f.ix(day)
    a = f.A[t + 1 : t + 17, :, 0] > 0
    v = np.load(C / f"{day}_state.npy")
    out = z.copy() * v
    cold = np.nansum(f.Z[t - 55 : t + 1], axis=(0, 2)) == 0
    for j in np.where(cold & a.any(0))[0]:
        peers = (f.K == f.K[j]) & ~cold
        if peers.sum() < 2:
            continue
        proxy = np.median(z[:, peers], axis=1)
        out[a[:, j], j] = proxy[a[:, j]]
        start = a[:, j].argmax()
        if start > 0:
            out[start - 1, j] = 0.4 * proxy[start - 1]
    return out


def rms(z, y):
    return np.sqrt(np.mean((z - y) ** 2))


def score(day):
    y = f.actual(day)
    b = ref(day)
    print(day, "ref", rms(b, y), "state", rms(fix(day, b), y))
    for k in ["tree", "no_graph", "nn", "direct"]:
        if (C / f"{day}_{k}.npy").exists():
            pred = np.load(C / f"{day}_{k}.npy")
            print(
                k,
                rms(pred, y),
                rms(fix(day, pred), y),
                rms(fix(day, (b + pred) * 0.5), y),
            )


if __name__ == "__main__":
    f.init()
    for day in DEV + [R]:
        score(day)
