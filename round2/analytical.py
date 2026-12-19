"""Local ridge models: one per store and family with shared shrinkage priors."""

import numpy as np
import features as f
import panel
from protocol import ALL, C


def design(day, x, plan):
    t = f.ix(day)
    k = np.arange(t - 167, t + 17)
    y = panel.Y[k[:-16]]
    z = panel.A[k[:-16]]
    active = panel.V[k[:-16]]
    w = np.exp(np.arange(-167, 1) / 66.0)[:, None, None] * active

    def avg(a):
        return (np.nan_to_num(a) * w).sum(0) / w.sum(0).clip(1)

    def rolling(data, n):
        hist = data[:168]

        def blur(arr):
            s = np.cumsum(np.pad(arr, [(n, n), (0, 0), (0, 0)]), axis=0)
            return s[2 * n :] - s[: -2 * n]

        return blur(np.nan_to_num(hist)) / blur(np.isfinite(hist).astype(float)).clip(1)

    # Remove slow variation to estimate the day effect at the present level.
    trend = rolling(y, 21)
    short = rolling(z, 14)
    dy = np.nan_to_num(y - trend)
    lp = np.nan_to_num(z - short)
    visit = f.T[k[:-16], :, None]
    vday = np.nan_to_num(visit - rolling(visit, 14))
    target = np.log1p(plan) - (0.6 * panel.avg(z[-14:]) + 0.4 * panel.avg(z[-56:]))
    P = np.concatenate((lp, target))
    cross = P - P.mean(1, keepdims=True)
    wd = np.eye(7)[f.DATES[k].day_of_week]
    dt = f.DATES[k]
    payday = np.minimum(
        abs(dt.day.to_numpy() - 15),
        np.minimum(dt.day.to_numpy() - 1, (dt.days_in_month - dt.day).to_numpy()),
    )
    indicators = np.concatenate(
        [wd, (payday == 0)[:, None], (payday < 3)[:, None]], 1
    ).astype("f")
    indicators -= indicators[:168].mean(0)
    # Ridge penalty is larger on days with less support.
    X = np.stack(
        np.broadcast_arrays(
            *[indicators[:, j, None, None] for j in range(9)], P, cross, f.H[k]
        ),
        -1,
    ).astype("f")
    A = X[:168].reshape(168, 1782, -1).transpose(1, 0, 2)
    W = np.broadcast_to(w, y.shape).reshape(168, -1).T[..., None]
    WX = np.nan_to_num(A) * W
    M = WX.transpose(0, 2, 1) @ A
    penalty = np.diag([6] * 7 + [14, 12, 9, 10, 8])
    b = WX.transpose(0, 2, 1) @ dy.reshape(168, -1).T[..., None]
    # Store-wide weekday traffic provides partial pooling where the item series is noisy.
    typical = np.stack([np.mean(vday[j::7], 0) for j in range(7)])
    elasticity = 0.25 + 0.78 * np.minimum(avg(y) / 3, 1)
    for j, wdidx in enumerate(dt[:7].day_of_week):
        b[:, wdidx, 0] += 6 * (elasticity * typical[j]).ravel()
    beta = np.linalg.solve(M + penalty, b).reshape(54, 33, -1)
    effect = (X * beta[None]).sum(-1)
    past = np.nan_to_num(y) - effect[:168]
    lw = np.exp(np.arange(-167, 1) / 19.0)[:, None, None] * active
    baseline = (past * lw).sum(0) / lw.sum(0).clip(0.01)
    base = baseline + effect[-16:]
    return np.maximum(0, base)


if __name__ == "__main__":
    panel.prep()
    for day in ALL:
        t = f.ix(day)
        p = f.P[t + 1 : t + 17]
        for name, plan in [("x", p), ("adjusted", panel.clean(t, p)[0])]:
            path = C / f"{day}_{name}.npy"
            if path.exists():
                np.save(C / f"{day}_{name}_ridge.npy", design(day, np.load(path), plan))
