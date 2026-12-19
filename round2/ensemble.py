"""Weight selection uses only nine previous windows. A lock is required for new-window scoring."""

import json
import itertools
import hashlib
import sys
import numpy as np
import pandas as pd
import features as f
from protocol import C, OUT, DEV, HOLD, FULL, TEST, FOLLOWUP
from evaluate import previous, candidate
from score import rms
from panel import clean

NAMES = ["old", "market", "boost", "ridge"]


def members(day, full=False, adjust=True):
    t = f.ix(day)
    use = adjust and clean(t, f.P[t + 1 : t + 17])[1].any()
    if use:
        assert day == TEST
        ref = np.load(C / "zero_adjusted.npy")
    else:
        ref = previous(day, full)
    members = [ref]
    # Conditional estimators need recent observations. Revert to the previous model otherwise.
    support = (np.nansum(f.Z[t - 27 : t + 1], 2) > 0).sum(0)
    for name in ["net71", "boost", "ridge"]:
        pred = candidate(day, name, "adjusted" if use else "x")
        members.append(np.where(support[None, :, None] >= 14, pred, ref))
    return np.stack(members, -1)


def grid():
    rows = [
        [*a, 10 - sum(a)]
        for a in itertools.product(range(11), repeat=3)
        if sum(a) <= 10
    ]
    return np.array(rows) / 10


def gram(day):
    res = members(day) - f.actual(day)[..., None]
    return np.einsum("tdfi,tdfj->fij", res, res) / (16 * 54)


def params(mats, mode):
    opts = grid()
    M = mats.mean(0)
    global_loss = np.einsum("ni,ij,nj->n", opts, M.mean(0), opts)
    shared = opts[global_loss.argmin()]
    if mode == "global":
        return np.tile(shared, (33, 1))
    # Each family sees a penalty for departing from the shared optimum.
    losses = np.einsum("ni,fij,nj->fn", opts, M, opts)
    return opts[(losses + 0.008 * ((opts - shared) ** 2).sum(1)).argmin(1)]


def select():
    mats = np.stack([gram(d) for d in DEV])
    cv = []
    for i, d in enumerate(DEV):
        train = np.delete(mats, i, axis=0)
        r = dict(origin=d, old=np.sqrt(mats[i, :, 0, 0].mean()))
        for mode in ["global", "family"]:
            w = params(train, mode)
            r[mode] = np.sqrt(np.einsum("fi,fij,fj->f", w, mats[i], w).mean())
        cv.append(r)
    cv = pd.DataFrame(cv)
    cv.to_csv(OUT / "leave_one_out.csv", index=False)
    perf = np.sqrt(cv[["global", "family"]].pow(2).mean())
    mode = "family" if perf["family"] + 0.0002 < perf["global"] else "global"
    w = params(mats, mode)
    table = pd.DataFrame(w, columns=NAMES, index=f.FAM)
    table.to_csv(OUT / "weights.csv", index_label="family")
    print("CV", perf, "selected", mode, "averages", table.mean().to_dict())
    opt = grid()
    scores = pd.DataFrame(opt, columns=NAMES)
    scores["rmsle"] = np.sqrt(np.einsum("ni,ij,nj->n", opt, mats.mean((0, 1)), opt))
    scores.sort_values("rmsle").to_csv(OUT / "grid.csv", index=False)
    lock = {
        "dev": DEV,
        "hold": HOLD,
        "full": FULL,
        "seed": 71,
        "selection": mode,
        "names": NAMES,
        "mode_by_cv": perf.to_dict(),
        "family": f.FAM.tolist(),
        "weights": w.tolist(),
        "adjust": "Guard cross-store minima. Keep the unadjusted model as control.",
    }
    (OUT / "lock.json").write_text(json.dumps(lock, indent=2))
    print("lock", hashlib.sha256((OUT / "lock.json").read_bytes()).hexdigest())
    return w


def get_weights():
    lock = json.loads((OUT / "lock.json").read_text())
    assert (
        lock["dev"] == DEV and lock["hold"] == HOLD and lock["family"] == f.FAM.tolist()
    )
    return np.array(lock["weights"])


def mix(z, w):
    return (z * w[None, None]).sum(-1)


def assess(group, days, w, cache):
    logs = []
    for day in days:
        preds = members(day, group in ("full", "followup"))
        y = f.actual(day)
        assert np.isfinite(y).all()
        joint = mix(preds, w)
        ref = preds[..., 0]
        assert np.isfinite(joint).all()
        diff = (y - ref) ** 2 - (y - joint) ** 2
        log = dict(
            group=group,
            origin=day,
            first=str(f.DATES[f.ix(day) + 1].date()),
            last=str(f.DATES[f.ix(day) + 16].date()),
            **{n: rms(preds[..., i], y) for i, n in enumerate(NAMES)},
            blend=rms(joint, y),
            won_days=int((diff.sum((1, 2)) > 0).sum()),
            mean_square_reduction=float(diff.mean()),
            old_mae=abs(np.expm1(y) - np.expm1(ref)).mean(),
            mae=abs(np.expm1(y) - np.expm1(joint)).mean(),
        )
        logs.append(log)
        cache[f"{group}_{day}"] = np.stack([ref, joint])
    return pd.DataFrame(logs)


def score():
    w = get_weights()
    cache = {}
    res = pd.concat(
        [
            assess(group, days, w, cache)
            for group, days in [
                ("dev", DEV),
                ("hold", HOLD),
                ("full", [FULL]),
                ("followup", [FOLLOWUP]),
            ]
        ]
    )
    res.to_csv(OUT / "metrics.csv", index=False)
    np.savez_compressed(OUT / "forecasts.npz", **cache)
    print(
        res[["group", "origin", "old", "market", "boost", "ridge", "blend", "won_days"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        res.groupby("group")[NAMES + ["blend"]].agg(lambda a: np.sqrt((a * a).mean()))
    )


def fileout(name, values):
    s = pd.read_csv("data/sample_submission.csv")
    s.sales = s.id.map(pd.Series(np.expm1(values.ravel()), index=f.IDS.ravel()))
    assert (
        len(s) == 28512
        and s.sales.ge(0).all()
        and np.isfinite(s.sales).all()
        and s.id.is_unique
    )
    s.to_csv(OUT / name, index=False, float_format="%.9f")


def submissions():
    w = get_weights()
    old = previous(TEST)
    clean_preds = members(TEST)
    raw = members(TEST, adjust=False)
    proposed = mix(clean_preds, w)
    # Isolate the effect of changing just the anomalous day on the previous submission.
    isolated = old.copy()
    isolated[0] = clean_preds[0, :, :, 0]
    fileout("submission_v2.csv", proposed)
    fileout("submission_day1.csv", isolated)
    stats = []
    for name, p in [
        ("v1", old),
        ("v1_day1", isolated),
        ("v2_without_adjustment", mix(raw, w)),
        ("v2", proposed),
    ]:
        for j, family in enumerate(f.FAM):
            stats.append(
                dict(
                    candidate=name,
                    family=family,
                    first=np.expm1(p[0, :, j]).sum(),
                    rest=np.expm1(p[1:, :, j]).sum(),
                    first_squared_change=((p[0, :, j] - old[0, :, j]) ** 2).sum(),
                    other_squared_change=((p[1:, :, j] - old[1:, :, j]) ** 2).sum(),
                )
            )
    pd.DataFrame(stats).to_csv(OUT / "test_changes.csv", index=False)


if __name__ == "__main__":
    f.init()
    for k in sys.argv[1:]:
        {"select": select, "score": score, "submissions": submissions}[k]()
