"""Separate hindsight diagnostics from scoring, selection and submission."""

import json
import numpy as np
import pandas as pd
import features as f
from features import C, DEV, R, TEST, EXTRA
from select_model import OUT, combine
from score import ref, rms, fix
from events import event


def diagnostic(day, y, p):
    # Only used on historical steps. No feedback to forecasts.
    assert day != TEST and np.isfinite(y).all()
    true = np.expm1(y)
    estimated = np.expm1(p)

    def difference(axis):
        return np.log1p(true.sum(axis, keepdims=True)) - np.log1p(
            estimated.sum(axis, keepdims=True)
        )

    ds = difference(2)
    dc = difference(1)
    t = f.ix(day)
    t0 = f.T[t + 1 : t + 17]
    q = t - np.arange(6, -1, -1)[np.arange(16) % 7]
    hist = f.T[q[:, None] - 7 * np.arange(8)]
    n = np.isfinite(hist).sum(1)
    expected = np.nansum(hist, axis=1) / np.where(n, n, np.nan)
    dt = np.nan_to_num(t0 - expected)[..., None]
    open_ = true.sum(2, keepdims=True) > 0
    pos = y > 0
    # Use predeclared small shifts as what-ifs. They need not strictly improve the score.
    return {
        name: rms(val.clip(0), y)
        for name, val in {
            "model": p,
            "E1_all_zero_store": p * open_,
            "E2_zero_pairs": p * pos,
            "E3_actual_transactions": p + 0.5 * dt,
            "E4_store_total": p + 0.5 * ds,
            "E5_family_total": p + 0.5 * dc,
            "E6_all": (p + 0.25 * (dt + ds + dc)) * pos * open_,
        }.items()
    }


def models(day, b, w):
    def read(k):
        return np.load(C / f"{day}_{k}.npy")

    result = combine(day, b, w)
    out = {
        "reference": b,
        "state_only": fix(day, b),
        "tree": fix(day, read("tree")),
        "neural": fix(day, read("nn")),
        "direct_head": fix(day, read("direct")),
        "blend": result,
    }
    if day in DEV + EXTRA and (C / f"{day}_no_graph.npy").exists():
        out["tree_without_last6"] = fix(day, read("no_graph"))
    # Apply state rule once to event correction, no reapplication to already adjusted levels.
    out["event"] = result + event(day) * read("state")
    return out


def submission(w):
    p = combine(TEST, ref(TEST), w)
    assert p.shape == (16, 54, 33) and np.isfinite(p).all() and p.min() >= 0
    sample = pd.read_csv("data/sample_submission.csv")
    out = pd.Series(np.expm1(p).ravel(), index=f.IDS.ravel())
    sample.sales = sample.id.map(out)
    assert sample.sales.notna().all() and len(sample) == 28512 and sample.id.is_unique
    sample.to_csv(OUT / "submission_zero.csv", index=False, float_format="%.9f")


def run(w, require_all=True):
    rows = []
    diag = []
    audits = []
    forecasts = {}
    for day in DEV + [R] + EXTRA:
        if not (C / f"{day}_tree.npy").exists() and not require_all:
            continue
        y = f.actual(day)
        assert np.isfinite(y).all()
        group = "dev" if day in DEV else "regression" if day == R else "extension"
        b = ref(day) if day not in EXTRA else np.load(C / f"{day}_control.npy")
        out = models(day, b, w)
        if day in DEV + EXTRA and require_all:
            assert "tree_without_last6" in out
        if day == EXTRA[0]:
            full = ref(day)
            forecasts["full_B3_" + day] = full
            forecasts["full_blend_" + day] = combine(day, full, w)
            audits.append(
                dict(
                    origin=day,
                    B3=rms(full, y),
                    state=rms(fix(day, full), y),
                    blend=rms(combine(day, full, w), y),
                )
            )
        pred = out["blend"]
        forecasts["blend_" + day] = pred
        forecasts["ref_" + day] = b
        err = np.expm1(pred) - np.expm1(y)
        rows.append(
            dict(
                group=group,
                origin=day,
                **{k: rms(z, y) for k, z in out.items()},
                mae=np.abs(err).mean(),
                rmse=np.sqrt(np.mean(err**2)),
                event_pairs=int((event(day) > 0).sum()),
                zero_error_share=((pred - y) ** 2)[y == 0].sum()
                / ((pred - y) ** 2).sum(),
            )
        )
        diag.append(dict(group=group, origin=day, **diagnostic(day, y, pred)))
    frame = pd.DataFrame(rows)
    print(frame.round(6).to_string(index=False))
    print(pd.DataFrame(audits))
    for k, a in frame.groupby("group"):
        print(
            k,
            np.sqrt(
                a.drop(
                    columns=[
                        "origin",
                        "group",
                        "mae",
                        "rmse",
                        "event_pairs",
                        "zero_error_share",
                    ]
                )
                .pow(2)
                .mean()
            )
            .round(6)
            .to_dict(),
        )
    if not require_all:
        return
    frame.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(audits).to_csv(OUT / "full_b3_extension.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT / "diagnostics.csv", index=False)
    np.savez_compressed(OUT / "predictions.npz", **forecasts)
    submission(w)
    import shutil

    for name in ("columns.txt", "network.pt", "tree.txt"):
        shutil.copyfile(C / name, OUT / name)


if __name__ == "__main__":
    import sys

    f.init()
    run(
        json.loads((OUT / "lock.json").read_text())["weights"],
        "--preview" not in sys.argv,
    )
