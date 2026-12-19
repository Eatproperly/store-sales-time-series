"""Rebuild V4 from the tracked V3 CSV, trained checkpoints, and the competition CSV files."""

import json
import sys

import analogs
import demand
import features as f
import hurdle
import lightgbm as lgb
import numpy as np
import occasion
import pandas as pd
import panel
import patterns
import torch
from choose import compose, config, design
from controls import V2, by_id
from layers import components, load
from reproduce import save, sha
from study import BASE, CACHE, OUT, TEST, v3


def rebuild():
    z = v3(TEST)
    t = f.ix(TEST)
    plan, flag = panel.clean(t, f.P[t + 1 : t + 17])
    assert np.flatnonzero(flag).tolist() == [0]
    market, a = demand.block(t)
    models = [lgb.Booster(model_file=str(OUT / f"market{j}.txt")) for j in range(3)]
    store = demand.estimate(models, market, a)
    inputs = [panel.make(t, t + h, plan) for h in range(1, 17)]
    assert all(
        names == (V2 / "features.txt").read_text().splitlines() for _, names in inputs
    )
    x = np.stack([feat for feat, _ in inputs])
    extra = np.stack([analogs.extra(t, t + h, plan) for h in range(1, 17)])
    uv = np.stack([occasion.features(t, t + h, plan) for h in range(1, 17)])
    matrix = np.concatenate([x, extra, uv], -1)
    preds = []
    for seed in [46, 105]:
        pack = torch.load(
            OUT / f"hurdle{seed}.pt", map_location="cpu", weights_only=True
        )
        assert pack["seed"] == seed and pack["cutoff"] == TEST
        preds.append(hurdle.estimate(pack, matrix, t + np.arange(1, 17)))
    coeff = np.load(OUT / "cycles.npz")
    cycles = patterns.apply(
        patterns.parts(TEST, z, x, uv), (coeff["shape"], coeff["level"])
    )
    return z, components(TEST, z, store, np.mean(preds, 0), cycles)


def check(path, z):
    df = pd.read_csv(path)
    raw = pd.read_csv("data/test.csv")
    template = pd.read_csv("data/sample_submission.csv")
    assert list(df.columns) == ["id", "sales"] and len(df) == 28512 and df.id.is_unique
    assert raw.id.equals(df.id) and template.id.equals(df.id)
    assert df.sales.ge(0).all() and np.isfinite(df.sales).all()
    idx = pd.MultiIndex.from_product(
        [f.DATES[-16:].strftime("%Y-%m-%d"), np.arange(1, 55), f.FAM]
    )
    keyed = raw.set_index(["date", "store_nbr", "family"]).reindex(idx)
    assert np.array_equal(keyed.id, f.IDS.ravel()) and np.array_equal(
        keyed.onpromotion, f.P[-16:].ravel()
    )
    before = by_id(BASE / "submission_v3.csv")
    after = by_id(path)
    err = np.abs(np.log1p(after) - z)
    assert err.max() < 1.0e-6
    fixed = np.broadcast_to(~patterns.eligible(TEST, 16), after.shape)
    assert np.array_equal(before[fixed], after[fixed]) and np.array_equal(
        before[0], after[0]
    )
    return {
        "rows": len(df),
        "first_day_changed": int((before[0] != after[0]).sum()),
        "protected": int(fixed.sum()),
        "changes": int((before != after).sum()),
        "days_changed": int((before != after).any((1, 2)).sum()),
        "max_log_error": float(err.max()),
        "sha256": sha(path),
        "v3_sha256": sha(BASE / "submission_v3.csv"),
    }


def export(write=False):
    f.load()
    demand.init()
    split, weights = config()
    z, x = rebuild()
    pred = compose(z, design(TEST, x, split), weights)
    if write:
        baseline, trained = load(TEST)
        np.testing.assert_array_equal(z, baseline)
        np.testing.assert_allclose(x, trained, rtol=0, atol=1e-6)
        save(pred, OUT / "submission_v4.csv")
        diff = np.abs(pred - z)
        pd.DataFrame(
            {
                "date": f.DATES[-16:],
                "changed": (diff > 0).sum((1, 2)),
                "mean_abs_log_delta": diff.mean((1, 2)),
                "max_abs_log_delta": diff.max((1, 2)),
                "v3_sales": np.expm1(z).sum((1, 2)),
                "v4_sales": np.expm1(pred).sum((1, 2)),
            }
        ).to_csv(OUT / "changes.csv", index=False)
    save(pred, CACHE / "regenerated_v4.csv")
    detail = check(OUT / "submission_v4.csv", pred)
    check(CACHE / "regenerated_v4.csv", pred)
    detail["bitwise_equal"] = sha(CACHE / "regenerated_v4.csv") == detail["sha256"]
    assert (
        detail["v3_sha256"]
        == "70e8a623f652565b31b85ad70939ae17ecbb5619a8b7596d05af7e5a1160f8e1"
    )
    print(detail, flush=True)
    (CACHE / "check.json").write_text(json.dumps(detail, indent=2) + "\n")


if __name__ == "__main__":
    export("--export" in sys.argv)
