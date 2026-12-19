"""Run from saved weights only. Uses the raw competition CSVs and the versioned V1 artifacts."""

import hashlib
import json
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import features as f
from protocol import C, OUT, TEST
from evaluate import previous
from ensemble import mix, get_weights
from score import fix
from learn import predict as network_predict
from boost import predict as tree_predict
from analytical import design
from replay import original
import panel


def generate():
    f.load()
    panel.prep()
    t = f.ix(TEST)
    raw = f.P[t + 1 : t + 17]
    plan, flags = panel.clean(t, raw)
    assert flags.nonzero()[0].tolist() == [0]
    state = np.stack([f.state(t, t + i) for i in range(1, 17)])
    np.save(f.C / f"{TEST}_state.npy", state)
    reference = previous(TEST)
    delta = np.abs(original(raw) - reference)
    assert delta.max() < 1e-6
    base = original(plan)
    cols = (OUT / "features.txt").read_text().splitlines()
    data = [panel.make(t, d, plan) for d in range(t + 1, t + 17)]
    assert all(names == cols for _, names in data)
    v = np.stack([x for x, _ in data])
    m = torch.load(OUT / "market_71.pt", map_location="cpu", weights_only=True)
    tree = lgb.Booster(model_file=str(OUT / "boost.txt"))
    assert tree.num_feature() == v.shape[-1]
    act = (np.nansum(f.Z[t - 27 : t + 1], 2) > 0).sum(0)
    outputs = [base]
    for pred in [network_predict(m, v), tree_predict(tree, v), design(TEST, v, plan)]:
        outputs.append(np.where(act[None, :, None] >= 14, fix(TEST, pred), base))
    joint = mix(np.stack(outputs, axis=-1), get_weights())
    day1 = reference.copy()
    day1[0] = base[0]
    actual = pd.read_csv("data/test.csv")
    canonical = pd.MultiIndex.from_product(
        [f.DATES[-16:].strftime("%Y-%m-%d"), np.arange(1, 55), f.FAM]
    )
    keyed = actual.set_index(["date", "store_nbr", "family"]).reindex(canonical)
    assert np.array_equal(keyed.id, f.IDS.ravel()) and np.array_equal(
        keyed.onpromotion, raw.ravel()
    )
    results = {
        "v1_max_log_difference": float(delta.max()),
        "changed_promo_cells": int((raw != plan).sum()),
        "test_rows": len(actual),
    }
    template = pd.read_csv("data/sample_submission.csv")
    raw_csv = pd.read_csv("zero/results/submission_zero.csv")
    for name, z in [("v2", joint), ("day1", day1)]:
        s = template.copy()
        s.sales = s.id.map(pd.Series(np.expm1(z.ravel()), index=f.IDS.ravel()))
        target = OUT / f"submission_{name}.csv"
        expected = pd.read_csv(target)
        assert (
            len(expected) == 28512
            and expected.id.equals(template.id)
            and expected.id.equals(actual.id)
        )
        assert (
            list(expected) == ["id", "sales"]
            and expected.id.is_unique
            and np.isfinite(expected.sales).all()
            and expected.sales.ge(0).all()
        )
        if name == "day1":
            assert expected.sales[1782:].equals(raw_csv.sales[1782:])
        diff = abs(np.log1p(s.sales) - np.log1p(expected.sales))
        assert np.isfinite(diff).all() and diff.max() < 1e-6
        results[name] = {
            "max_log_difference": float(diff.max()),
            "changed_days": int(
                actual.loc[raw_csv.sales != expected.sales, "date"].nunique()
            ),
            "changed_rows": int((raw_csv.sales != expected.sales).sum()),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
        s.to_csv(C / f"regenerated_{name}.csv", index=False, float_format="%.9f")
    (C / "reproduction.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    generate()
