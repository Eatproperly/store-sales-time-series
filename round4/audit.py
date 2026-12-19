"""Independent rescore and cutoff tests for V4."""

import json
import sys

import analogs
import demand
import features as f
import numpy as np
import occasion
import pandas as pd
import panel
import patterns
from design import CACHE as C3
from protocol import C
from study import ALL, CACHE, GROUPS, OUT, TEST, v3


def rescore():
    df = pd.read_csv(
        "data/train.csv",
        usecols=["date", "store_nbr", "family", "sales"],
        dtype={"family": "category"},
    )
    raw = df.loc[df.date > min(ALL)].set_index(["date", "store_nbr", "family"]).sales
    assert raw.index.is_unique
    summary = pd.read_csv(OUT / "summary.csv").set_index("group")
    periods = pd.read_csv(OUT / "periods.csv").set_index("origin")
    days = pd.read_csv(OUT / "days.csv").set_index("date")
    assert days.index.is_unique
    seen = set()
    data = np.load(OUT / "history.npz")
    for group, dates in GROUPS.items():
        errors = []
        for day, n in dates.items():
            t = f.ix(day)
            ds = f.DATES[t + 1 : t + n + 1].strftime("%Y-%m-%d")
            assert not seen.intersection(ds)
            seen.update(ds)
            idx = pd.MultiIndex.from_product([ds, np.arange(1, 55), f.FAM])
            truth = np.log1p(raw.reindex(idx).values.reshape(n, 54, 33))
            assert np.isfinite(truth).all()
            base = v3(day)[:n]
            test = data[day]
            assert test.shape == base.shape
            assert np.array_equal(test[0], base[0])
            diff = np.stack([truth - base, truth - test], -1)
            e = (diff**2).mean((1, 2))
            errors.append(e)
            np.testing.assert_allclose(
                np.sqrt(e),
                days.loc[ds, ["v3", "v4"]].to_numpy(float),
                rtol=0,
                atol=1.0e-6,
            )
            np.testing.assert_allclose(
                e.mean(0) ** 0.5,
                periods.loc[day, ["v3", "v4"]].to_numpy(float),
                rtol=0,
                atol=1.0e-6,
            )
        mse = np.concatenate(errors)
        np.testing.assert_allclose(
            mse.mean(0) ** 0.5,
            summary.loc[group, ["v3", "v4"]].to_numpy(float),
            rtol=0,
            atol=1.0e-6,
        )
        assert len(mse) == summary.loc[group, "days"]
        assert np.sum(mse[:, 1] < mse[:, 0]) == summary.loc[group, "won_days"]
    assert set(days.index) == seen
    return {
        "unique_days": len(seen),
        "unique_rows": len(seen) * 1782,
        "windows": len(periods),
    }


def cutoff_checks():
    count = 0
    # Compare every new input to its saved as-of-origin counterpart after corrupting
    # future outcomes and all intermediate tables derived from future outcomes.
    for day in ALL:
        t = f.ix(day)
        plan = panel.clean(t, f.P[t + 1 : t + 17])[0]
        suffix = "adjusted" if day == TEST else "x"
        x = np.load(C / f"{day}_{suffix}.npy")
        uv = np.load(CACHE / f"{day}_occasion.npy")
        ext = np.load(C3 / f"{day}_extra.npy")
        z = v3(day)
        original = patterns.parts(day, z, x, uv)
        market = np.load(CACHE / f"{day}_market.npz")
        tables = [f.Z, f.T, panel.Y, panel.A, panel.V, demand.state]
        backup = [a[t + 1 :].copy() for a in tables]
        try:
            for a, b in zip(tables, [9.0, 3.0, 8.0, 4.0, False, 7.0]):
                a[t + 1 :] = b
            u, a = demand.block(t)
            np.testing.assert_array_equal(u, market["x"])
            np.testing.assert_array_equal(a, market["a"])
            for h in range(1, 17):
                np.testing.assert_array_equal(panel.make(t, t + h, plan)[0], x[h - 1])
                np.testing.assert_array_equal(analogs.extra(t, t + h, plan), ext[h - 1])
                np.testing.assert_array_equal(
                    occasion.features(t, t + h, plan), uv[h - 1]
                )
                count += 1
            for v, w in zip(original, patterns.parts(day, z, x, uv)):
                np.testing.assert_array_equal(v, w)
        finally:
            for a, b in zip(tables, backup):
                a[t + 1 :] = b
    return count


def main(full):
    demand.init()
    verified = json.loads((CACHE / "check.json").read_text())
    verified.update(rescore())
    if full:
        verified["perturbed_horizons"] = cutoff_checks()
        verified["perturbed_origins"] = len(ALL)
        verified["reported_kaggle"] = {
            "v1": 0.41543,
            "day1": 0.37749,
            "v2": 0.37538,
            "v3": 0.37361,
        }
        verified["kaggle_v4"] = None
        (OUT / "verification.json").write_text(json.dumps(verified, indent=2) + "\n")
    else:
        expected = json.loads((OUT / "verification.json").read_text())
        for key in [
            "unique_days",
            "unique_rows",
            "sha256",
            "windows",
            "first_day_changed",
        ]:
            assert verified[key] == expected[key]
    print(verified)


if __name__ == "__main__":
    main("--full" in sys.argv)
