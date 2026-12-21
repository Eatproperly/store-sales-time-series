"""Independent CSV checks, cutoff perturbations and a chronological sensitivity check."""

import json
import sys

import features as f
import numpy as np
import pandas as pd
import panel
from design import ALL, ARCHIVE, CACHE, FRESH, FULL, OUT, TEST


def rescore():
    raw = pd.read_csv(
        "data/train.csv",
        usecols=["date", "store_nbr", "family", "sales"],
        dtype={"family": "category"},
    )
    raw = raw[raw.date > min(ALL)].set_index(["date", "store_nbr", "family"]).sales
    table = pd.read_csv(OUT / "metrics.csv")
    used = set()
    errors = {}
    with np.load(OUT / "forecasts.npz") as forecasts:
        for row in table.itertuples():
            dates = pd.date_range(row.first, row.last).strftime("%Y-%m-%d")
            assert dates[0] == str(
                (pd.Timestamp(row.origin) + pd.Timedelta(days=1)).date()
            )
            assert len(dates) == row.days
            if row.group == "full":
                assert row.origin == FULL and set(dates) <= used
            else:
                assert not used.intersection(dates)
                used.update(dates)
            index = pd.MultiIndex.from_product([dates, range(1, 55), f.FAM])
            truth = np.log1p(raw.reindex(index).values).reshape(-1, 54, 33)
            pred = forecasts[row.group + "_" + row.origin]
            assert pred.shape == truth.shape + (2,) and np.isfinite(truth).all()
            assert np.array_equal(pred[0, ..., 0], pred[0, ..., 1])
            mse = ((pred - truth[..., None]) ** 2).mean((1, 2))
            assert (mse[:, 1] < mse[:, 0]).sum() == row.days_won
            np.testing.assert_allclose(
                np.sqrt(mse.mean(0)), [row.v2, row.v3], rtol=0, atol=1e-6
            )
            errors.setdefault(row.group, []).append(mse)
    assert len(used) == 296
    for group, values in errors.items():
        totals = np.concatenate(values)
        summary = pd.read_csv(OUT / "summary.csv").set_index("group").loc[group]
        np.testing.assert_allclose(
            totals.mean(0) ** 0.5, [summary.v2, summary.v3], rtol=0, atol=1e-6
        )
        assert (
            len(totals) == summary.days
            and (totals[:, 1] < totals[:, 0]).sum() == summary.days_won
        )
    return {
        "unique_days": len(used),
        "unique_rows": len(used) * 1782,
        "new_rows": sum(FRESH.values()) * 1782,
    }


def perturb():
    from analogs import extra
    from calibration import coeff, moments
    from protocol import C
    from sequence import path, window

    past = {d: moments(d) for d in ARCHIVE}
    count = 0
    for d in ALL:
        t = f.ix(d)
        cutoff = t + 1
        weights = coeff(d, past)
        if weights is not None:
            np.testing.assert_array_equal(weights, np.load(CACHE / f"{d}_bias.npy"))
        p = panel.clean(t, f.P[cutoff : cutoff + 16])[0]
        arrays = [f.Z, f.T, panel.Y, panel.A, panel.V]
        backup = [a[cutoff:].copy() for a in arrays]
        try:
            for tensor, value in zip(arrays, [8.0, 5.0, 7.0, 4.0, False]):
                tensor[cutoff:] = value
            a, b = window(t)
            full = np.concatenate([a.reshape(1782, -1), b.reshape(1782, -1)], 1).astype(
                np.float16
            )
            np.testing.assert_array_equal(full, np.load(path(t)))
            x = np.load(C / f"{d}_{'adjusted' if d == TEST else 'x'}.npy")
            added = np.load(CACHE / f"{d}_extra.npy")
            for i in range(16):
                np.testing.assert_array_equal(panel.make(t, cutoff + i, p)[0], x[i])
                np.testing.assert_array_equal(extra(t, cutoff + i, p), added[i])
                count += 1
        finally:
            for tensor, data in zip(arrays, backup):
                tensor[cutoff:] = data
    return {"cutoff_windows": len(ALL), "horizons_rebuilt": count}


def chronological():
    # Retrospective diagnostic. Reselect V3 weights with archived windows ending by June 4 only.
    from candidates import candidates
    from selection import blend, grid

    start = "2017-06-04"
    old = [d for d in ARCHIVE if f.ix(d) + 16 <= f.ix(start)]
    opts = grid()
    losses = np.zeros(len(opts))
    for d in old:
        z, delta = candidates(d)
        for i in range(0, len(opts), 32):
            err = (
                blend(z[..., None], delta, opts[i : i + 32].T) - f.actual(d)[..., None]
            )
            losses[i : i + 32] += np.mean(err**2, (0, 1, 2))
    w = opts[losses.argmin()]
    rows = []
    last = f.ix(start)
    for d in sorted(ARCHIVE + list(FRESH)):
        if d < start:
            continue
        assert f.ix(d) == last
        z, delta = candidates(d, d == FULL)
        end = FRESH.get(d, 16)
        last += end
        y = f.actual(d)[:end]
        mse0 = ((z[:end] - y) ** 2).mean((1, 2))
        mse1 = ((blend(z, delta, w)[:end] - y) ** 2).mean((1, 2))
        rows.extend(zip(f.DATES[last - end + 1 : last + 1], mse0, mse1))
    assert last == f.ix(TEST) and len(rows) == 72
    df = pd.DataFrame(rows, columns=["date", "mse_v2", "mse_v3_early_weights"])
    df.to_csv(OUT / "chronological.csv", index=False)
    return {
        "window_count_for_weights": len(old),
        "weights": w.tolist(),
        "v2": np.sqrt(df.mse_v2.mean()),
        "v3": np.sqrt(df.mse_v3_early_weights.mean()),
        "days": len(df),
        "days_won": int((df.mse_v2 > df.mse_v3_early_weights).sum()),
    }


def run(training):
    panel.prep()
    rows = rescore()
    out = json.loads((CACHE / "replay.json").read_text())
    assert (
        out["v2_sha256"]
        == "d3b63a380727547991165f92aaf9c4490953298c22dc7d1a232707965167cf85"
    )
    if training:
        out.update(
            rows,
            **perturb(),
            early_weights_check=chronological(),
            kaggle_user_reported={"v1": 0.41543, "day1": 0.37749, "v2": 0.37538},
            kaggle_v3=None,
        )
        (OUT / "verification.json").write_text(json.dumps(out, indent=2) + "\n")
    else:
        record = json.loads((OUT / "verification.json").read_text())
        assert all(record[key] == value for key, value in rows.items())
        assert record["v3_sha256"] == out["v3_sha256"]
    print(rows)


if __name__ == "__main__":
    run("--training" in sys.argv)
