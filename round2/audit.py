"""Rescore archived folds against the original CSV and test the cutoffs independently."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from protocol import C, OUT, DEV, HOLD, TEST, ALL
import features as f
import panel


def main():
    panel.prep()
    idx = np.load(OUT / "forecasts.npz")
    metrics = pd.read_csv(OUT / "metrics.csv")
    raw = pd.read_csv(
        "data/train.csv",
        usecols=["date", "store_nbr", "family", "sales"],
        dtype={"family": "category"},
    )
    raw = raw[raw.date >= "2016-08-16"].set_index(["date", "store_nbr", "family"]).sales
    used = set()
    log = []
    for r in metrics.itertuples():
        dates = pd.date_range(r.first, r.last).strftime("%Y-%m-%d")
        assert (
            str((pd.Timestamp(r.origin) + pd.Timedelta(days=1)).date()) == r.first
            and len(dates) == 16
        )
        if r.group in ("dev", "hold"):
            assert not used.intersection(dates)
            used.update(dates)
        keys = pd.MultiIndex.from_product([dates, range(1, 55), f.FAM])
        truth = np.log1p(raw.reindex(keys).values).reshape(16, 54, 33)
        assert np.isfinite(truth).all()
        both = idx[r.group + "_" + r.origin]
        assert both.shape == (2, 16, 54, 33)
        err = (both - truth) ** 2
        np.testing.assert_allclose(
            np.sqrt(err.mean((1, 2, 3))), [r.old, r.blend], rtol=0, atol=1e-6
        )
        for family, a, b in zip(f.FAM, *err.mean((1, 2))):
            log.append(
                dict(
                    group=r.group,
                    origin=r.origin,
                    family=family,
                    previous_mse=a,
                    v2_mse=b,
                )
            )
    pd.DataFrame(log).to_csv(OUT / "family_errors.csv", index=False)
    assert len(used) == 16 * (len(DEV) + len(HOLD))
    # Toggles future outcomes without altering the visible plans. Rebuild inputs from scratch.
    n = 0
    for day in ALL:
        t = f.ix(day)
        plan = f.P[t + 1 : t + 17]
        _, flag = panel.clean(t, plan)
        assert flag.any() == (day == TEST)
        sample = np.load(C / f"{day}_x.npy")
        saved = f.Z[t + 1 :].copy(), f.T[t + 1 :].copy()
        f.Z[t + 1 :] = 8
        f.T[t + 1 :] = 5
        py = panel.Y[t + 1 :].copy()
        pa = panel.A[t + 1 :].copy()
        pv = panel.V[t + 1 :].copy()
        panel.Y[t + 1 :] = 8
        panel.A[t + 1 :] = 5
        panel.V[t + 1 :] = False
        try:
            for h in (1, 7, 16):
                x, _ = panel.make(t, t + h, plan)
                np.testing.assert_array_equal(x, sample[h - 1])
                n += 1
        finally:
            f.Z[t + 1 :], f.T[t + 1 :] = saved
            panel.Y[t + 1 :] = py
            panel.A[t + 1 :] = pa
            panel.V[t + 1 :] = pv
    origin = f.ix(TEST)
    history = f.P[: origin + 1]
    test = f.P[origin + 1 :]
    extremes = []
    for title, x in [("train", history), ("test", test)]:
        extremes.append(
            dict(
                split=title,
                peak_total=float(x.sum((1, 2)).max()),
                peak_floor=float(x.min(1).sum(1).max()),
                peak_all_stores=int((x.min(1) > 0).sum(1).max()),
            )
        )
    out = json.loads((C / "reproduction.json").read_text())
    old = Path("zero/results/submission_zero.csv")
    digest = hashlib.sha256(old.read_bytes()).hexdigest()
    assert digest == "8039a03edfb8017c1279825afcb86dedd8bca58f5729cf6d291a966de5203078"
    out.update(
        old_user_reported_score=0.41543,
        old_sha256=digest,
        online_score_v2=None,
        online_score_day1=None,
        future_checks=n,
        nonoverlapping_windows=len(used) // 16,
        unique_historical_rows=len(used) * 1782,
        origin_evaluations=len(metrics),
        promo_extremes=extremes,
    )
    score = []
    for grp, z in metrics.groupby("group"):
        a, b = np.sqrt(z[["old", "blend"]].pow(2).mean())
        score.append(
            dict(
                group=grp,
                windows=len(z),
                old=a,
                v2=b,
                improvement_pct=100 * (1 - b / a),
                windows_won=int((z.blend < z.old).sum()),
                days_won=int(z.won_days.sum()),
                old_mae=z.old_mae.mean(),
                v2_mae=z.mae.mean(),
            )
        )
    summary = pd.DataFrame(score)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(out)
    (OUT / "verification.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
