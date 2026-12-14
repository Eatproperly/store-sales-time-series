"""Independent data alignment, leakage and reload checks."""

import json, warnings
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from net import Peer, groups, restore
import features as f
from features import C, TEST, DEV, R, EXTRA
from events import event
from score import ref, fix, rms
from select_model import OUT


def check():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    f.init()
    checks = {}
    te = pd.read_csv("data/test.csv", parse_dates=["date"])
    key = pd.MultiIndex.from_product([f.DATES[-16:], range(1, 55), f.FAM])
    keyed = te.set_index(["date", "store_nbr", "family"]).reindex(key)
    assert np.array_equal(keyed.id, f.IDS.ravel()) and np.array_equal(
        keyed.onpromotion, f.P[-16:].ravel()
    )
    checks["id_and_promo_matches"] = len(key)
    for day in DEV + [R] + EXTRA + [TEST]:
        t = f.ix(day)
        expected = np.load(C / f"{day}_X.npy")
        old = f.Z[t + 1 :].copy()
        tx = f.T[t + 1 :].copy()
        s = event(day)
        f.Z[t + 1 :] = 6.66
        f.T[t + 1 :] = 1.234
        try:
            for h in (1, 7, 16):
                np.testing.assert_allclose(
                    f.build(t, t + h)[0], expected[h - 1], rtol=0, atol=0
                )
            np.testing.assert_array_equal(event(day), s)
        finally:
            f.Z[t + 1 :] = old
            f.T[t + 1 :] = tx
    checks["future_outcome_perturbations"] = 30
    vx = np.load(C / f"{TEST}_X.npy")
    pres = lgb.Booster(model_file=str(C / "tree.txt")).predict(vx.reshape(28512, -1))
    tree = (pres + vx[..., 4].ravel()).clip(0).reshape(16, 54, 33)
    m = torch.load(C / "network.pt", map_location="cpu", weights_only=True)
    net = Peer(vx.shape[-1])
    net.load_state_dict(m["state"])
    net.eval()
    x = groups(vx)
    a = x[:, :, 4].clone()
    x = (x - m["mu"]) / m["sd"]
    x[..., 2:].clamp_(-6, 6)
    with torch.no_grad():
        nn = restore(net(x, a)[2])
    for k, y in [("nn", nn), ("tree", tree)]:
        error = float(abs(y - np.load(C / f"{TEST}_{k}.npy")).max())
        assert error < 1e-5
        checks[k + "_reload_max_log_diff"] = error
    weights = json.loads((OUT / "lock.json").read_text())["weights"]
    fore = sum(w * fix(TEST, p) for w, p in zip(weights, [ref(TEST), tree, nn]))
    checks["event_triggered_test_pairs"] = int((event(TEST) > 0).sum())
    samples = pd.read_csv(OUT / "submission_zero.csv")
    assert (
        list(samples.columns) == ["id", "sales"]
        and samples.id.equals(te.id)
        and samples.id.is_unique
    )
    assert np.isfinite(samples.sales).all() and (samples.sales >= 0).all()
    pred = np.log1p(samples.set_index("id").sales.loc[keyed.id].to_numpy())
    checks["submission_max_log_diff"] = float(np.max(abs(fore.ravel() - pred)))
    assert checks["submission_max_log_diff"] < 1e-5
    y = pd.read_csv(
        "data/train.csv",
        usecols=["date", "family", "store_nbr", "sales"],
        dtype={"family": "category"},
        parse_dates=["date"],
    )
    y = y[y.date >= "2016-08-16"].set_index(["date", "store_nbr", "family"]).sales
    fc = np.load(OUT / "predictions.npz")
    summary = pd.read_csv(OUT / "metrics.csv")
    for row in summary.itertuples():
        days = pd.date_range(
            pd.Timestamp(row.origin) + pd.Timedelta(days=1), periods=16
        )
        actual = np.log1p(
            y.reindex(
                pd.MultiIndex.from_product([days, range(1, 55), f.FAM])
            ).to_numpy()
        )
        assert np.isfinite(actual).all()
        for k, v in [("ref_", row.reference), ("blend_", row.blend)]:
            assert abs(rms(fc[k + row.origin].ravel(), actual) - v) < 1e-6
        if row.origin == EXTRA[0]:
            full = pd.read_csv(OUT / "full_b3_extension.csv").iloc[0]
            assert (
                abs(rms(fc["full_B3_" + row.origin].ravel(), actual) - full.B3) < 1e-6
            )
            assert (
                abs(rms(fc["full_blend_" + row.origin].ravel(), actual) - full.blend)
                < 1e-6
            )
    checks["rescored_windows"] = len(summary)
    checks["matched_labels"] = len(summary) * 28512
    checks["kaggle_score"] = None
    checks["changed_submissions"] = int((np.abs(ref(TEST) - fore) > 1e-5).sum())
    print(checks)
    (OUT / "verification.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    check()
