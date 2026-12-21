"""Rebuild all V3 test predictions with the tracked V2 file, current competition CSVs and saved weights."""

import hashlib
import json

import features as f
import lightgbm as lgb
import numpy as np
import pandas as pd
import panel
import torch
from analogs import extra
from candidates import candidates, deltas
from controls import V2, by_id, control, support
from design import CACHE, OUT, TEST
from memory_net import MemoryNet
from peers import predict
from selection import blend, config
from sequence import window


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def memory(t):
    net = torch.load(OUT / "memory_73.pt", map_location="cpu", weights_only=True)
    assert net["cutoff"] == TEST
    ma, sa, mb, sb = net["normalization"]
    model = MemoryNet(len(ma), len(mb))
    model.load_state_dict(net["params"])
    model.eval()
    a, b = [torch.from_numpy(v.astype("float16")).float() for v in window(t)]
    hist = (a - ma) / sa
    fut = (b - mb) / sb
    hist[..., 3:].clamp_(-6, 6)
    fut[..., 3:].clamp_(-6, 6)
    with torch.no_grad():
        delta, _ = model(hist, fut)
        return (b[:, :, 3] + delta).clamp_min(0).numpy().T.reshape(16, 54, 33)


def rebuild():
    t = f.ix(TEST)
    raw = f.P[t + 1 : t + 17]
    plan, flag = panel.clean(t, raw)
    assert np.flatnonzero(flag).tolist() == [0]
    mat = [panel.make(t, t + i, plan) for i in range(1, 17)]
    names = (V2 / "features.txt").read_text().splitlines()
    assert all(cols == names for _, cols in mat)
    x = np.stack([v for v, _ in mat])
    added = np.stack([extra(t, t + i, plan) for i in range(1, 17)])
    xt = np.concatenate([x, added], -1)
    tree = lgb.Booster(model_file=str(OUT / "analog.txt"))
    regression = tree.predict(xt.reshape(-1, xt.shape[-1]), num_threads=1)
    analog = np.maximum(0, x[..., 3] + regression.reshape(16, 54, 33))
    peers = torch.load(OUT / "peers.pt", weights_only=True, map_location="cpu")
    assert peers["cutoff"] == TEST
    peer = predict(peers, xt)
    mem = memory(t)
    z = control(TEST)
    change = deltas(z, t, x, mem, analog, peer, np.load(OUT / "bias.npy"))
    return z, change


def save(z, path):
    result = pd.read_csv("data/sample_submission.csv")
    result.sales = result.id.map(pd.Series(np.expm1(z.ravel()), index=f.IDS.ravel()))
    result.to_csv(path, index=False, float_format="%.9f")


def check(path, z):
    df = pd.read_csv(path)
    raw = pd.read_csv("data/test.csv")
    sample = pd.read_csv("data/sample_submission.csv")
    assert len(df) == 28512 and df.id.is_unique and list(df) == ["id", "sales"]
    assert df.id.equals(raw.id) and df.id.equals(sample.id)
    assert np.isfinite(df.sales).all() and df.sales.ge(0).all()
    idx = pd.MultiIndex.from_product(
        [f.DATES[-16:].strftime("%Y-%m-%d"), np.arange(1, 55), f.FAM]
    )
    target = raw.set_index(["date", "store_nbr", "family"]).reindex(idx)
    assert np.array_equal(target.id, f.IDS.ravel())
    assert np.array_equal(target.onpromotion, f.P[-16:].ravel())
    v2 = by_id(V2 / "submission_v2.csv")
    v3 = by_id(path)
    err = np.abs(np.log1p(v3) - z)
    assert err.max() < 1.0e-6
    keep = np.broadcast_to(~support(f.ix(TEST)), v3.shape)
    assert np.array_equal(v2[keep], v3[keep]) and np.array_equal(v2[0], v3[0])
    return {
        "rows": len(df),
        "changed_rows": int(np.sum(v2 != v3)),
        "first_day_changed": int(np.sum(v2[0] != v3[0])),
        "days_changed": int((v2 != v3).any((1, 2)).sum()),
        "protected_rows": int(keep.sum()),
        "largest_log_replay_error": float(err.max()),
        "v3_sha256": sha(path),
        "v2_sha256": sha(V2 / "submission_v2.csv"),
    }


def run(write=False):
    f.load()
    panel.prep()
    z, changes = rebuild()
    weights = config()
    forecast = blend(z, changes, weights)
    dest = OUT / "submission_v3.csv"
    if write:
        base, trained = candidates(TEST)
        assert np.array_equal(base, z) and np.allclose(
            trained, changes, rtol=0, atol=1.0e-6
        )
        save(forecast, dest)
        diff = forecast - z
        df = pd.DataFrame(
            {
                "date": f.DATES[-16:],
                "changed": (diff != 0).sum((1, 2)),
                "median_abs_log_change": np.median(abs(diff), axis=(1, 2)),
                "max_abs_log_change": abs(diff).max((1, 2)),
                "v2_sales": np.expm1(z).sum((1, 2)),
                "v3_sales": np.expm1(forecast).sum((1, 2)),
            }
        )
        df.to_csv(OUT / "test_changes.csv", index=False)
    else:
        save(forecast, CACHE / "regenerated_v3.csv")
    result = check(dest, forecast)
    if not write:
        rebuilt = CACHE / "regenerated_v3.csv"
        check(rebuilt, forecast)
        result["bitwise_identical"] = sha(rebuilt) == sha(dest)
    print(json.dumps(result, indent=2))
    (CACHE / "replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    run("--export" in sys.argv)
