"""Rebuild the original three-component ensemble after replacing suspect promotion inputs."""

import zipfile
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb
import features as f
import panel
from score import fix
from protocol import C, TEST
from net import Peer, groups, restore
from store_sales.data import Panel
from evaluate import previous


def original_b3(plan):
    # Only the B3 tree branch is needed. Historical features follow Panel.tree_rows.
    t = f.ix(TEST)
    view = Panel.__new__(Panel)
    view.n = 1782
    view.dates = f.DATES
    view.mask = np.isfinite(f.Z).reshape(-1, 1782)
    view.z = np.nan_to_num(f.Z).reshape(-1, 1782)
    view.promo = f.P.reshape(-1, 1782).copy()
    view.promo[t + 1 : t + 17] = plan.reshape(16, -1)
    s, a = np.divmod(np.arange(1782), 33)
    view.static = np.column_stack(
        [s, a, np.arange(1782), np.unique(f.G, return_inverse=True)[1][s], f.K[s]]
    )
    view.holiday = np.zeros((len(f.Z), 1782, 3), "f")
    view.holiday[:, :, 0] = f.H[:, s, 0]
    view.holiday[:, :, 2] = panel.W[:, s, 0]
    view.history = np.zeros((len(f.Z), 1782, 8), "f")
    view.history[:, :, 6] = view.mask
    qty = np.expm1(f.Z[t].astype("float64"))
    view.history[t, :, 2] = np.log1p(np.nansum(qty, 1))[s]
    view.history[t, :, 3] = np.log1p(np.nansum(qty, 0))[a]
    x, _, _ = view.tree_rows([t])
    with zipfile.ZipFile("Store_Sales_Advanced_Assignment.zip") as archive:
        booster = lgb.Booster(
            model_str=archive.read("outputs/advanced/checkpoints/tree.txt").decode()
        )
    return np.maximum(
        booster.predict(x, num_threads=1).reshape(54, 33, 16).transpose(2, 0, 1), 0
    )


def original(plan):
    t = f.ix(TEST)
    b = original_b3(plan)
    saved = f.P[t + 1 : t + 17].copy()
    f.P[t + 1 : t + 17] = plan
    try:
        x = np.stack([f.build(t, d)[0] for d in range(t + 1, t + 17)])
    finally:
        f.P[t + 1 : t + 17] = saved
    out = Path("zero/results")
    tree = lgb.Booster(model_file=str(out / "tree.txt"))
    z = (
        tree.predict(x.reshape(28512, -1), num_threads=1).reshape(16, 54, 33)
        + x[..., 4]
    ).clip(0)
    m = torch.load(out / "network.pt", map_location="cpu", weights_only=True)
    model = Peer(x.shape[-1])
    model.load_state_dict(m["state"])
    model.eval()
    raw = groups(x)
    a = raw[:, :, 4].clone()
    std = (raw - m["mu"]) / m["sd"]
    std[..., 2:].clamp_(-6, 6)
    with torch.no_grad():
        p = restore(model(std, a)[2])
    return sum(w * fix(TEST, v) for w, v in zip((0.5, 0.3, 0.2), (b, z, p)))


def replay():
    panel.prep()
    t = f.ix(TEST)
    raw = f.P[t + 1 : t + 17].copy()
    if not (f.C / f"{TEST}_state.npy").exists():
        np.save(
            f.C / f"{TEST}_state.npy",
            np.array([f.state(t, d) for d in range(t + 1, t + 17)]),
        )
    old = original(raw)
    diff = np.abs(old - previous(TEST))
    print(
        "Reference log differences",
        diff.mean(),
        diff.max(),
        (diff > 1e-5).sum(),
        flush=True,
    )
    assert diff.max() < 1e-5
    plan, flag = panel.clean(t, raw)
    assert np.flatnonzero(flag).tolist() == [0]
    alt = original(plan)
    np.save(C / "zero_adjusted.npy", alt)
    print("Number of updated counts", (plan != raw).sum())
    for j in [2, 20, 21, 31]:
        print(
            f.FAM[j],
            "old and new totals",
            np.expm1(old[0, :, j]).sum(),
            np.expm1(alt[0, :, j]).sum(),
        )


if __name__ == "__main__":
    replay()
