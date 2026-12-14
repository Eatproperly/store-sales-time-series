"""Regenerate the candidate from supplied checkpoints plus the original B3 CSV."""

import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from net import Peer, groups, restore
import features as f
from score import ref, fix
from select_model import OUT

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    f.load()
    f.init()
    t = f.ix(f.TEST)
    rows = [f.build(t, t + i) for i in range(1, 17)]
    assert rows[0][1] == (OUT / "columns.txt").read_text().splitlines()
    vx = np.stack([a[0] for a in rows])
    np.save(
        f.C / f"{f.TEST}_state.npy", np.array([f.state(t, t + i) for i in range(1, 17)])
    )
    trees = lgb.Booster(model_file=str(OUT / "tree.txt"))
    tree = (trees.predict(vx.reshape(28512, -1)).reshape(16, 54, 33) + vx[..., 4]).clip(
        0
    )
    weights = torch.load(OUT / "network.pt", map_location="cpu", weights_only=True)
    model = Peer(vx.shape[-1])
    model.load_state_dict(weights["state"])
    model.eval()
    X = groups(vx)
    anchor = X[..., 4].clone()
    X = (X - weights["mu"]) / weights["sd"]
    X[..., 2:].clamp_(-6, 6)
    with torch.no_grad():
        nn = restore(model(X, anchor)[2])
    w = json.loads((OUT / "lock.json").read_text())["weights"]
    pred = sum(c * fix(f.TEST, p) for c, p in zip(w, (ref(f.TEST), tree, nn)))
    exp = pd.Series(np.expm1(pred.ravel()), index=f.IDS.ravel())
    sample = pd.read_csv("data/sample_submission.csv")
    sample.sales = sample.id.map(exp)
    reference = pd.read_csv(OUT / "submission_zero.csv")
    assert sample.id.equals(reference.id)
    delta = np.abs(np.log1p(sample.sales) - np.log1p(reference.sales))
    assert delta.max() < 1e-5 and len(delta) == 28512 and np.isfinite(delta).all()
    sample.to_csv(f.C / "reproduced.csv", index=False, float_format="%.9f")
    print("Rows", len(delta), "max log difference", delta.max())
