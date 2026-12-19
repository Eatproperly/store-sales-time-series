import time, sys
import lightgbm as lgb
import numpy as np
import features as f
from features import C, ALL, DEV, TEST


def fit(day, kind):
    st = time.time()
    days = np.load(C / "days.npy")
    n = (days <= f.ix(day)).sum()
    train = days[:n:3]
    assert train.max() <= f.ix(day)
    y = f.Z[train].reshape(-1)
    X = np.load(C / "train.npy", mmap_mode="r")[:n:3].reshape(len(y), -1)
    future = np.load(C / f"{day}_X.npy").reshape(28512, -1)
    anchor = X[:, 4]
    skip = kind == "no_graph"
    valid = (f.Z[train].sum(-1) > 0).repeat(33).reshape(-1)
    offset = kind != "level"
    target = y - anchor if offset else y
    # Same pointwise input budget for the graph ablation.
    cols = 58 if skip else X.shape[1]
    opts = dict(
        n_estimators=125,
        learning_rate=0.095,
        num_leaves=36,
        min_child_samples=100,
        max_bin=63,
        reg_lambda=3.0,
        random_state=21,
        n_jobs=1,
        verbosity=-1,
        force_col_wise=True,
    )
    model = lgb.LGBMRegressor(**opts)
    model.fit(X[valid, :cols], target[valid], categorical_feature=[0, 1, 2, 3])
    pred = model.predict(future[:, :cols]) + (future[:, 4] if offset else 0)
    np.save(C / f"{day}_{kind}.npy", pred.clip(0).reshape(16, 54, 33))
    if day == TEST:
        model.booster_.save_model(str(C / f"{kind}.txt"))
    print(kind, day, valid.sum(), round(time.time() - st, 2), flush=True)


if __name__ == "__main__":
    f.init()
    for kind in sys.argv[1:] or ["tree"]:
        from probe import PROBES

        for day in ALL + PROBES if kind != "no_graph" else DEV + f.EXTRA:
            if not (C / f"{day}_{kind}.npy").exists():
                fit(day, kind)
