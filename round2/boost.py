"""Use periodically refitted residual trees. Snapshots never include later target labels."""

import numpy as np
import time
import features as f
import lightgbm as lgb
from protocol import C, OUT, TEST, ALL

SNAPSHOTS = [
    "2016-08-15",
    "2016-11-26",
    "2017-01-15",
    "2017-03-15",
    "2017-05-01",
    "2017-07-14",
    TEST,
]


def predict(m, x):
    y = m.predict(x.reshape(-1, x.shape[-1]), num_threads=1)
    return (x[..., 3] + y.reshape(x.shape[:-1])).clip(0)


def run(day):
    st = time.time()
    rng = np.random.default_rng(103)
    days = np.load(C / "index.npz")["days"]
    days = days[days <= f.ix(day)]
    z = f.Z[days]
    good = (z.sum(-1) > 0) & (f.Z[days - 1].sum(-1) > 0)
    # Sample store-days at random, with emphasis on the latest 150 days.
    mask = good & (
        rng.random(good.shape) < np.where(days[:, None] > f.ix(day) - 150, 0.41, 0.17)
    )
    x = np.load(C / "train.npy", mmap_mode="r")[: len(days)][mask].reshape(-1, 76)
    y = z[mask].ravel()
    model = lgb.LGBMRegressor(
        objective="huber",
        alpha=0.85,
        n_estimators=168,
        learning_rate=0.078,
        num_leaves=40,
        min_child_samples=130,
        max_bin=63,
        reg_lambda=4.0,
        colsample_bytree=0.87,
        random_state=49,
        n_jobs=1,
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(x, y - x[:, 3], categorical_feature=[0, 1, 2, 75])
    if day == TEST:
        model.booster_.save_model(str(OUT / "boost.txt"))
    for target in ALL:
        if max(d for d in SNAPSHOTS if d <= target) == day:
            for name in ["x", "adjusted"]:
                path = C / f"{target}_{name}.npy"
                if path.exists():
                    np.save(
                        C / f"{target}_{name}_boost.npy", predict(model, np.load(path))
                    )
    print(day, len(y), time.time() - st, flush=True)


if __name__ == "__main__":
    f.init()
    for day in SNAPSHOTS:
        run(day)
