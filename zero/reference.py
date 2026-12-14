"""Replay unchanged B3 on additional windows. Run from repository root with PYTHONPATH=src."""

from pathlib import Path
import numpy as np
import time, gc
from store_sales.models.tree import make_tree
from store_sales.data import Panel

EXTRA = ["2016-10-15", "2017-02-06", "2017-05-19", "2017-03-15"]
if __name__ == "__main__":
    root = Path.cwd()
    cache = root / "zero/cache"
    cache.mkdir(parents=True, exist_ok=True)
    p = Panel(root, cache)
    for day in EXTRA[:1]:
        path = cache / f"{day}_B3.npy"
        if path.exists():
            continue
        st = time.time()
        t = p.index(day)
        origins = p.origins(p.dates[t])
        assert origins.max() + 16 <= t
        xx, yy, mm = p.tree_rows(origins)
        print(day, len(xx), time.time() - st, flush=True)
        model = make_tree("B3")
        model.fit(xx[mm], yy[mm], categorical_feature=[0, 1, 2, 3])
        del xx, yy, mm
        gc.collect()
        v, _, _ = p.tree_rows([t])
        order = np.lexsort((p.family, p.store))
        np.save(path, np.maximum(model.predict(v).reshape(-1, 16).T[:, order], 0))
        print("done", day, time.time() - st, flush=True)
