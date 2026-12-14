from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

D = Path("data")


def check():
    tr = pd.read_csv(D / "train.csv", dtype={"family": "category", "date": "category"})
    te = pd.read_csv(D / "test.csv")
    assert (
        len(tr) == 3000888
        and len(te) == 28512
        and te.id.equals(pd.read_csv(D / "sample_submission.csv").id)
    )
    for path in sorted(Path("outputs/advanced").glob("oof_B3*.gz")):
        a = pd.read_csv(path)
        subset = tr[tr.date.isin(a.target_date.unique())]
        m = a.merge(
            subset,
            left_on=["target_date", "store_nbr", "family"],
            right_on=["date", "store_nbr", "family"],
            validate="1:1",
        )
        assert len(m) == 28512 and np.allclose(
            m.actual_log, np.log1p(m.sales), atol=2e-6, rtol=0
        )
        print(path.name, len(m))
    for path in sorted(D.glob("*.csv")):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    check()
