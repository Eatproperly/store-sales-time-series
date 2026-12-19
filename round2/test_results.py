"""Fast regression tests for the archived run, no raw data or GPU required."""

import hashlib
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "round2/results"


class ArchiveTests(unittest.TestCase):
    def test_outputs(self):
        check = json.loads((R / "verification.json").read_text())
        old = ROOT / "zero/results/submission_zero.csv"
        self.assertEqual(
            hashlib.sha256(old.read_bytes()).hexdigest(), check["old_sha256"]
        )
        previous = pd.read_csv(old)
        for candidate in ("v2", "day1"):
            path = R / f"submission_{candidate}.csv"
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                check[candidate]["sha256"],
            )
            forecast = pd.read_csv(path)
            self.assertEqual(len(forecast), 28512)
            self.assertEqual(list(forecast), ["id", "sales"])
            self.assertTrue(forecast.id.is_unique and forecast.id.equals(previous.id))
            self.assertTrue(
                np.isfinite(forecast.sales).all() and forecast.sales.ge(0).all()
            )
            if candidate == "day1":
                self.assertTrue(previous.loc[1782:].equals(forecast.loc[1782:]))
                self.assertEqual(int(forecast.sales.ne(previous.sales).sum()), 648)

    def test_weights(self):
        config = json.loads((R / "lock.json").read_text())
        grid = pd.read_csv(R / "grid.csv")
        self.assertEqual(len(grid), 286)
        self.assertTrue(set(config["dev"]).isdisjoint(config["hold"]))
        np.testing.assert_allclose(np.array(config["weights"]).sum(1), 1.0)
        np.testing.assert_allclose(grid.iloc[0, :4].to_numpy(), [0.4, 0.3, 0.3, 0])

    def test_aggregation(self):
        metrics = pd.read_csv(R / "metrics.csv")
        errors = pd.read_csv(R / "family_errors.csv")
        summary = pd.read_csv(R / "summary.csv")
        for row in summary.itertuples():
            by_family = errors[errors.group == row.group]
            by_window = metrics[metrics.group == row.group]
            self.assertEqual(len(by_family), 33 * row.windows)
            actual = np.sqrt(by_family[["previous_mse", "v2_mse"]].mean())
            np.testing.assert_allclose(actual, [row.old, row.v2], atol=1e-6)
            np.testing.assert_allclose(
                np.sqrt(by_window[["old", "blend"]].pow(2).mean()), actual, atol=1e-6
            )

    def test_overlap(self):
        m = pd.read_csv(R / "metrics.csv")
        windows = m[m.group.isin(["dev", "hold"])]
        dates = [
            dt
            for row in windows.itertuples()
            for dt in pd.date_range(row.first, row.last)
        ]
        self.assertEqual(len(dates), 14 * 16)
        self.assertEqual(len(set(dates)), len(dates))
        self.assertEqual(
            set(m[m.group.isin(["full", "followup"])].origin),
            {"2017-01-15", "2017-05-01"},
        )


if __name__ == "__main__":
    unittest.main()
