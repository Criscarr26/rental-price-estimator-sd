import json
import unittest
from pathlib import Path

import pandas as pd

import train


BASE_DIR = Path(__file__).resolve().parents[1]


class DatasetValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(BASE_DIR / "data" / "rentals_sd.csv")

    def test_committed_dataset_is_500_synthetic_rows_and_valid(self):
        self.assertEqual(len(self.data), 500)
        train.validate_dataset(self.data)

    def test_rejects_missing_column(self):
        with self.assertRaisesRegex(ValueError, "missing required columns: price_dop"):
            train.validate_dataset(self.data.drop(columns=["price_dop"]))

    def test_rejects_missing_value(self):
        damaged = self.data.copy()
        damaged.loc[0, "area_m2"] = float("nan")
        with self.assertRaisesRegex(ValueError, "missing values"):
            train.validate_dataset(damaged)

    def test_rejects_non_numeric_values_and_non_positive_prices(self):
        damaged = self.data.copy()
        damaged["area_m2"] = damaged["area_m2"].astype(object)
        damaged.loc[0, "area_m2"] = "large"
        with self.assertRaisesRegex(ValueError, "must contain numbers"):
            train.validate_dataset(damaged)
        damaged = self.data.copy()
        damaged.loc[0, "price_dop"] = 0
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            train.validate_dataset(damaged)

    def test_committed_artifacts_retain_expected_split_and_metrics(self):
        with (BASE_DIR / "models" / "metrics.json").open(encoding="utf-8") as handle:
            metrics = json.load(handle)
        self.assertEqual(metrics["n_train"], 400)
        self.assertEqual(metrics["n_test"], 100)
        self.assertAlmostEqual(metrics["mae"], 3983.23, places=2)
        self.assertAlmostEqual(metrics["rmse"], 6749.33, places=2)
        self.assertAlmostEqual(metrics["r2"], 0.9283, places=4)


if __name__ == "__main__":
    unittest.main()
