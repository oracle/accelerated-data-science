import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ads.opctl.operator.lowcode.forecast.model.factory import ForecastOperatorModelFactory
from ads.opctl.operator.lowcode.forecast.model.forecast_datasets import ForecastDatasets
from ads.opctl.operator.lowcode.forecast.operator_config import ForecastOperatorConfig


class TestTreeForecastLocalExplanations(unittest.TestCase):
    def test_csv_reconciles_every_forecast_month(self):
        cases = (
            ("FAST_APPROXIMATE", False, 6, 12),
            ("FAST_APPROXIMATE", True, 6, 12),
            ("BALANCED", True, 6, 0),
            ("BALANCED", False, 6, 0),
            ("BALANCED", False, 14, 12),
            ("HIGH_ACCURACY", True, 14, 12),
        )
        for model_name in ("xgbforecast", "lgbforecast"):
            for mode, direct, horizon, difference in cases:
                with self.subTest(model=model_name, mode=mode, direct=direct,
                                  horizon=horizon, difference=difference):
                    self.assert_csv_reconciliation(model_name, mode, direct, horizon, difference)

    def assert_csv_reconciliation(self, model_name, mode, direct, horizon, difference):
        history_length = 144
        dates = pd.date_range("2012-01-01", periods=history_length + horizon, freq="MS")
        time = np.arange(len(dates))
        history = []
        additional = []
        for series, shift in (("A", 0), ("B", 8)):
            driver = 10 + np.sin(time / 2) + shift
            sales = 40 + 3 * driver + 0.9 * time + 4 * np.sin(time * np.pi / 6)
            history.append(pd.DataFrame({
                "Date": dates[:history_length], "Product": series, "Sales": sales[:history_length],
            }))
            additional.append(pd.DataFrame({"Date": dates, "Product": series, "Driver": driver}))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pd.concat(history).to_csv(path / "history.csv", index=False)
            pd.concat(additional).to_csv(path / "additional.csv", index=False)
            config = ForecastOperatorConfig.from_dict({
                "kind": "operator", "type": "forecast", "version": "v1",
                "spec": {
                    "historical_data": {"url": str(path / "history.csv")},
                    "additional_data": {"url": str(path / "additional.csv")},
                    "datetime_column": {"name": "Date", "format": "%Y-%m-%d"},
                    "output_directory": {"url": folder},
                    "target_category_columns": ["Product"],
                    "target_column": "Sales",
                    "horizon": horizon,
                    "model": model_name,
                    "preprocessing": {"enabled": False},
                    "generate_local_explanations": True,
                    "generate_global_explanations": False,
                    "explanations_accuracy_mode": mode,
                    "model_kwargs": {"recursive_models": direct, "Differences": difference},
                },
            })
            datasets = ForecastDatasets(config)
            model = ForecastOperatorModelFactory.get_model(config, datasets)
            model.generate_report()
            self.assertFalse(model.errors_dict, model.errors_dict)

            keys = ["Series", "Date"]
            forecast = pd.read_csv(path / config.spec.forecast_filename)
            forecast = forecast.dropna(subset=["forecast_value"]).set_index(keys).sort_index()
            local = pd.read_csv(path / config.spec.local_explanation_filename)
            local = local.set_index(keys).sort_index()
            self.assertEqual(len(forecast), 2 * horizon)
            self.assertIn("base_value", local)
            pd.testing.assert_index_equal(local.index, forecast.index)
            terms = local.drop(columns="Unnamed: 0", errors="ignore")
            # Four-decimal output rounding, plus floating-point error in the tree estimator.
            np.testing.assert_allclose(
                terms.sum(axis=1, skipna=False), forecast["forecast_value"],
                atol=5e-5 * len(terms.columns), rtol=1e-6,
            )
