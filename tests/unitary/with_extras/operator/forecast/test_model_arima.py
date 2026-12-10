#!/usr/bin/env python
# -*- coding: utf-8; -*-

# Copyright (c) 2023 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/


import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pmdarima as pm

from ads.opctl.operator.lowcode.forecast.const import SpeedAccuracyMode, SupportedModels
from ads.opctl.operator.lowcode.forecast.model.arima import ArimaOperatorModel


class TestArimaOperatorModel(unittest.TestCase):
    def test_local_explanations_reconstruct_each_forecast_step(self):
        for with_drivers in (True, False):
            with self.subTest(with_drivers=with_drivers):
                _assert_local_reconciliation(with_drivers)


def _assert_local_reconciliation(with_drivers):
    history_size = 36
    dates = pd.date_range("2022-01-01", periods=history_size + 6, freq="MS")
    rng = np.random.default_rng(31)
    residuals = rng.normal(size=len(dates))
    for i in range(1, len(residuals)):
        residuals[i] += 0.7 * residuals[i - 1]
    historical_target = 30 + residuals[:history_size]
    data = pd.DataFrame({"Date": dates, "Target": np.nan})
    if with_drivers:
        data["Promo"] = np.where(np.arange(len(dates)) % 3 == 0, "yes", "no")
        data["Spend"] = rng.uniform(2, 8, size=len(dates))
        historical_target += (4 * (data["Promo"] == "yes") + 2 * data["Spend"]).iloc[:history_size]
    data.loc[: history_size - 1, "Target"] = historical_target
    history = data.iloc[:history_size]
    horizon = data.iloc[history_size:]
    spec = SimpleNamespace(
        datetime_column=SimpleNamespace(name="Date"),
        explanations_accuracy_mode=SpeedAccuracyMode.FAST_APPROXIMATE,
        generate_explanations=True,
        generate_global_explanations=False,
        generate_local_explanations=True,
        model=SupportedModels.Arima,
        target_category_columns=["Series"],
        target_column="Target",
        tuning=None,
    )
    datasets = SimpleNamespace(
        _datetime_column_name="Date",
        get_data_by_series=lambda include_horizon=True: {"A": data if include_horizon else history},
        get_horizon_at_series=lambda s_id: horizon,
    )
    operator = ArimaOperatorModel(SimpleNamespace(spec=spec), datasets)
    encoded = operator.preprocess(data.copy(), "A")
    drivers = encoded.drop(columns="Target")
    model = pm.ARIMA(order=(1, 0, 0)).fit(
        encoded["Target"].iloc[:history_size],
        X=drivers.iloc[:history_size] if with_drivers else None,
    )
    operator.models = {
        "A": {"model": model, "le": operator.le["A"], "predict_component_cols": drivers.columns}
    }
    future_drivers = drivers.iloc[history_size:]
    forecast = model.predict(n_periods=6, X=future_drivers if with_drivers else None)

    operator.explain_model()

    assert operator.errors_dict == {}
    result = operator.local_explanation["A"]
    np.testing.assert_array_equal(result["Date"], horizon["Date"])
    np.testing.assert_allclose(result.drop(columns="Date").sum(axis=1), forecast, atol=1e-9)
    np.testing.assert_array_equal(result[["Target", "date_importance"]], 0.0)
    if with_drivers:
        mean_drivers = drivers.iloc[history_size - 5 : history_size].mean()
        expected_bases = []
        for step in range(1, 7):
            scenario = future_drivers.iloc[:step].astype(float).copy()
            scenario.iloc[-1] = mean_drivers
            expected_bases.append(model.predict(n_periods=step, X=scenario).iloc[-1])
        np.testing.assert_allclose(result["base_value"], expected_bases, atol=1e-9)
        assert np.ptp(result["base_value"]) > 0.01
    else:
        np.testing.assert_allclose(result["base_value"], forecast, atol=1e-9)
