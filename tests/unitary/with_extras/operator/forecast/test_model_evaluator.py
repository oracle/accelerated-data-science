# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from ads.opctl.operator.lowcode.common.errors import InsufficientDataError
from ads.opctl.operator.lowcode.forecast.model.factory import ForecastOperatorModelFactory
from ads.opctl.operator.lowcode.forecast.model_evaluator import ModelEvaluator


def test_per_series_selection_scores_historical_fits_when_backtests_are_unavailable(tmp_path):
    evaluator = ModelEvaluator(["prophet", "arima", "theta"])
    dates = pd.date_range("2025-01-01", periods=4)
    datasets = Mock()
    datasets.list_series_ids.return_value = ["short", "long", "unscoreable"]
    datasets.historical_data.get_data_for_series.return_value = pd.DataFrame(
        {"date": dates, "target": [10.0, 20.0, 30.0, 40.0]}
    )
    config = SimpleNamespace(
        spec=SimpleNamespace(
            metric="smape",
            datetime_column=SimpleNamespace(name="date"),
            target_column="target",
            output_directory=SimpleNamespace(url=str(tmp_path)),
        )
    )

    def make_candidate(candidate_config, series_data):
        model, series = candidate_config
        if series == "unscoreable" or model == "theta":
            raise ValueError("Model could not be fitted")
        # ARIMA is missing the first fitted date. Prophet must be scored on
        # the same three remaining dates, even though it fits all four.
        fitted = [10.0, 23.0, 34.0, 44.0] if model == "prophet" else [None, 20.0, 30.0, 40.0]
        forecast = pd.DataFrame({"Date": dates, "fitted_value": fitted})
        return Mock(build_model=Mock(return_value=(forecast, 0.0)))

    with (
        patch.object(evaluator, "run_all_models_for_series", side_effect=[
            InsufficientDataError("Insufficient history"), {"theta": {0: 0.0}}, {},
        ]),
        patch.object(evaluator, "_create_backtest_operator_config",
                     side_effect=lambda config, fold, model, series_id: (model, series_id)),
        patch.object(evaluator, "_build_datasets_for_series"),
        patch.object(ForecastOperatorModelFactory, "get_model", side_effect=make_candidate) as get_model,
        patch("ads.opctl.operator.lowcode.forecast.model_evaluator.write_data") as write_data,
    ):
        selection = evaluator.find_best_model_per_series(datasets, config).set_index("Series")

    assert selection["selected_model"].to_dict() == {
        "short": "arima", "long": "theta", "unscoreable": "prophet",
    }
    assert selection.loc["long", "theta"] == 0
    assert pd.isna(selection.loc["short", "theta"])
    assert get_model.call_count == 6

    reports = {
        Path(call.kwargs["filename"]).name: call.kwargs["data"]
        for call in write_data.call_args_list
    }
    assert set(reports) == {"series_back_test.csv", "series_historical_fit.csv"}
    historical_fit = reports["series_historical_fit.csv"].set_index("Series")
    assert historical_fit.index.tolist() == ["short"]
    assert json.loads(historical_fit.loc["short", "scored_dates"]) == [date.isoformat() for date in dates[1:]]
    assert historical_fit.loc["short", "arima"] == 0
    expected_prophet = round((3 / 43 + 4 / 64 + 4 / 84) * 100 / 3, 2)
    assert historical_fit.loc["short", "prophet"] == expected_prophet
    assert "arima" not in reports["series_back_test.csv"].columns
