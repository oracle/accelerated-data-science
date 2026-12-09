#!/usr/bin/env python
# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from ads.opctl.operator.lowcode.forecast.const import ForecastOutputColumns
from ads.opctl.operator.lowcode.forecast.model.base_model import ForecastOperatorBaseModel
from ads.opctl.operator.lowcode.forecast.model.ml_forecast import MLForecastBaseModel


class TestLocalBaseValues(unittest.TestCase):
    def test_permutation_explanation_preserves_row_base_values(self):
        dates = pd.date_range("2026-01-01", periods=2)
        data = pd.DataFrame({"ds": dates, "driver": [3.0, 4.0]})
        model = SimpleNamespace(
            datasets=SimpleNamespace(get_horizon_at_series=lambda s_id: data.copy()),
            spec=SimpleNamespace(datetime_column=SimpleNamespace(name="ds")),
            original_target_column="target",
            local_explanation={},
        )
        explainer = Mock(return_value=SimpleNamespace(
            values=np.array([[1.0, 2.0], [3.0, 4.0]]),
            base_values=np.array([10.0, 20.0]),
        ))
        ForecastOperatorBaseModel.local_explainer(model, explainer, "A", "ds")
        result = model.local_explanation["A"]
        np.testing.assert_array_equal(result["base_value"], [10.0, 20.0])
        np.testing.assert_array_equal(result["driver"], [2.0, 4.0])
        np.testing.assert_array_equal(result[ForecastOutputColumns.DATE], dates)

    def test_default_date_column_preserves_time_attribution(self):
        dates = pd.date_range("2026-01-01", periods=2)
        data = pd.DataFrame({"Date": dates, "driver": [3.0, 4.0]})
        model = SimpleNamespace(
            datasets=SimpleNamespace(get_horizon_at_series=lambda s_id: data.copy()),
            spec=SimpleNamespace(datetime_column=SimpleNamespace(name="Date")),
            original_target_column="target", local_explanation={},
        )
        explainer = Mock(return_value=SimpleNamespace(
            values=np.array([[1.0, 2.0], [3.0, 4.0]]), base_values=np.array([10.0, 20.0]),
        ))
        ForecastOperatorBaseModel.local_explainer(model, explainer, "A", "Date")
        result = model.local_explanation["A"]
        np.testing.assert_array_equal(result[ForecastOutputColumns.DATE_IMPORTANCE], [1.0, 3.0])
        np.testing.assert_array_equal(result[ForecastOutputColumns.DATE], dates)
        np.testing.assert_allclose(result[[ForecastOutputColumns.DATE_IMPORTANCE, "driver", "base_value"]].sum(axis=1), [13., 27.])

    def test_real_permutation_baseline_and_contributions(self):
        import shap

        dates = pd.date_range("2026-01-01", periods=2)
        data = pd.DataFrame({"ds": dates, "driver": [3.0, 4.0]})
        background = pd.DataFrame({"ds": [0.0, 1.0], "driver": [1.0, 2.0]})
        explainer = shap.PermutationExplainer(
            lambda values: 10.0 + 2.0 * np.asarray(values)[:, 1], background
        )
        model = SimpleNamespace(
            datasets=SimpleNamespace(get_horizon_at_series=lambda s_id: data.copy()),
            spec=SimpleNamespace(datetime_column=SimpleNamespace(name="ds")),
            original_target_column="target", local_explanation={},
        )
        ForecastOperatorBaseModel.local_explainer(model, explainer, "A", "ds")
        result = model.local_explanation["A"]
        np.testing.assert_allclose(result["base_value"], [13.0, 13.0])
        np.testing.assert_allclose(result[["ds", "driver", "base_value"]].sum(axis=1), [16.0, 18.0])

    def test_real_tree_baselines_reconstruct_each_horizon_model(self):
        from sklearn.tree import DecisionTreeRegressor

        x = pd.DataFrame({"driver": [1.0, 2.0, 3.0, 4.0]})
        models = [DecisionTreeRegressor(random_state=0).fit(x, offset + 2*x["driver"])
                  for offset in (10.0, 20.0)]
        future = x.tail(2)
        values, bases = MLForecastBaseModel._compute_shap_values(
            None, future, models, ["driver"], return_base_values=True
        )
        expected = [model.predict(future.iloc[[index]])[0] for index, model in enumerate(models)]
        np.testing.assert_allclose(bases + values.sum(axis=1), expected)
        self.assertNotEqual(bases[0], bases[1])

    @staticmethod
    def tree_explainer(model):
        return SimpleNamespace(
            expected_value=np.array([model]),
            shap_values=lambda data: data.to_numpy() - model,
        )

    @patch("ads.opctl.operator.lowcode.forecast.model.ml_forecast.shap.TreeExplainer")
    def test_single_tree_base_value_reconstructs_predictions(self, tree):
        tree.side_effect = self.tree_explainer
        values, bases = MLForecastBaseModel._compute_shap_values(
            SimpleNamespace(), pd.DataFrame({"driver": [11.0, 12.0, 13.0]}), 10, ["driver"], return_base_values=True
        )
        np.testing.assert_array_equal(bases, [10.0, 10.0, 10.0])
        np.testing.assert_allclose(bases + values.sum(axis=1), [11.0, 12.0, 13.0])

    @patch("ads.opctl.operator.lowcode.forecast.model.ml_forecast.shap.TreeExplainer")
    def test_direct_trees_use_each_horizon_base_value(self, tree):
        tree.side_effect = self.tree_explainer
        for inputs, expected_bases in [
            ([11.0, 12.0, 23.0], [10.0, 10.0, 20.0]),
            ([12.0, 23.0], [10.0, 20.0]),
        ]:
            with self.subTest(inputs=inputs):
                values, bases = MLForecastBaseModel._compute_shap_values(
                    SimpleNamespace(), pd.DataFrame({"driver": inputs}), [10, 20], ["driver"], return_base_values=True
                )
                np.testing.assert_array_equal(bases, expected_bases)
                np.testing.assert_allclose(bases + values.sum(axis=1), inputs)

    def test_tree_formatting_keeps_base_out_of_global_importance(self):
        index = pd.date_range("2026-01-01", periods=3)
        frames = [pd.DataFrame({
            "driver": [1.0, 2.0, 3.0],
            "base_value": [base, base, base + 1],
            ForecastOutputColumns.SERIES: series,
        }, index=index) for series, base in [("A", 10.0), ("B", 20.0)]]
        model = SimpleNamespace(
            local_shap_data={series: frame.tail(2) for series, frame in zip(["A", "B"], frames)},
            shap_data=[{"series_id": series, "shap_values": frame}
                       for series, frame in zip(["A", "B"], frames)],
            spec=SimpleNamespace(horizon=2, generate_local_explanations=True, generate_global_explanations=True),
            drop_horizon=lambda frame: frame.head(-2),
        )
        MLForecastBaseModel.explain_model(model)
        np.testing.assert_array_equal(
            model.formatted_local_explanation["base_value"], [10.0, 11.0, 20.0, 21.0]
        )
        self.assertNotIn("base_value", model.formatted_global_explanation.index)
        np.testing.assert_allclose(model.formatted_global_explanation.loc["driver"], 100)

    @patch("ads.opctl.operator.lowcode.forecast.model.base_model.write_data")
    def test_csv_and_returned_results_include_rounded_base_value(self, write_data):
        def save_csv(data, filename, format, storage_options, index):
            data.to_csv(filename, index=index)

        write_data.side_effect = save_csv
        with tempfile.TemporaryDirectory() as folder:
            model = SimpleNamespace(
                spec=SimpleNamespace(
                    output_directory=SimpleNamespace(url=folder),
                    generate_report=False,
                    generate_forecast_file=False,
                    generate_metrics=False,
                    generate_explanations=True,
                    generate_local_explanations=True,
                    generate_global_explanations=False,
                    generate_explanation_files=True,
                    generate_model_parameters=False,
                    generate_model_pickle=False,
                    local_explanation_filename="local_explanations.csv",
                    global_explanation_filename="global_explanations.csv",
                ),
                target_cat_col=["series"],
                formatted_global_explanation=pd.DataFrame(),
                formatted_local_explanation=pd.DataFrame({"base_value": [10.123456, 20.987654]}),
                errors_dict={},
            )
            results = ForecastOperatorBaseModel._save_report(
                model, (), pd.DataFrame(), None, None, None
            )
            path = Path(folder) / "local_explanations.csv"
            saved = pd.read_csv(path)
        np.testing.assert_array_equal(saved["base_value"], [10.1235, 20.9877])
        np.testing.assert_array_equal(results.get_local_explanations()["base_value"], saved["base_value"])


if __name__ == "__main__":
    unittest.main()
