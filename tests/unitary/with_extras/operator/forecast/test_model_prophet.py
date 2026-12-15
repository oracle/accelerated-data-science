#!/usr/bin/env python
# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Real Prophet local SHAP baselines and independent explanation outputs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ads.opctl.operator.lowcode.forecast.const import ForecastOutputColumns
from ads.opctl.operator.lowcode.forecast.operator_config import ForecastOperatorConfig, OutputDirectory
from ads.opctl.operator.lowcode.forecast.model.forecast_datasets import ForecastDatasets
from ads.opctl.operator.lowcode.forecast.model.prophet import ProphetOperatorModel


class TestProphetOperatorModel(unittest.TestCase):
    @staticmethod
    def make_model(folder, **kwargs):
        dates = pd.date_range('2021-01-01', periods=27, freq='MS')
        driver = np.arange(27, dtype=float) + np.sin(np.arange(27))
        pd.DataFrame({'Date': dates[:24], 'Sales': 100 + 2*driver[:24] + np.cos(np.arange(24))}).to_csv(folder/'history.csv', index=False)
        pd.DataFrame({'Date': dates, 'Driver': driver}).to_csv(folder/'additional.csv', index=False)
        model_kwargs = dict(yearly_seasonality=False, weekly_seasonality=False,
                            daily_seasonality=False, uncertainty_samples=30)
        model_kwargs.update(kwargs)
        config = ForecastOperatorConfig.from_dict({
            'kind': 'operator', 'type': 'forecast', 'version': 'v1',
            'spec': {
                'historical_data': {'url': str(folder/'history.csv')},
                'additional_data': {'url': str(folder/'additional.csv')},
                'datetime_column': {'name': 'Date', 'format': '%Y-%m-%d'},
                'output_directory': {'url': str(folder)}, 'target_column': 'Sales',
                'horizon': 3, 'model': 'prophet', 'generate_report': False,
                'generate_metrics': False, 'generate_model_pickle': False,
                'preprocessing': {'enabled': False}, 'generate_local_explanations': True,
                'generate_global_explanations': True, 'explanations_accuracy_mode': 'FAST_APPROXIMATE',
                'model_kwargs': model_kwargs,
            },
        })
        config.spec.tuning = None
        config.spec.what_if_analysis = None
        config.spec.generate_model_pickle = False
        model = ProphetOperatorModel(config, ForecastDatasets(config))
        forecast, elapsed = model.build_model()
        if model.errors_dict:
            raise AssertionError(model.errors_dict)
        return model, forecast, elapsed

    def assert_local_reconstruction(self, model):
        self.assertFalse(model.errors_dict, model.errors_dict)
        series_id = next(iter(model.models))
        self.assertEqual(model.models[series_id]['model'].uncertainty_samples, 30)
        local = model.local_explanation[series_id]
        self.assertEqual(len(local), model.spec.horizon)
        self.assertIn('base_value', local)
        self.assertIn(ForecastOutputColumns.DATE_IMPORTANCE, local)
        self.assertTrue(np.isfinite(local['base_value']).all())
        numeric = local.select_dtypes(include=[np.number])
        np.testing.assert_allclose(
            numeric.sum(axis=1), model.outputs[series_id]['yhat'].tail(model.spec.horizon), atol=1e-6,
        )

    def test_real_local_baselines_and_flag_combinations(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model, forecast, _ = self.make_model(folder)
            series_id = next(iter(model.models))
            future = model.datasets.get_horizon_at_series(s_id=series_id).reset_index(drop=True)
            shuffled = pd.concat([future.iloc[[2]], future.iloc[[0]], future.iloc[[1]], future.iloc[[0]]], ignore_index=True)
            shuffled.loc[3, 'Driver'] += 1
            reference = shuffled.rename(columns={'Date': 'ds', 'Sales': 'y'}).drop(columns='y')
            expected = [model.models[series_id]['model'].predict(reference.iloc[[i]])['yhat'].iloc[0] for i in range(len(reference))]
            encoded = shuffled.copy()
            encoded['Date'] = encoded['Date'].apply(lambda value: value.timestamp())
            np.testing.assert_allclose(model.get_explain_predict_fn(series_id)(encoded), expected)
            for local, global_ in ((True, False), (False, True), (True, True), (False, False)):
                with self.subTest(local=local, global_=global_):
                    output = folder/('local_%s_global_%s' % (local, global_))
                    output.mkdir()
                    model.spec.output_directory = OutputDirectory(url=str(output))
                    model.spec.generate_local_explanations = local
                    model.spec.generate_global_explanations = global_
                    model.spec.generate_explanations = local or global_
                    with patch.object(model, '_explain_with_shap', wraps=model._explain_with_shap) as shap_call:
                        model.explain_model()
                    if local:
                        shap_call.assert_called_once_with(False, True)
                        self.assert_local_reconstruction(model)
                    else:
                        shap_call.assert_not_called()
                    self.assertEqual(bool(model.local_explanation), local)
                    self.assertEqual(model.formatted_global_explanation is not None, global_)
                    model.generate_explanation_report_from_data()
                    result = model._save_report((), forecast, None, None, None)
                    self.assertEqual(result.get_local_explanations() is not None, local)
                    self.assertEqual(result.get_global_explanations() is not None, global_)
                    if local:
                        saved = pd.read_csv(output/model.spec.local_explanation_filename)
                        self.assertIn('base_value', saved)
                        np.testing.assert_allclose(saved['base_value'], result.get_local_explanations()['base_value'])
                        reconstructed = saved.select_dtypes(include=[np.number]).drop(columns=['Unnamed: 0'], errors='ignore').sum(axis=1)
                        expected = model.outputs[next(iter(model.models))]['yhat'].tail(3)
                        np.testing.assert_allclose(reconstructed, expected, atol=3e-4)
                    if global_:
                        self.assertNotIn('base_value', model.formatted_global_explanation.index)

    def test_multiplicative_prophet_local_reconstruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            model, _, _ = self.make_model(Path(temporary), seasonality_mode='multiplicative')
            model.explain_model()
            self.assert_local_reconstruction(model)

    def test_logistic_prophet_local_reconstruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            model, _, _ = self.make_model(Path(temporary), min=0, max=500)
            model.explain_model()
            self.assert_local_reconstruction(model)

    def test_standard_report_path_returns_local_base_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            model, forecast, elapsed = self.make_model(folder)
            model.spec.generate_report = True
            model.spec.generate_global_explanations = False
            result = model.generate_report(result_df=forecast, elapsed_time=elapsed)
            self.assertIsNotNone(result.get_local_explanations())
            self.assertIn('base_value', result.get_local_explanations())
            self.assertTrue((folder/model.spec.local_explanation_filename).exists())
            self.assertTrue((folder/model.spec.report_filename).exists())
            self.assertFalse(model.errors_dict, model.errors_dict)


if __name__ == '__main__':
    unittest.main()
