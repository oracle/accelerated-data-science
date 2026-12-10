"""Independent explanation flags using the existing shared accuracy mode."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml
from cerberus import Validator

from ads.opctl.operator.lowcode.forecast.const import SpeedAccuracyMode
from ads.opctl.operator.lowcode.forecast.operator_config import (
    DateTimeColumn, ForecastOperatorConfig, ForecastOperatorSpec, OutputDirectory, Tuning,
)
from ads.opctl.operator.lowcode.forecast.model.base_model import ForecastOperatorBaseModel
from ads.opctl.operator.lowcode.forecast.model.prophet import ProphetOperatorModel
from ads.opctl.operator.lowcode.forecast.model.neuralprophet import NeuralProphetOperatorModel
from ads.opctl.operator.lowcode.forecast.model.ml_forecast import MLForecastBaseModel
from ads.opctl.operator.lowcode.forecast.model.automlx import AutoMLXOperatorModel
from ads.opctl.operator.lowcode.forecast.model.factory import ForecastOperatorModelFactory
from ads.opctl.operator.lowcode.forecast.model_evaluator import ModelEvaluator


class FakePermutationExplainer:
    instances = []

    def __init__(self, model, masker):
        self.background_rows = len(masker)
        self.calls = []
        self.instances.append(self)

    def shap_values(self, data):
        self.calls.append(len(data))
        return np.ones(data.shape)

    def __call__(self, data):
        return SimpleNamespace(
            values=self.shap_values(data), base_values=np.full(len(data), 10.0)
        )


class DummyModel(ForecastOperatorBaseModel):
    def _build_model(self):
        raise AssertionError('A supplied forecast should not be rebuilt')

    def _generate_report(self):
        self.explain_model()
        sections = self.generate_explanation_report_from_data()
        return None, [section for section in sections if section is not None]

    def get_explain_predict_fn(self, series_id, fcst_col_name='yhat'):
        return lambda data: np.zeros(len(data))


def make_model(**settings):
    spec = ForecastOperatorSpec(
        model='arima', target_column='Sales', horizon=3,
        datetime_column=DateTimeColumn(name='Date', format='%Y-%m-%d'),
        generate_report=False, generate_metrics=False, generate_forecast_file=False,
        what_if_analysis=None, tuning=Tuning(n_trials=1), **settings,
    )
    history = pd.DataFrame({
        'Date': pd.date_range('2020-01-01', periods=12, freq='MS'),
        'Sales': np.arange(12, dtype=float), 'Driver': np.arange(12, dtype=float),
    })
    future = pd.DataFrame({
        'Date': pd.date_range('2021-01-01', periods=3, freq='MS'),
        'Sales': [np.nan]*3, 'Driver': [12., 13., 14.],
    })
    datasets = Mock(_datetime_column_name='Date', test_data=None)
    datasets.get_data_by_series.return_value = {'Series 1': history}
    datasets.get_horizon_at_series.return_value = future
    model = DummyModel(ForecastOperatorConfig(spec=spec), datasets)
    model.models = {'Series 1': {'model': None}}
    return model


class ExplanationControlsTest(unittest.TestCase):
    def setUp(self):
        FakePermutationExplainer.instances = []
        self.patcher = patch('shap.PermutationExplainer', FakePermutationExplainer)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_defaults_legacy_and_explicit_flag_precedence(self):
        for legacy in (False, True):
            spec = ForecastOperatorSpec(generate_explanations=legacy)
            self.assertEqual((spec.generate_local_explanations, spec.generate_global_explanations), (legacy, legacy))
        spec = ForecastOperatorSpec(generate_explanations=True, generate_global_explanations=False)
        self.assertTrue(spec.generate_local_explanations)
        self.assertFalse(spec.generate_global_explanations)
        spec = ForecastOperatorSpec(generate_explanations=False, generate_local_explanations=True)
        self.assertTrue(spec.generate_explanations)
        self.assertFalse(spec.generate_global_explanations)
        spec = ForecastOperatorSpec(generate_explanations=True, generate_local_explanations=False, generate_global_explanations=False)
        self.assertFalse(spec.generate_explanations)

    def test_yaml_schema_and_round_trip_preserve_shared_mode(self):
        data = yaml.safe_load("""
kind: operator
type: forecast
version: v1
spec:
  historical_data:
    url: history.csv
  datetime_column:
    name: Date
  horizon: 3
  generate_local_explanations: true
  generate_global_explanations: false
  explanations_accuracy_mode: BALANCED
""")
        schema = ForecastOperatorConfig._load_schema()
        fields = {key: schema['spec']['schema'][key] for key in data['spec']}
        self.assertTrue(Validator(fields).validate(data['spec']))
        self.assertEqual(
            {key for key in schema['spec']['schema'] if key.endswith('accuracy_mode')},
            {'explanations_accuracy_mode'},
        )
        config = ForecastOperatorConfig.from_dict(data)
        self.assertTrue(config.spec.generate_local_explanations)
        self.assertFalse(config.spec.generate_global_explanations)
        self.assertEqual(config.spec.explanations_accuracy_mode, 'BALANCED')
        serialized = config.to_dict()['spec']
        for key in ('generate_explanations', 'generate_local_explanations',
                    'generate_global_explanations', 'explanations_accuracy_mode'):
            data['spec'][key] = serialized[key]
        copy = ForecastOperatorConfig.from_dict(data)
        self.assertEqual(copy.spec.explanations_accuracy_mode, 'BALANCED')
        self.assertEqual(
            {key for key in serialized if key.endswith('accuracy_mode')},
            {'explanations_accuracy_mode'},
        )

    def test_shared_mode_defaults_and_schema_validation(self):
        self.assertEqual(ForecastOperatorSpec().explanations_accuracy_mode, 'FAST_APPROXIMATE')
        self.assertEqual(ForecastOperatorSpec(explanations_accuracy_mode='BALANCED').explanations_accuracy_mode, 'BALANCED')
        schema = ForecastOperatorConfig._load_schema()['spec']['schema']
        validator = Validator({'explanations_accuracy_mode': schema['explanations_accuracy_mode']})
        self.assertTrue(validator.validate({'explanations_accuracy_mode': 'BALANCED'}))
        self.assertFalse(validator.validate({'explanations_accuracy_mode': 'UNKNOWN'}))

    def test_local_only_for_each_sampling_mode_skips_global_calls(self):
        for mode, rows in [('FAST_APPROXIMATE', 5), ('BALANCED', 6), ('HIGH_ACCURACY', 12)]:
            with self.subTest(mode=mode):
                FakePermutationExplainer.instances = []
                model = make_model(generate_local_explanations=True, explanations_accuracy_mode=mode)
                model.explain_model()
                self.assertFalse(model.global_explanation)
                self.assertEqual(len(model.local_explanation['Series 1']), 3)
                explainer = FakePermutationExplainer.instances[0]
                self.assertEqual(explainer.background_rows, rows)
                self.assertEqual(explainer.calls, [3])

    def test_global_only_does_not_evaluate_horizon(self):
        model = make_model(generate_global_explanations=True, explanations_accuracy_mode='HIGH_ACCURACY')
        model.explain_model()
        self.assertFalse(model.local_explanation)
        self.assertTrue(model.global_explanation)
        self.assertEqual(FakePermutationExplainer.instances[0].calls, [12])
        model.datasets.get_horizon_at_series.assert_not_called()

    def test_both_outputs_share_one_explainer_for_each_mode(self):
        for mode, rows in [('FAST_APPROXIMATE', 5), ('BALANCED', 6), ('HIGH_ACCURACY', 12)]:
            with self.subTest(mode=mode):
                FakePermutationExplainer.instances = []
                model = make_model(generate_explanations=True, explanations_accuracy_mode=mode)
                model.explain_model()
                self.assertEqual(len(FakePermutationExplainer.instances), 1)
                explainer = FakePermutationExplainer.instances[0]
                self.assertEqual(explainer.background_rows, rows)
                self.assertEqual(explainer.calls, [rows, 3])

    def test_disabled_explanations_do_no_work(self):
        model = make_model()
        model.explain_model()
        self.assertEqual(FakePermutationExplainer.instances, [])

    def test_shared_automlx_mode_is_validated_only_when_explanations_enabled(self):
        model = make_model(explanations_accuracy_mode='AUTOMLX')
        model.explain_model()
        self.assertEqual(FakePermutationExplainer.instances, [])
        model.spec.generate_local_explanations = True
        model.spec.generate_explanations = True
        with self.assertRaisesRegex(ValueError, 'only supported for AutoMLX'):
            model.explain_model()

    def test_csv_and_result_flags_for_precomputed_explanations(self):
        for local, global_ in [(True, False), (False, True), (True, True), (False, False)]:
            for files in (False, True):
                with self.subTest(local=local, global_=global_, files=files), tempfile.TemporaryDirectory() as folder:
                    model = make_model(generate_local_explanations=local, generate_global_explanations=global_, generate_explanation_files=files)
                    model.spec.output_directory = OutputDirectory(url=folder)
                    model.explain_model()
                    model.generate_explanation_report_from_data()
                    forecast = pd.DataFrame({'Series': ['Series 1'], 'forecast_value': [10.]})
                    result = model._save_report((), forecast, None, None, None)
                    self.assertEqual(result.get_local_explanations() is not None, local)
                    self.assertEqual(result.get_global_explanations() is not None, global_)
                    self.assertEqual((Path(folder)/model.spec.local_explanation_filename).exists(), local and files)
                    self.assertEqual((Path(folder)/model.spec.global_explanation_filename).exists(), global_ and files)

    def test_generate_report_false_retains_existing_explanation_gating(self):
        model = make_model(generate_explanations=True)
        with tempfile.TemporaryDirectory() as folder, patch.object(model, '_generate_report') as generate:
            model.spec.output_directory = OutputDirectory(url=folder)
            result = model.generate_report(result_df=pd.DataFrame({'Series': ['Series 1'], 'forecast_value': [10.]}), elapsed_time=1.)
            generate.assert_not_called()
            self.assertIsNone(result.get_local_explanations())
            self.assertIsNone(result.get_global_explanations())
            self.assertEqual(FakePermutationExplainer.instances, [])

    def test_report_sections_follow_flags(self):
        for local, global_ in [(True, False), (False, True), (True, True), (False, False)]:
            model = make_model(generate_local_explanations=local, generate_global_explanations=global_)
            model.explain_model()
            global_section, local_section = model.generate_explanation_report_from_data()
            self.assertEqual(local_section is not None, local)
            self.assertEqual(global_section is not None, global_)

    def test_native_component_models_honor_output_flags(self):
        for cls in (NeuralProphetOperatorModel,):
            for local, global_ in [(True, False), (False, True)]:
                with self.subTest(cls=cls.__name__, local=local):
                    dummy = make_model(generate_local_explanations=local, generate_global_explanations=global_)
                    model = cls.__new__(cls)
                    model.__dict__.update(dummy.__dict__)
                    model.datasets.get_additional_data_column_names.return_value = ['Driver']
                    model.explanations_info = {'Series 1': pd.DataFrame({'Sales': np.ones(15), 'Driver': np.ones(15)})}
                    model.explain_model()
                    self.assertEqual(bool(model.local_explanation), local)
                    self.assertEqual(model.formatted_global_explanation is not None, global_)

    def test_automlx_uses_shared_method_for_each_flag_combination(self):
        for mode in ('BALANCED', 'AUTOMLX'):
            for local, global_ in [(True, False), (False, True), (True, True), (False, False)]:
                with self.subTest(mode=mode, local=local, global_=global_):
                    dummy = make_model(generate_local_explanations=local, generate_global_explanations=global_, explanations_accuracy_mode=mode)
                    model = AutoMLXOperatorModel.__new__(AutoMLXOperatorModel)
                    model.__dict__.update(dummy.__dict__)
                    model.spec.model = 'automlx'
                    model.spec.additional_data = None
                    model.explainability_kwargs = {}
                    model._explain_with_shap = Mock()
                    explanation = Mock()
                    explanation.to_dataframe.return_value = pd.DataFrame({'Feature': ['Driver']*3, 'Attribution': [1., 2., 3.]})
                    library = SimpleNamespace(MLExplainer=Mock())
                    library.MLExplainer.return_value.explain_prediction.return_value = [explanation]
                    with patch.dict('sys.modules', automlx=library):
                        model.explain_model()
                    if not (local or global_):
                        model._explain_with_shap.assert_not_called()
                        library.MLExplainer.assert_not_called()
                    elif mode == 'BALANCED':
                        model._explain_with_shap.assert_called_once_with(global_, local)
                        library.MLExplainer.assert_not_called()
                    else:
                        model._explain_with_shap.assert_not_called()
                        self.assertEqual(bool(model.local_explanation), local)
                        self.assertEqual(bool(model.global_explanation), global_)

    def test_tree_sampling_retains_existing_shared_mode_behavior(self):
        from ads.opctl.operator.lowcode.forecast.const import ForecastOutputColumns
        for mode, rows in [('FAST_APPROXIMATE', 5), ('BALANCED', 6), ('HIGH_ACCURACY', 12)]:
            with self.subTest(mode=mode):
                data = pd.DataFrame({
                    ForecastOutputColumns.SERIES: ['A']*12,
                    'Date': pd.date_range('2020-01-01', periods=12, freq='MS'),
                    'Sales': np.arange(12, dtype=float), 'Driver': np.arange(12, dtype=float),
                })
                def explain(series_df, forecast_models, shap_cols, return_base_values):
                    self.assertEqual(len(series_df), rows)
                    self.assertTrue(return_base_values)
                    return np.ones((rows, len(shap_cols))), np.full(rows, 10.)
                model = SimpleNamespace(
                    full_dataset_with_prediction=data,
                    spec=SimpleNamespace(model_kwargs={}, explanations_accuracy_mode=mode),
                    fcst=SimpleNamespace(
                        preprocess=Mock(return_value=(data[['Driver']].copy(), data['Sales'])),
                        models_={'forecast': 'tree'},
                        ts=None,
                    ),
                    date_col='Date', dt_column_name='Date', original_target_column='Sales',
                    datasets=SimpleNamespace(list_series_ids=lambda: ['A']),
                    _compute_shap_values=Mock(side_effect=explain),
                    _aggregate_shap=lambda shap_df, series_df: shap_df,
                    errors_dict={},
                )
                with patch.object(pd.DataFrame, 'to_csv') as debug_csv:
                    MLForecastBaseModel._generate_global_tree_explanations(model)
                self.assertFalse(model.errors_dict)
                debug_csv.assert_called_once_with('shap_df', index=False)
                self.assertIn('base_value', model.shap_data[0]['shap_values'])

    def test_factory_retains_existing_shared_mode_selection(self):
        for mode, expected in [('FAST_APPROXIMATE', 'AUTOMLX'), ('BALANCED', 'BALANCED')]:
            model = make_model(generate_explanations=True, explanations_accuracy_mode=mode)
            model.spec.model = 'auto-select'
            with patch.object(ForecastOperatorModelFactory, 'auto_select_model', return_value='automlx'), patch.dict(ForecastOperatorModelFactory._MAP, {'automlx': Mock()}):
                ForecastOperatorModelFactory.get_model(model.config, model.datasets)
            self.assertEqual(model.spec.explanations_accuracy_mode, expected)

    def test_backtests_disable_both_outputs(self):
        model = make_model(generate_explanations=True)
        with tempfile.TemporaryDirectory() as folder:
            model.spec.output_directory = OutputDirectory(url=folder)
            result = ModelEvaluator.__new__(ModelEvaluator)._create_backtest_operator_config(model.config, 1, 'arima')
        self.assertFalse(result.spec.generate_explanations)
        self.assertFalse(result.spec.generate_local_explanations)
        self.assertFalse(result.spec.generate_global_explanations)


class ExplanationIntegrationTest(unittest.TestCase):
    def test_arima_real_shap_output_combinations_from_yaml(self):
        from ads.opctl.operator.lowcode.forecast.model.arima import ArimaOperatorModel
        from ads.opctl.operator.lowcode.forecast.model.forecast_datasets import ForecastDatasets

        dates = pd.date_range('2020-01-01', periods=27, freq='MS')
        driver = np.arange(27, dtype=float) + np.sin(np.arange(27))
        history = pd.DataFrame({'Date': dates[:24], 'Sales': 100 + 2*driver[:24] + np.cos(np.arange(24))})
        additional = pd.DataFrame({'Date': dates, 'Driver': driver})
        for local, global_ in [(True, False), (False, True), (True, True), (False, False)]:
            with self.subTest(local=local, global_=global_), tempfile.TemporaryDirectory() as folder:
                document = {
                    'kind': 'operator', 'type': 'forecast', 'version': 'v1',
                    'spec': {
                        'historical_data': {'url': str(Path(folder)/'history.csv')},
                        'additional_data': {'url': str(Path(folder)/'additional.csv')},
                        'datetime_column': {'name': 'Date', 'format': '%Y-%m-%d'},
                        'output_directory': {'url': folder},
                        'target_column': 'Sales', 'horizon': 3, 'model': 'arima',
                        'generate_report': False, 'generate_metrics': False,
                        'preprocessing': {'enabled': False},
                        'generate_model_pickle': False,
                        'generate_local_explanations': local,
                        'generate_global_explanations': global_,
                        'explanations_accuracy_mode': 'BALANCED',
                        'model_kwargs': {'seasonal': False, 'd': 0, 'start_p': 1,
                                         'max_p': 1, 'start_q': 0, 'max_q': 0,
                                         'suppress_warnings': True},
                    },
                }
                config_file = Path(folder)/'forecast.yaml'
                config_file.write_text(yaml.safe_dump(document))
                config = ForecastOperatorConfig.from_yaml(config_file.read_text())
                history.to_csv(Path(folder)/'history.csv', index=False)
                additional.to_csv(Path(folder)/'additional.csv', index=False)
                datasets = ForecastDatasets(config)
                model = ArimaOperatorModel(config, datasets)
                forecast, _ = model.build_model()
                model.explain_model()
                model.generate_explanation_report_from_data(normalize_local=True)
                result = model._save_report((), forecast, None, None, None)
                self.assertFalse(model.errors_dict, model.errors_dict)
                self.assertEqual(result.get_local_explanations() is not None, local)
                self.assertEqual(result.get_global_explanations() is not None, global_)
                if local:
                    local_values = result.get_local_explanations()
                    self.assertEqual(len(local_values), 3)
                    self.assertIn('base_value', local_values.columns)
                    self.assertTrue(np.isfinite(local_values['base_value']).all())
                    saved = pd.read_csv(Path(folder)/config.spec.local_explanation_filename)
                    np.testing.assert_allclose(saved['base_value'], local_values['base_value'])
                self.assertEqual((Path(folder)/config.spec.local_explanation_filename).exists(), local)
                self.assertEqual((Path(folder)/config.spec.global_explanation_filename).exists(), global_)
                self.assertFalse((Path(folder)/'report.html').exists())


if __name__ == '__main__':
    unittest.main()
