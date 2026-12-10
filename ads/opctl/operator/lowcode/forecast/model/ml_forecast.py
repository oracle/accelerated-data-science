#!/usr/bin/env python

# Copyright (c) 2024 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

import copy
import traceback
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import shap

from ads.common.decorator import runtime_dependency
from ads.opctl import logger
from .base_model import ForecastOperatorBaseModel
from .forecast_datasets import ForecastDatasets, ForecastOutput
from ..const import ForecastOutputColumns, SpeedAccuracyMode
from ..operator_config import ForecastOperatorConfig
from ads.opctl.operator.lowcode.common.utils import normalize_frequency


class MLForecastBaseModel(ForecastOperatorBaseModel, ABC):
    def __init__(self, config: ForecastOperatorConfig, datasets: ForecastDatasets):
        super().__init__(config=config, datasets=datasets)
        self.global_explanation = {}
        self.local_explanation = {}
        self.formatted_global_explanation = None
        self.formatted_local_explanation = None
        self.date_col = config.spec.datetime_column.name
        self.data_train = self.datasets.get_all_data_long(include_horizon=False)
        self.data_test = self.datasets.get_all_data_long_forecast_horizon()
        self.full_dataset_with_prediction = None
        self.shap_data = []
        self.local_shap_data = {}
        self.model_name = ""
        self.model_description = ""
        self.models = {}

    @runtime_dependency(
        module="mlforecast",
        err_msg="MLForecast is not installed, please install it with 'pip install mlforecast'",
    )
    def set_model_config(self, freq, model_kwargs):
        from mlforecast.lag_transforms import ExpandingMean, RollingMean
        from mlforecast.target_transforms import Differences
        seasonal_map = {
            "H": 24,
            "D": 7,
            "W": 52,
            "M": 12,
            "Q": 4,
            "Y": 1,
        }
        normalised_freq = normalize_frequency(freq)
        sp = seasonal_map.get(normalised_freq.upper(), 7)
        series_lengths = self.data_train.groupby(ForecastOutputColumns.SERIES).size()
        min_len = series_lengths.min()
        logger.info(f"Minimum series has {min_len} datapoints")
        max_allowed = min(min_len - sp, min_len // 2)
        default_lags = []
        for l in [1, sp, 2 * sp]:
            default_lags.append(l)
            if sum(default_lags) > max_allowed:
                default_lags.pop()
                break
        lags = model_kwargs.get("lags", default_lags)

        default_roll = 2 * sp
        roll = model_kwargs.get("RollingMean", default_roll)

        default_diff = sp if sp <= max_allowed else None
        diff = model_kwargs.get("Differences", default_diff)
        target_transforms = []
        if diff is not None and 0 < diff < max_allowed:
            target_transforms = [Differences([diff])]
        return {
            "target_transforms": target_transforms,
            "lags": lags,
            "lag_transforms": {
                1: [ExpandingMean()],
                sp: [RollingMean(window_size=roll, min_samples=1)]
            }
        }

    @abstractmethod
    def _train_model(self, data_train, data_test, model_kwargs) -> pd.DataFrame:
        """
        Build the model.
        The method that needs to be implemented on the particular model level.
        """

    @abstractmethod
    def get_model_kwargs(self) -> pd.DataFrame:
        """
        Build the model.
        The method that needs to be implemented on the particular model level.
        """

    def _build_model(self) -> pd.DataFrame:
        self.forecast_output = ForecastOutput(
            confidence_interval_width=self.spec.confidence_interval_width,
            horizon=self.spec.horizon,
            target_column=self.original_target_column,
            dt_column=self.date_col,
        )
        self._train_model(self.data_train, self.data_test, self.get_model_kwargs())
        return self.forecast_output.get_forecast_long()

    def explain_model(self):
        self.local_explanation = (
            self.local_shap_data.copy() if self.spec.generate_local_explanations else {}
        )
        self.global_explanation = {}
        self.formatted_global_explanation = None
        self.formatted_local_explanation = None
        global_expl = []
        for record in self.shap_data:
            series_id = record["series_id"]
            if self.spec.generate_global_explanations:
                values = record["shap_values"]
                if len(values) > self.spec.horizon:
                    values = self.drop_horizon(values)
                values = values.drop(
                    columns=[ForecastOutputColumns.SERIES, "base_value"], errors="ignore"
                )
                importance = np.abs(values.mean())
                importance.name = series_id
                global_expl.append(importance)
        if global_expl:
            self.global_explanation = pd.concat(global_expl, axis=1)
            self.formatted_global_explanation = self.global_explanation / self.global_explanation.sum(axis=0) * 100
        if self.local_explanation:
            self.formatted_local_explanation = pd.concat(self.local_explanation.values())

    def _generate_report(self):
        """
        Generates the report for the model
        """
        import report_creator as rc

        sec2_text = rc.Block(
            rc.Heading(f"{self.model_name} Model Parameters", level=2),
            rc.Text(f"These are the parameters used for the {self.model_name} model."),
        )

        k, v = next(iter(self.model_parameters.items()))
        sec_2 = rc.Html(
            pd.DataFrame(list(v.items())).to_html(index=False, header=False),
        )

        all_sections = [sec2_text, sec_2]

        if self.spec.generate_explanations:
            try:
                # If the key is present, call the "explain_model" method
                self._generate_shap_tree_explanations()
                self.explain_model()

                global_explanation_section, local_explanation_section = self.generate_explanation_report_from_data()

                # Append the global explanation text and section to the "all_sections" list
                all_sections.extend(
                    section for section in (global_explanation_section, local_explanation_section)
                    if section is not None
                )
            except Exception as e:
                # Do not fail the whole run due to explanations failure
                logger.error(f"Failed to generate Explanations with error: {e}.")
                logger.error(f"Full Traceback: {traceback.format_exc()}")
                self.errors_dict["explainer_error"] = str(e)
                self.errors_dict["explainer_error_error"] = traceback.format_exc()
        model_description = rc.Text(self.model_description)

        return model_description, all_sections

    def _generate_shap_tree_explanations(self):
        self.shap_data = []
        self.local_shap_data = {}
        if self.spec.generate_local_explanations:
            local = self._local_tree_explanations()
            self.local_shap_data = {
                series_id: frame
                for series_id, frame in local.groupby(ForecastOutputColumns.SERIES, sort=False)
            }
        if self.spec.generate_global_explanations:
            self._generate_global_tree_explanations()

    def _predict_with_local_features(self, fcst, **kwargs):
        """Capture the point forecast's actual feature inputs when local SHAP is requested."""
        if not self.spec.generate_local_explanations:
            return fcst.predict(**kwargs)

        point_model = fcst.models_["forecast"]
        batches_per_model = 1 if isinstance(point_model, list) else kwargs["h"]
        first_batch = list(fcst.models_).index("forecast") * batches_per_model
        batches = []
        batch_number = 0

        def capture(features):
            nonlocal batch_number
            if first_batch <= batch_number < first_batch + batches_per_model:
                batches.append(features.copy())
            batch_number += 1
            return features

        forecast = fcst.predict(before_predict_callback=capture, **kwargs)
        self._local_feature_batches = batches
        self._local_forecast_keys = forecast[[ForecastOutputColumns.SERIES, self.date_col]].copy()
        return forecast

    def _local_tree_explanations(self):
        """Explain every point forecast using its estimator, feature row and target units."""
        horizon = self.spec.horizon
        point_model = self.fcst.models_["forecast"]
        batches = self._local_feature_batches
        if isinstance(point_model, list):
            # Direct models share the feature row evaluated at the forecast origin.
            features, = batches
            explainers = [shap.TreeExplainer(model) for model in point_model]
            batches = [features] * horizon
        else:
            explainers = [shap.TreeExplainer(point_model)] * horizon
        if len(batches) != horizon or len(explainers) != horizon:
            raise ValueError("Local explanations require feature rows for the full forecast horizon.")

        values_by_step = []
        baselines_by_step = []
        for explainer, features in zip(explainers, batches):
            values_by_step.append(explainer.shap_values(features))
            baselines_by_step.append(np.asarray(explainer.expected_value).item())
        # Keep the axes in series, forecast step, and feature order for the export.
        values = np.stack(values_by_step, axis=1).astype(float)
        baselines = np.broadcast_to(baselines_by_step, values.shape[:2]).copy()
        self._restore_local_target_units(values, baselines)

        keys = self._local_forecast_keys
        shap_df = pd.DataFrame(
            values.reshape(len(keys), -1), columns=batches[0].columns,
        )
        local = self._aggregate_shap(shap_df, keys, include_all=True)
        local["base_value"] = baselines.reshape(-1)
        return local

    def _restore_local_target_units(self, values, baselines):
        """Undo target differences while assigning observed history to the baseline."""
        from mlforecast.grouped_array import GroupedArray

        series_count, horizon = baselines.shape
        indptr = np.arange(series_count + 1) * horizon
        ts = self.fcst.ts
        for transform in reversed(ts.target_transforms or []):
            baseline_array = GroupedArray(
                baselines.ravel().astype(ts.ga.data.dtype), indptr,
            )
            baselines[:] = transform.inverse_transform(baseline_array).data.reshape(baselines.shape)
            for period in reversed(transform.differences):
                # Restored earlier forecasts contribute when the lag is inside the horizon.
                for step in range(period, horizon):
                    values[:, step] += values[:, step - period]

    def _generate_global_tree_explanations(self):
        """Compute the sampled tree contributions used for global importance."""
        dataset = self.full_dataset_with_prediction
        model_kwargs = self.spec.model_kwargs
        try:
            # Preprocess data to get features
            model_columns = [
                                ForecastOutputColumns.SERIES
                            ] + dataset.select_dtypes(exclude=["object"]).columns.to_list()

            forecast = copy.copy(self.fcst)
            forecast.ts = copy.deepcopy(self.fcst.ts)
            X, _ = forecast.preprocess(
                df=dataset[model_columns],
                id_col=ForecastOutputColumns.SERIES,
                time_col=self.date_col,
                target_col=self.original_target_column,
                static_features=model_kwargs.get("static_features", []),
                return_X_y=True,
            )
            X[ForecastOutputColumns.SERIES] = dataset[ForecastOutputColumns.SERIES][len(dataset) - len(X):]
            X[self.dt_column_name] = dataset[self.dt_column_name][len(dataset) - len(X):]

            # Get the forecast models
            forecast_models = self.fcst.models_["forecast"]
            self.shap_data = []

            shap_cols = [col for col in X.columns.tolist() if
                         col not in [ForecastOutputColumns.SERIES, self.dt_column_name]]

            ratio = SpeedAccuracyMode.ratio[self.spec.explanations_accuracy_mode]
            logger.debug(
                "Using multiple model for all horizons"
                if isinstance(forecast_models, list)
                else "Using single model for all horizons"
            )

            for s_id in self.datasets.list_series_ids():
                series_df = X[X[ForecastOutputColumns.SERIES] == s_id]
                series_df = series_df.tail(
                    max(int(len(series_df) * ratio), 5)
                ).reset_index(drop=True)

                shap_values, base_values = self._compute_shap_values(
                    series_df=series_df,
                    forecast_models=forecast_models,
                    shap_cols=shap_cols,
                    return_base_values=True,
                )

                shap_df = pd.DataFrame(shap_values, columns=shap_cols)

                aggregated_shap_df = self._aggregate_shap(
                    shap_df=shap_df,
                    series_df=series_df,
                )

                aggregated_shap_df["base_value"] = base_values
                self.shap_data.append({
                    "series_id": s_id,
                    "shap_values": aggregated_shap_df,
                })

            self.shap_data[0]['shap_values'].to_csv("shap_df", index=False)

        except Exception as e:
            logger.error(f"Failed to generate SHAP explanations: {e}")
            logger.error(traceback.format_exc())
            self.errors_dict["shap_explainer_error"] = str(e)

    def _compute_shap_values(
            self,
            series_df: pd.DataFrame,
            forecast_models,
            shap_cols,
            return_base_values=False,
    ):
        """Compute contributions and optionally the matching baseline for each row."""
        shap_chunks = []
        base_chunks = []

        def append_explanation(explainer, data):
            shap_chunks.append(explainer.shap_values(data))
            if return_base_values:
                baseline = np.asarray(explainer.expected_value).item()
                base_chunks.append(np.full(len(data), baseline))

        if isinstance(forecast_models, list):
            base_explainer = shap.TreeExplainer(forecast_models[0])
            horizon_rows = min(len(series_df), len(forecast_models))
            split = len(series_df) - horizon_rows
            training_df = series_df.iloc[:split]
            horizon_df = series_df.iloc[split:]
            if len(training_df) > 0:
                append_explanation(base_explainer, training_df[shap_cols])
            for ind, model in enumerate(forecast_models[:len(horizon_df)]):
                append_explanation(
                    shap.TreeExplainer(model), horizon_df[shap_cols].iloc[[ind]]
                )
        else:
            append_explanation(shap.TreeExplainer(forecast_models), series_df[shap_cols])

        values = np.concatenate(shap_chunks, axis=0)
        if return_base_values:
            return values, np.concatenate(base_chunks)
        return values

    def _map_feature_to_base(self, feature_name):
        if feature_name.startswith(("lag", "rolling", "expanding")):
            return self.original_target_column
        if feature_name in ["year", "month", "day", "dayofweek", "dayofyear"]:
            return ForecastOutputColumns.DATE_IMPORTANCE
        return feature_name

    def _aggregate_shap(self, shap_df: pd.DataFrame, series_df: pd.DataFrame, include_all=False):
        aggregated_shap = {}

        for col in shap_df.columns:
            base_col = self._map_feature_to_base(col)
            aggregated_shap.setdefault(base_col, 0)
            aggregated_shap[base_col] += shap_df[col]

        aggregated_shap_df = pd.DataFrame(aggregated_shap)

        aggregated_shap_df[ForecastOutputColumns.SERIES] = (
            series_df[ForecastOutputColumns.SERIES].values
        )
        aggregated_shap_df[self.dt_column_name] = (
            series_df[self.dt_column_name].values
        )

        columns = self.full_dataset_with_prediction.columns.tolist() + [ForecastOutputColumns.DATE_IMPORTANCE]
        columns = [col for col in columns if col in aggregated_shap_df.columns]
        if include_all:
            columns.extend(col for col in aggregated_shap_df.columns if col not in columns)
        aggregated_shap_df = aggregated_shap_df[columns]
        aggregated_shap_df.set_index(self.dt_column_name, inplace=True)

        return aggregated_shap_df
