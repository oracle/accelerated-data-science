# Copyright (c) 2023 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common.object_storage_details import ObjectStorageDetails
from ads.opctl import logger
from ads.opctl.operator.lowcode.common.const import DataColumns
from ads.opctl.operator.lowcode.common.errors import InsufficientDataError
from ads.opctl.operator.lowcode.forecast.const import (
    BACKTEST_REPORT_NAME,
    SERIES_BACKTEST_REPORT_NAME,
    SupportedModels,
    TROUBLESHOOTING_GUIDE,
)

from .model.forecast_datasets import ForecastDatasets
from .operator_config import ForecastOperatorConfig
from ads.opctl.operator.lowcode.common.utils import write_data
from ads.opctl.operator.lowcode.forecast.utils import _build_metrics_df, default_signer


class ModelEvaluator:
    """
    A class used to evaluate and determine the best model or framework from a given set of candidates.

    This class is responsible for comparing different models or frameworks based on specified evaluation
    metrics and returning the best-performing option.
    """

    def __init__(self, models, k=5, subsample_ratio=0.20):
        """
        Initializes the ModelEvaluator with a list of models, number of backtests and subsample ratio.

        Properties:
        ----------
        models (list): The list of model to be evaluated.
        k (int): The number of times each model is backtested to verify its performance.
        subsample_ratio (float): The proportion of the data used in the evaluation process.
        """
        self.models = models
        self.k = k
        self.subsample_ratio = subsample_ratio
        self.minimum_sample_count = 5

    def generate_cutoffs(self, unique_dates, horizon):
        sorted_dates = np.sort(unique_dates)
        train_window_size = [
            len(sorted_dates) - (i + 1) * horizon for i in range(self.k)
        ]
        valid_train_window_size = [ws for ws in train_window_size if ws >= horizon * 2]
        if len(valid_train_window_size) < self.k:
            logger.warning(f"Only {valid_train_window_size} backtests can be created")
        cut_offs = sorted_dates[-horizon - 1: -horizon * (self.k + 1): -horizon][
            : len(valid_train_window_size)
        ]
        return cut_offs

    def generate_k_fold_data(
            self, datasets: ForecastDatasets, operator_config: ForecastOperatorConfig
    ):
        date_col = operator_config.spec.datetime_column.name
        horizon = operator_config.spec.horizon
        historical_data = datasets.historical_data.data.reset_index()
        series_col = DataColumns.Series
        group_counts = historical_data[series_col].value_counts()

        sample_count = max(
            self.minimum_sample_count, int(len(group_counts) * self.subsample_ratio)
        )
        sampled_groups = group_counts.head(sample_count)
        sampled_historical_data = historical_data[
            historical_data[series_col].isin(sampled_groups.index)
        ]

        min_group = group_counts.idxmin()
        min_series_data = historical_data[historical_data[series_col] == min_group]
        unique_dates = min_series_data[date_col].unique()

        cut_offs = self.generate_cutoffs(unique_dates, horizon)
        if not len(cut_offs):
            raise InsufficientDataError(
                "Insufficient data to evaluate multiple models. Please specify a model "
                "instead of using auto-select."
                f"\nPlease refer to the troubleshooting guide at {TROUBLESHOOTING_GUIDE} for resolution steps."
            )
        training_datasets = [
            sampled_historical_data[sampled_historical_data[date_col] <= cut_off_date]
            for cut_off_date in cut_offs
        ]
        test_datasets = [
            sampled_historical_data[sampled_historical_data[date_col] > cut_offs[0]]
        ]
        for i, current in enumerate(cut_offs[1:]):
            test_datasets.append(
                sampled_historical_data[
                    (current < sampled_historical_data[date_col])
                    & (sampled_historical_data[date_col] <= cut_offs[i])
                    ]
            )
        all_additional = datasets.additional_data.data.reset_index()
        sampled_additional_data = all_additional[
            all_additional[series_col].isin(sampled_groups.index)
        ]
        max_historical_date = sampled_historical_data[date_col].max()
        additional_data = [
            sampled_additional_data[
                sampled_additional_data[date_col] <= max_historical_date
                ]
        ]
        for cut_off in cut_offs[:-1]:
            trimmed_additional_data = sampled_additional_data[
                sampled_additional_data[date_col] <= cut_off
                ]
            additional_data.append(trimmed_additional_data)
        return cut_offs, training_datasets, additional_data, test_datasets

    def remove_none_values(self, obj):
        if isinstance(obj, dict):
            return {
                k: self.remove_none_values(v)
                for k, v in obj.items()
                if k is not None and v is not None
            }
        else:
            return obj

    def _create_backtest_operator_config(
            self,
            operator_config,
            backtest,
            model,
            series_id=None,
    ):
        """
        Create an isolated operator config for one model evaluation.

        The returned config points to a backtesting output directory, uses the
        candidate model, removes direct input-data definitions, and disables
        outputs that are not needed during model selection.

        Parameters
        ----------
        operator_config : ForecastOperatorConfig
            Source operator configuration.
        backtest : int or None
            Backtest fold index, or None for historical-fit scoring without reports.
        model : str
            Candidate model to evaluate.
        series_id : optional
            Series identifier when running per-series backtesting.

        Returns
        -------
        ForecastOperatorConfig
            A sanitized configuration for the requested backtest run.
        """
        output_dir = operator_config.spec.output_directory.url
        if backtest is not None:
            output_parts = [output_dir, "back_testing"]
            if series_id is not None:
                output_parts.append(self._sanitize_path_component(series_id))
            output_parts.extend([str(model), str(backtest)])
            output_dir = "/".join(output_parts)
            if series_id is None or not ObjectStorageDetails.is_oci_path(output_dir):
                Path(output_dir).mkdir(parents=True, exist_ok=True)

        backtest_op_config_draft = operator_config.to_dict()
        backtest_spec = backtest_op_config_draft["spec"]
        backtest_spec["datetime_column"]["format"] = None
        backtest_spec.pop("test_data")
        backtest_spec.pop("additional_data")
        backtest_spec.pop("historical_data")
        backtest_spec["generate_report"] = False
        backtest_spec["model"] = model
        backtest_spec["model_kwargs"] = None
        backtest_spec["output_directory"] = {"url": output_dir}
        backtest_spec["target_category_columns"] = [DataColumns.Series]
        backtest_spec["generate_explanations"] = False
        backtest_spec["generate_local_explanations"] = False
        backtest_spec["generate_global_explanations"] = False
        backtest_spec["generate_model_parameters"] = False
        backtest_spec["generate_model_pickle"] = False
        backtest_spec["what_if_analysis"] = None
        if backtest is None:
            backtest_spec["previous_output_dir"] = None

        cleaned_config = self.remove_none_values(backtest_op_config_draft)

        backtest_op_config = ForecastOperatorConfig.from_dict(obj_dict=cleaned_config)
        return backtest_op_config

    def _run_all_models(
            self,
            datasets: ForecastDatasets,
            operator_config: ForecastOperatorConfig,
            series_id=None,
    ):
        """
        Run every candidate model across generated backtest folds.

        For all-series evaluation, test metrics are read from the generated
        metrics file and averaged across series. For per-series evaluation, the
        metric is extracted from the returned ``ForecastResults`` object.
        Failed model/fold combinations are logged and omitted from the returned
        metrics dictionary.

        Parameters
        ----------
        datasets : ForecastDatasets
            Forecast datasets used to build backtest folds.
        operator_config : ForecastOperatorConfig
            Operator configuration with metric and output settings.
        series_id : optional
            Series identifier for per-series backtesting.

        Returns
        -------
        dict
            Nested mapping of ``{model: {backtest_index: metric_value}}``.
        """
        cut_offs, train_sets, additional_data, test_sets = self.generate_k_fold_data(
            datasets, operator_config
        )
        metrics = {}
        date_col = operator_config.spec.datetime_column.name
        for model in self.models:
            from .model.factory import ForecastOperatorModelFactory

            metrics[model] = {}
            for i in range(len(cut_offs)):
                try:
                    backtest_operator_config = self._create_backtest_operator_config(
                        operator_config,
                        i,
                        model,
                        series_id=series_id,
                    )
                    backtest_historical_data = train_sets[i].set_index(
                        [date_col, DataColumns.Series]
                    )
                    backtest_additional_data = additional_data[i].set_index(
                        [date_col, DataColumns.Series]
                    )
                    backtest_test_data = test_sets[i].set_index(
                        [date_col, DataColumns.Series]
                    )
                    backtest_datasets = ForecastDatasets(
                        backtest_operator_config,
                        backtest_historical_data,
                        backtest_additional_data,
                        backtest_test_data,
                    )
                    results = ForecastOperatorModelFactory.get_model(
                        backtest_operator_config, backtest_datasets
                    ).generate_report()
                    if series_id is None:
                        test_metrics_filename = (
                            backtest_operator_config.spec.test_metrics_filename
                        )
                        metrics_df = pd.read_csv(
                            f"{backtest_operator_config.spec.output_directory.url}/{test_metrics_filename}"
                        )
                        metrics_df["average_across_series"] = metrics_df.drop(
                            "metrics", axis=1
                        ).mean(axis=1)
                        metrics_average_dict = dict(
                            zip(
                                metrics_df["metrics"].str.lower(),
                                metrics_df["average_across_series"],
                            )
                        )
                        metrics[model][i] = metrics_average_dict[
                            operator_config.spec.metric
                        ]
                    else:
                        metrics[model][i] = self._extract_metric_value(
                            results.get_test_metrics(), operator_config.spec.metric
                        )
                except Exception as e:
                    if series_id is None:
                        logger.warning(
                            f"Failed to calculate metrics for {model} and {i} backtest"
                        )
                    else:
                        logger.warning(
                            f"Failed to calculate metrics for {model}, series {series_id}, and backtest {i}."
                        )
                        logger.debug(f"Backtest failure details: {e}")
        return metrics

    def run_all_models_all_series(
            self, datasets: ForecastDatasets, operator_config: ForecastOperatorConfig
    ):
        """
        Evaluate all candidate models in the all-series backtesting mode.

        Parameters
        ----------
        datasets : ForecastDatasets
            Forecast datasets used to build backtest folds.
        operator_config : ForecastOperatorConfig
            Operator configuration with metric and output settings.

        Returns
        -------
        dict
            Nested mapping of ``{model: {backtest_index: metric_value}}``.
        """
        return self._run_all_models(
            datasets=datasets,
            operator_config=operator_config,
        )

    def find_best_model(
            self, datasets: ForecastDatasets, operator_config: ForecastOperatorConfig
    ):
        """
        Find the best candidate model for regular AUTO_SELECT.

        The selected model is the candidate with the lowest average metric
        across successful backtest folds. A backtest metrics report is written
        to the configured output directory. If backtesting cannot be created
        because the data is too short, Prophet is returned as the fallback.

        Parameters
        ----------
        datasets : ForecastDatasets
            Forecast datasets used for model evaluation.
        operator_config : ForecastOperatorConfig
            Operator configuration containing the target metric and output path.

        Returns
        -------
        str
            Selected model name.
        """
        try:
            metrics = self.run_all_models_all_series(datasets, operator_config)
        except InsufficientDataError as e:
            model = SupportedModels.Prophet
            logger.error(
                f"Running {model} model as auto-select failed with the following error: {e.message}"
                f"\nPlease refer to the troubleshooting guide at {TROUBLESHOOTING_GUIDE} for resolution steps."
            )
            return model
        nonempty_metrics = {
            model: metric for model, metric in metrics.items() if metric != {}
        }
        avg_backtests_metric = {
            model: sum(value.values()) / len(value.values())
            for model, value in nonempty_metrics.items()
        }
        best_model = min(avg_backtests_metric, key=avg_backtests_metric.get)
        logger.info(
            f"Among models {self.models}, {best_model} model shows better performance during backtesting."
        )
        backtest_stats = pd.DataFrame(nonempty_metrics).rename_axis("backtest")
        backtest_stats["metric"] = operator_config.spec.metric
        backtest_stats.reset_index(inplace=True)
        output_dir = operator_config.spec.output_directory.url
        storage_options = (
            default_signer()
            if ObjectStorageDetails.is_oci_path(output_dir)
            else {}
        )
        backtest_file_full_name = os.path.join(output_dir, BACKTEST_REPORT_NAME)
        write_data(
            data=backtest_stats,
            filename=backtest_file_full_name,
            format="csv",
            storage_options=storage_options,
        )
        return best_model

    @staticmethod
    def _sanitize_path_component(value) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))

    def _extract_metric_value(self, metrics_df: pd.DataFrame, metric: str) -> float:
        """
        Extract a single metric value from a test metrics DataFrame.

        The metric row is matched case-insensitively against the ``metrics``
        column. All remaining columns in that row are coerced to numeric and
        averaged to produce one scalar value.

        Parameters
        ----------
        metrics_df : pd.DataFrame
            Test metrics returned by a backtest run.
        metric : str
            Metric name to extract.

        Returns
        -------
        float
            Average metric value for the requested metric row.

        Raises
        ------
        ValueError
            If metrics are missing or cannot be converted to a numeric value.
        KeyError
            If the requested metric row is not present.
        """
        if metrics_df is None or metrics_df.empty or "metrics" not in metrics_df.columns:
            raise ValueError("Backtesting did not produce test metrics.")

        metric_rows = metrics_df["metrics"].astype(str).str.lower() == metric.lower()
        if not metric_rows.any():
            raise KeyError(f"Metric `{metric}` was not found in the backtest results.")

        numeric_metrics = metrics_df.loc[metric_rows].drop(columns=["metrics"])
        numeric_metrics = numeric_metrics.apply(pd.to_numeric, errors="coerce")
        if numeric_metrics.empty or not numeric_metrics.notna().any().any():
            raise ValueError(
                f"Metric `{metric}` could not be calculated from the backtest results."
            )

        value = float(numeric_metrics.mean(axis=1).iloc[0])
        if not np.isfinite(value):
            raise ValueError(f"Metric `{metric}` is not finite.")
        return value

    def _build_datasets_for_series(
            self,
            datasets: ForecastDatasets,
            operator_config: ForecastOperatorConfig,
            series_id,
    ) -> ForecastDatasets:
        series_historical_data = datasets.historical_data.data.xs(
            series_id, level=DataColumns.Series, drop_level=False
        )
        series_additional_data = datasets.additional_data.data.xs(
            series_id, level=DataColumns.Series, drop_level=False
        )
        return ForecastDatasets(
            operator_config,
            historical_data=series_historical_data,
            additional_data=series_additional_data,
        )

    def run_all_models_for_series(
            self,
            datasets: ForecastDatasets,
            operator_config: ForecastOperatorConfig,
            series_id,
    ):
        """
        Evaluate all candidate models for one series.

        The full datasets are reduced to the requested series before delegating
        to the shared backtesting runner.

        Parameters
        ----------
        datasets : ForecastDatasets
            Forecast datasets containing all series.
        operator_config : ForecastOperatorConfig
            Operator configuration with metric and output settings.
        series_id
            Identifier of the series to evaluate.

        Returns
        -------
        dict
            Nested mapping of ``{model: {backtest_index: metric_value}}`` for
            the requested series.
        """
        series_datasets = self._build_datasets_for_series(
            datasets=datasets,
            operator_config=operator_config,
            series_id=series_id,
        )
        return self._run_all_models(
            datasets=series_datasets,
            operator_config=operator_config,
            series_id=series_id,
        )

    def _score_historical_fits(self, datasets, operator_config, series_id):
        """Fit each candidate and score their fitted values on shared dates."""
        from .model.factory import ForecastOperatorModelFactory

        spec = operator_config.spec
        history = datasets.historical_data.get_data_for_series(series_id)
        actuals = history.set_index(spec.datetime_column.name)[spec.target_column]
        actuals.index = pd.to_datetime(actuals.index)
        actuals = actuals.replace([np.inf, -np.inf], np.nan).dropna()
        if actuals.empty or not actuals.index.is_unique:
            return {}, []

        fitted_by_model = {}
        for model in self.models:
            try:
                config = self._create_backtest_operator_config(
                    operator_config, None, model, series_id=series_id
                )
                series_datasets = self._build_datasets_for_series(datasets, config, series_id)
                candidate = ForecastOperatorModelFactory.get_model(config, series_datasets)
                forecast, _ = candidate.build_model()
                fitted = forecast.set_index("Date")["fitted_value"]
                fitted.index = pd.to_datetime(fitted.index)
                fitted = fitted.reindex(actuals.index).replace([np.inf, -np.inf], np.nan)
                if fitted.notna().any():
                    fitted_by_model[model] = fitted
            except Exception as e:
                logger.warning(f"Historical fit failed for {model}, series {series_id}: {e}")

        if not fitted_by_model:
            return {}, []

        fitted = pd.DataFrame(fitted_by_model).dropna()
        if fitted.empty:
            return {}, []
        scores = {}
        for model in fitted:
            try:
                metrics = _build_metrics_df(
                    actuals.loc[fitted.index].to_numpy(), fitted[model].to_numpy(), series_id
                ).rename_axis("metrics").reset_index()
                scores[model] = self._extract_metric_value(metrics, spec.metric)
            except (ValueError, KeyError) as e:
                logger.warning(f"Could not score fitted {model} for series {series_id}: {e}")
        return scores, [date.isoformat() for date in fitted.index]

    def find_best_model_per_series(
            self, datasets: ForecastDatasets, operator_config: ForecastOperatorConfig
    ) -> pd.DataFrame:
        """
        Select the best model independently for each series.

        Each series is backtested against all candidate models. The selected
        model is the candidate with the lowest average metric across successful
        folds. If a series produces no successful backtests, evaluate candidate
        fits on the historical data. Prophet is the fallback when no fitted
        score is available. Historical-fit scores are written separately from
        backtest scores.

        Parameters
        ----------
        datasets : ForecastDatasets
            Forecast datasets containing all series.
        operator_config : ForecastOperatorConfig
            Operator configuration containing the target metric and output path.

        Returns
        -------
        pd.DataFrame
            Per-series selection table with the selected model and candidate
            metric averages.
        """
        selection_rows = []
        historical_fit_rows = []

        for series_id in datasets.list_series_ids():
            try:
                metrics = self.run_all_models_for_series(
                    datasets=datasets,
                    operator_config=operator_config,
                    series_id=series_id,
                )
            except InsufficientDataError as e:
                logger.warning(
                    f"Unable to backtest series {series_id} for auto-select-series: {e.message}"
                )
                metrics = {}
            avg_backtests_metric = {
                model: float(np.mean(list(value.values())))
                for model, value in metrics.items()
                if value
            }
            scores = avg_backtests_metric
            if not scores:
                logger.info(
                    f"No successful backtests for series {series_id}. Scoring candidate historical fits."
                )
                scores, scored_dates = self._score_historical_fits(datasets, operator_config, series_id)
            if scores:
                selected_model = min(scores, key=scores.get)
            else:
                selected_model = SupportedModels.Prophet
                logger.warning(
                    f"No historical-fit scores were available for series {series_id}. Falling back to prophet."
                )

            series_result = {
                DataColumns.Series: series_id,
                "metric": operator_config.spec.metric,
                "selected_model": selected_model,
            }
            if scores and not avg_backtests_metric:
                historical_fit_rows.append({**series_result, "scored_dates": json.dumps(scored_dates), **scores})
            series_result.update(avg_backtests_metric)
            selection_rows.append(series_result)

        selection_df = pd.DataFrame(selection_rows)
        output_dir = operator_config.spec.output_directory.url
        storage_options = (
            default_signer()
            if ObjectStorageDetails.is_oci_path(output_dir)
            else {}
        )
        backtest_file_full_name = os.path.join(output_dir, SERIES_BACKTEST_REPORT_NAME)
        write_data(
            data=selection_df,
            filename=backtest_file_full_name,
            format="csv",
            storage_options=storage_options,
        )
        historical_fits = (
            pd.DataFrame(historical_fit_rows) if historical_fit_rows
            else pd.DataFrame(columns=[DataColumns.Series, "metric", "selected_model", "scored_dates"])
        )
        write_data(
            data=historical_fits,
            filename=os.path.join(output_dir, "series_historical_fit.csv"),
            format="csv",
            storage_options=storage_options,
        )
        return selection_df
