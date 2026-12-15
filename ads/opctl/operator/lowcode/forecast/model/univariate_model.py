from abc import ABC

from ads.opctl.operator.lowcode.forecast.model.base_model import ForecastOperatorBaseModel
from ads.opctl.operator.lowcode.forecast.operator_config import ForecastOperatorConfig
from .forecast_datasets import ForecastDatasets
import pandas as pd
import numpy as np


class UnivariateForecasterOperatorModel(ForecastOperatorBaseModel, ABC):

    def __init__(self, config: ForecastOperatorConfig, datasets: ForecastDatasets):
        super().__init__(config=config, datasets=datasets)

    def explain_model(self):
        """Assign target-only attribution for models without exogenous effects."""
        self.local_explanation = {}
        self.global_explanation = {}
        self.formatted_global_explanation = None
        self.formatted_local_explanation = None
        global_expl = []
        for series_id in self.models:
            data = self.full_data_dict[series_id]
            dt_col = self.spec.datetime_column.name
            target = self.original_target_column
            if self.spec.generate_local_explanations:
                frame = pd.DataFrame(index=self.get_horizon(data)[dt_col])
                for col in data.columns:
                    if col != dt_col:
                        frame[col] = 1.0 if col == target else 0.0
                frame["Series"] = series_id
                frame.index.rename(self.dt_column_name, inplace=True)
                self.local_explanation[series_id] = frame
            if self.spec.generate_global_explanations:
                global_expl.append(pd.Series(
                    {col: 100.0 if col == target else 0.0 for col in data.columns if col != dt_col},
                    name=series_id,
                ))
        if global_expl:
            self.formatted_global_explanation = pd.concat(global_expl, axis=1)
        if self.local_explanation:
            self.formatted_local_explanation = pd.concat(self.local_explanation.values())
