"""Воспроизводимый состав сравнения версий для своих CSV и обучения зон."""
from __future__ import annotations

import numpy as np

from .adaptive import AdaptiveBlend
from .models import Forecaster
from .recent import RecentChoice
from .robust import RobustLevel


class TrainingMean(Forecaster):
    name = "average"
    title = "Среднее обучения"
    reduction = staticmethod(np.nanmean)

    def fit(self, data):
        obs = data.facts(np.arange(len(data)))
        if not np.isfinite(obs).any():
            raise ValueError("В обучающем блоке нет наблюдений")
        self.value = float(self.reduction(obs))
        return self

    def predict_many(self, data, origins, horizon):
        return np.full((len(origins), horizon), self.value)


class TrainingMedian(TrainingMean):
    name = "median"
    title = "Медиана обучения"
    reduction = staticmethod(np.nanmedian)


class Persistence(TrainingMedian):
    name = "last"
    title = "Последнее измерение"

    def predict_many(self, data, origins, horizon):
        axis = np.arange(len(data))
        y = data.facts(axis)
        indices = np.maximum.accumulate(np.where(np.isfinite(y), axis, -1))[origins]
        values = np.where(indices < 0, self.value, y[np.maximum(indices, 0)])
        return np.repeat(values[:, None], horizon, axis=1)


def comparison_models(horizon=96):
    return {
        TrainingMean.name: TrainingMean,
        TrainingMedian.name: TrainingMedian,
        Persistence.name: Persistence,
        AdaptiveBlend.name: lambda: AdaptiveBlend(horizon),
        RobustLevel.name: lambda: RobustLevel(horizon),
        RecentChoice.name: lambda: RecentChoice(horizon),
    }
