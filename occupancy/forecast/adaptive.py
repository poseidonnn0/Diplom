"""Адаптация к смене загрузки по уже завершённым наблюдениям."""
from __future__ import annotations

import numpy as np

from .advanced import Sarima
from .models import Forecaster, WeeklyProfile, GradientBoosting, SeasonalNaive


class ScaledProfile(WeeklyProfile):
    """Масштаб типовой недели по реальным отсчётам последних двух суток."""

    name = "scaled_profile"
    title = "Профиль с поправкой на спрос"

    def predict_many(self, data, origins, horizon):
        expected = super().predict_many(data, origins, horizon)
        past = origins[:, None] - np.arange(2 * data.spd)
        valid = past >= 0
        past = np.maximum(0, past)
        if data.observed is not None:
            valid &= data.observed[past]
        observed = (data.y[past] * valid).sum(axis=1)
        typical = (self.profile[data.dow[past], data.slot[past]] * valid).sum(axis=1)
        # Стабилизация для малых чисел и пропусков. При малом числе слотов оставляем профиль.
        factor = np.where(valid.sum(axis=1) >= data.spd // 2, (observed + 10) / (typical + 10), 1)
        return expected * np.clip(factor[:, None], 0, 3)


EXPERTS = (WeeklyProfile, SeasonalNaive, GradientBoosting, Sarima, ScaledProfile)


def recent_weights(errors, age):
    """Столбцы — эксперты. Частые ошибки плавно уменьшают вклад эксперта."""
    importance = np.exp2(-age)  # вдвое меньше веса за каждые сутки
    mae = np.average(errors, axis=0, weights=importance)
    scores = (mae + 0.5) ** -3
    return scores / scores.sum()


class AdaptiveBlend(Forecaster):
    """Комбинация с задержанной обратной связью по трём группам горизонтов.

    Часовые выпуски за последние 72 часа пересчитываются одной матрицей.
    Используем только уже известные ошибки, без повторного обучения экспертов.
    """

    name = "adaptive"
    title = "Адаптивная комбинация"

    def __init__(self, horizon=96):
        self.horizon = horizon

    def fit(self, data):
        self.models = [cls().fit(data) for cls in EXPERTS]
        self.last_train = len(data) - 1
        self.last_timestamp = data.index[-1] if data.index is not None else None
        return self

    def predict_many(self, data, origins, horizon, *, observed_history=False):
        origins = np.asarray(origins)
        hour = max(1, data.spd // 24)
        first = self.last_train
        if data.index is not None and self.last_timestamp is not None:
            first = int(data.index.searchsorted(self.last_timestamp, side="left"))
        # Разрешаем пересчёт только для выпусков после обучения. Сетка привязана к концу часа.
        first = max(first, 2 * data.spd + 1, int(origins.min()) - 3 * data.spd)
        history = np.arange(first, int(origins.max()), dtype=int)
        history = history[(data.slot[history] + 1) % hour == 0]
        # Отдельная проверка V1 на разреженных рядах. Архивный режим оставлен для сравнения.
        if observed_history and data.observed is not None:
            history = history[data.observed[history]]
        all_issues = np.union1d(history, origins)
        values = np.stack([model.predict_many(data, all_issues, horizon) for model in self.models], axis=-1)
        return combine_history(data, origins, horizon, history, all_issues, values)[0]


def combine_history(data, origins, horizon, history, all_issues, values, grouped=True):
    """Получить прогноз и проверяемые веса экспертов для каждого запуска."""
    from .evaluate import horizon_buckets

    buckets = horizon_buckets(horizon, data.spd) if grouped else {"все": slice(None)}
    logged = []
    n_models = values.shape[-1]
    axis = np.arange(1, horizon + 1)
    result = np.empty((len(origins), horizon))
    for row, origin in enumerate(origins):
        past = history[(history < origin) & (history >= origin - 3 * data.spd)]
        grid = past[:, None] + axis
        available = grid <= origin
        prev = values[np.searchsorted(all_issues, past)]
        current = values[np.searchsorted(all_issues, origin)]
        per_horizon = {}
        for name, part in buckets.items():
            idx = grid[:, part][available[:, part]]
            facts = data.facts(idx)
            mask = np.isfinite(facts)
            if mask.sum() < 4:
                weights = np.full(n_models, 1 / n_models)
            else:
                preds = prev[:, part][available[:, part]][mask]
                errors = np.abs(preds - facts[mask, None])
                weights = recent_weights(errors, (origin - idx[mask]) / data.spd)
            result[row, part] = current[part] @ weights
            per_horizon[name] = weights.tolist()
        logged.append(per_horizon)
    return result, logged
