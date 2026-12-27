"""Прогноз при редкой истории. Типичный уровень и отклонение последнего измерения."""
from __future__ import annotations

import numpy as np

from .models import Forecaster


def fit_response(x, y):
    """Минимизировать сумму |y - a*x| на [0, 1]. При ничьей берём меньший a."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    use = ok & (np.abs(x) > 1.e-12)
    if n < 10 or not use.any():
        return 0., n
    ratios = y[use] / x[use]
    order = np.argsort(ratios)
    weights = np.cumsum(np.abs(x[use][order]))
    i = np.searchsorted(weights, weights[-1] / 2)
    return float(np.clip(ratios[order[i]], 0., 1.)), n


def levels(series, slots, days, spd, calendar):
    """Одна дата даёт не более одного голоса на каждый слот, без переноса через полночь."""
    valid = np.isfinite(series)
    if not valid.any():
        raise ValueError("Для обучения нужна хотя бы одна измеренная точка")
    center = np.full(spd, np.median(series[valid]), dtype=float)
    if calendar:
        for slot in range(spd):
            mask = valid & (np.abs(slots - slot) <= 2)
            available = np.unique(days[mask])
            if len(available) >= 3:
                center[slot] = np.median([np.median(series[mask & (days == day)]) for day in available])
    return center


def estimate(series, slots, days, spd, calendar, horizon):
    center = levels(series, slots, days, spd, calendar)
    residual = series - center[slots]
    weights = np.zeros(horizon)
    support = np.zeros(horizon, dtype=int)
    for h in range(1, horizon+1):
        weights[h-1], support[h-1] = fit_response(residual[:-h], residual[h:])
    return center, weights, support


def select_level(series, slots, days, spd):
    """Хронологический выбор внутри обучения. Основание — ошибки на первых четырёх шагах."""
    dates = np.unique(days[np.isfinite(series)])
    n_train = len(dates) * 2 // 3
    scores = {}
    if n_train < 3:
        return False, scores
    stop = int(np.flatnonzero(days == dates[n_train])[0])
    future = series[stop:]
    target = slots[stop:]
    for calendar in (False, True):
        center, weights, _ = estimate(series[:stop], slots[:stop], days[:stop], spd, calendar, 4)
        errors = []
        for h, weight in enumerate(weights, 1):
            delta = future[:-h] - center[target[:-h]]
            prediction = np.maximum(0, center[target[h:]] + weight*delta)
            errors.append(np.abs(future[h:] - prediction))
        values = np.concatenate(errors)
        if not np.isfinite(values).any():
            return False, {}
        scores["daily" if calendar else "median"] = float(np.nanmean(values))
    return scores["daily"] < scores["median"], scores


class RobustLevel(Forecaster):
    name = "robust_level"
    title = "Уровень и отклонение (V2)"

    def __init__(self, horizon=96):
        if horizon < 1:
            raise ValueError("Горизонт должен быть положительным")
        self.horizon = horizon

    def fit(self, data):
        series = data.facts(np.arange(len(data))).astype(float)
        if data.index is not None:
            days = data.index.normalize().factorize()[0]
        else:
            days = np.cumsum(np.r_[False, np.diff(data.slot) < 0])
        self.calendar, self.scores = select_level(series, data.slot, days, data.spd)
        self.center, self.weights, self.support = estimate(
            series, data.slot, days, data.spd, self.calendar, self.horizon)
        return self

    def fit_plain(self, series):
        """На шкале секунд нет календаря. Используется та же оценка коэффициентов."""
        series = np.asarray(series, dtype=float)
        axis = np.zeros(len(series), dtype=int)
        self.calendar, self.scores = False, {}
        self.center, self.weights, self.support = estimate(series, axis, axis, 1, False, self.horizon)
        return self

    def _forecast(self, value, slot, horizon):
        if not 1 <= horizon <= self.horizon:
            raise ValueError("Горизонт вне диапазона обучения")
        target = (slot[:, None] + np.arange(1, horizon+1)) % len(self.center)
        # Если в момент выдачи нет замера, доступен только типичный уровень.
        residual = np.where(np.isfinite(value), value-self.center[slot], 0.)
        return np.maximum(0, self.center[target] + residual[:, None]*self.weights[:horizon])

    def predict_many(self, data, origins, horizon):
        origins = np.asarray(origins, dtype=int)
        if data.spd != len(self.center):
            raise ValueError("Частота измерений отличается от обучения")
        return self._forecast(data.facts(origins), data.slot[origins], horizon)

    def predict_plain(self, values):
        if len(self.center) != 1:
            raise ValueError("Для прогноза без календаря требуется fit_plain")
        return self._forecast(np.asarray(values, dtype=float), np.zeros(len(values), dtype=int), self.horizon)
