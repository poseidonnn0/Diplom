"""Прозрачный выбор прогноза по недавним завершённым ошибкам счётчика."""
from __future__ import annotations

import numpy as np

from .robust import RobustLevel

NAMES = ("last", "median", "average", "v2", "local", "scaled")
DEFAULT = NAMES.index("v2")


def choose(experts, issues, targets, values, lead, window):
    """Для каждого выпуска оцениваем лишь пары с уже измеренным концом."""
    rows = np.searchsorted(issues, targets)
    selected = np.full(len(targets), DEFAULT, dtype=int)
    valid = np.flatnonzero((issues + lead < len(values)) & np.isfinite(values[issues]))
    valid = valid[np.isfinite(values[issues[valid] + lead])]
    if len(valid) >= 5:
        prior = issues[valid]
        loss = np.abs(experts[valid] - values[prior + lead, None])
        sums = np.vstack([np.zeros(experts.shape[1]), loss.cumsum(axis=0)])
        end = np.searchsorted(prior + lead, targets, side="right")
        start = np.maximum(end-48, np.searchsorted(prior, targets-window))
        enough = (end - start >= 5) & np.isfinite(values[targets])
        # Равные с точностью арифметики ошибки разрешаются порядком NAMES.
        costs = sums[end[enough]] - sums[start[enough]]
        selected[enough] = np.argmin(costs.round(9), axis=1)
    return experts[rows, selected], selected


def trailing(values, slots, center, issues):
    """Значения до момента выдачи включительно. Разрывы не склеиваются."""
    indices = issues[:, None] - np.arange(8)
    observed = np.where(indices >= 0, values[np.maximum(indices, 0)], np.nan)
    typical = center[slots[np.maximum(indices, 0)]]
    expected = np.where(np.isfinite(observed), typical, 0.).sum(axis=1)
    scale = np.minimum(3., (1. + np.nansum(observed, axis=1))/(1.+expected))
    short = observed[:, :4].copy()
    missing = ~np.isfinite(short).any(axis=1)
    short[missing, 0] = center[slots[issues[missing]]]
    return np.nanmedian(short, axis=1), scale


class RecentChoice(RobustLevel):
    name = "recent_choice"
    title = "Выбор по недавним ошибкам (V3)"

    def _freeze(self, y):
        self.average = float(np.nanmean(y))
        self.median = float(np.nanmedian(y))
        self.cut = len(y)
        return self

    def fit(self, data):
        super().fit(data)
        self.last_timestamp = data.index[-1] if data.index is not None else None
        return self._freeze(data.facts(np.arange(len(data))))

    def fit_plain(self, series):
        super().fit_plain(series)
        self.tail = np.asarray(series, dtype=float)[-7:].copy()
        return self._freeze(series)

    def _replay(self, values, slot, origins, horizon, start, window, details):
        origins = np.asarray(origins, dtype=int)
        if not len(origins) or origins.min() < 0 or origins.max() >= len(values):
            raise ValueError("Нет корректного момента выдачи")
        lo = max(start, int(origins.min())-window, 0)
        past = np.arange(lo, int(origins.max()), dtype=int)
        past = past[np.isfinite(values[past])]
        issues = np.union1d(origins, past)
        # Выданные до границы обучения прогнозы нельзя оценивать на своих обучающих целях.
        usable = np.array(values, dtype=float, copy=True)
        usable[:max(start, 0)] = np.nan
        actual = np.where(np.isfinite(values[issues]), values[issues], self.center[slot[issues]])
        v2 = self._forecast(values[issues], slot[issues], horizon)
        recent, scale = trailing(values, slot, self.center, issues)
        forecast = np.empty((len(origins), horizon))
        methods = np.empty_like(forecast, dtype=int)
        for col in range(horizon):
            columns = [actual, np.full(len(issues), self.median), np.full(len(issues), self.average),
                       v2[:, col], recent]
            if self.calendar:
                columns.append(self.center[(slot[issues]+col+1) % len(self.center)] * scale)
            forecast[:, col], methods[:, col] = choose(
                np.column_stack(columns), issues, origins, usable, col+1, window)
        return (forecast, methods) if details else forecast

    def predict_many(self, data, origins, horizon, *, details=False):
        if data.spd != len(self.center):
            raise ValueError("Частота отличается от обучения")
        start = self.cut
        if data.index is not None and self.last_timestamp is not None:
            start = data.index.searchsorted(self.last_timestamp, side="right")
        return self._replay(data.facts(np.arange(len(data))), data.slot, origins,
                            horizon, start, 3 * data.spd, details)

    def predict_plain(self, values):
        """Последовательные измерения после обучения, без пропуска шагов между ними."""
        series = np.r_[np.full(self.cut, np.nan), np.asarray(values, dtype=float)]
        series[self.cut-len(self.tail):self.cut] = self.tail
        return self.replay_plain(series, np.arange(self.cut, len(series)))

    def replay_plain(self, series, origins, *, details=False):
        values = np.array(series, dtype=float)
        return self._replay(values, np.zeros(len(series), dtype=int), origins,
                            self.horizon, self.cut, len(series), details)
