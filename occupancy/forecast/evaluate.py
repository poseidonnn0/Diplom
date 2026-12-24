"""Оценка моделей: бэктест со скользящим началом прогноза, метрики и интервалы."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .dataset import SeriesData
from .models import Forecaster


class HorizonIntervals:
    """Эмпирический интервал по ошибкам отдельного периода, без гарантии покрытия."""

    def __init__(self, coverage: float = 0.8):
        self.coverage = coverage
        self.q: Optional[np.ndarray] = None

    def fit(self, abs_errors: np.ndarray) -> "HorizonIntervals":
        counts = np.isfinite(abs_errors).sum(axis=0)
        if (counts < 5).any():
            raise ValueError("Недостаточно фактических наблюдений для калибровки каждого горизонта")
        ranks = np.ceil(self.coverage * (counts + 1)).astype(int)
        indices = np.clip(ranks, 1, counts) - 1
        self.q = np.sort(abs_errors, axis=0)[indices, np.arange(len(counts))]
        return self

    def apply(self, yhat: np.ndarray):
        q = self.q[: yhat.shape[-1]]
        if len(q) < yhat.shape[-1]:
            q = np.pad(q, (0, yhat.shape[-1] - len(q)), mode="edge")
        return np.maximum(yhat - q, 0.0), yhat + q


@dataclass
class BacktestResult:
    name: str
    metrics: Dict[str, object]
    predictions: np.ndarray = field(repr=False)  # матрица: начало прогноза x горизонт
    actual: np.ndarray = field(repr=False)
    origins: np.ndarray = field(repr=False)
    intervals: HorizonIntervals = field(repr=False)

    @property
    def abs_errors(self) -> np.ndarray:
        return np.abs(self.predictions - self.actual)


def horizon_buckets(horizon: int, spd: int) -> Dict[str, slice]:
    """Группы горизонтов для отчёта: до часа, от часа до шести, дальше."""
    hour = max(spd // 24, 1)
    buckets = {"до 1 часа": slice(0, min(hour, horizon))}
    if horizon > hour:
        buckets["1–6 часов"] = slice(hour, min(6 * hour, horizon))
    if horizon > 6 * hour:
        buckets["6–24 часа"] = slice(6 * hour, horizon)
    return buckets


def compute_metrics(predictions: np.ndarray, actual: np.ndarray, spd: int,
                    intervals: HorizonIntervals) -> Dict[str, object]:
    valid = np.isfinite(actual)
    errors = predictions - actual
    buckets = horizon_buckets(predictions.shape[1], spd)
    if any(not valid[:, part].any() for part in buckets.values()):
        raise ValueError("Недостаточно фактических наблюдений для тестирования")
    lo, hi = intervals.apply(predictions)
    inside = (actual >= lo) & (actual <= hi)
    absolute = np.abs(errors)
    volume = float(np.nansum(np.abs(actual)))
    return {
        "mae": float(absolute[valid].mean()),
        "rmse": float(np.sqrt(np.mean(errors[valid] ** 2))),
        "wape": float(absolute[valid].sum() / volume) if volume else None,
        "bias": float(errors[valid].mean()),
        "origins": int(predictions.shape[0]),
        "pairs": int(valid.sum()),
        "by_horizon": {
            label: float(np.nanmean(absolute[:, part])) for label, part in buckets.items()
        },
        "coverage": float(inside[valid].mean()),
        "interval_width": float((hi - lo)[valid].mean()),
    }


def backtest(
    model: Forecaster,
    data: SeriesData,
    horizon: int,
    test_steps: int,
    stride: int = 4,
    coverage: float = 0.8,
) -> BacktestResult:
    """Обучение, выбор модели, калибровка и тест по времени, без общих целевых шагов.

    Три последних блока одинаковой длины. Каждый прогноз целиком помещается в свой
    блок. Входы обновляются по мере появления наблюдений, веса модели фиксированы.
    """
    split = len(data) - 3 * test_steps
    if split < 2 * data.spd or test_steps <= horizon:
        raise ValueError("Недостаточно данных для бэктеста")
    model.fit(data.head(split))

    def predict_block(start):
        origins = np.arange(start - 1, start + test_steps - horizon, stride)
        predictions = model.predict_many(data, origins, horizon)
        actual = data.facts(origins[:, None] + np.arange(1, horizon + 1)[None, :])
        if not np.isfinite(actual).any():
            raise ValueError("В отложенном периоде нет наблюдений")
        return origins, predictions, actual

    _, selection, truth = predict_block(split)
    selection_mae = float(np.nanmean(np.abs(selection - truth)))
    _, calibration, truth = predict_block(split + test_steps)
    intervals = HorizonIntervals(coverage).fit(np.abs(calibration - truth))
    origins, predictions, actual = predict_block(split + 2 * test_steps)
    metrics = compute_metrics(predictions, actual, data.spd, intervals)
    metrics.update(selection_mae=selection_mae, block_steps=test_steps)
    return BacktestResult(model.name, metrics, predictions, actual, origins, intervals)
