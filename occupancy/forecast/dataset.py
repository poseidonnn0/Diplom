"""Подготовка ряда посещаемости: равномерная сетка, заполнение пропусков, календарные признаки."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class SeriesData:
    """Ряд на равномерной сетке и календарь к нему.

    y: среднее число людей в зоне за шаг;
    slot: номер шага внутри суток (0 .. spd-1);
    dow: день недели (0 = понедельник);
    spd: число шагов в сутках.
    """

    y: np.ndarray
    slot: np.ndarray
    dow: np.ndarray
    spd: int
    index: Optional[pd.DatetimeIndex] = None
    observed: Optional[np.ndarray] = None  # False, если для входных признаков заполняли пропуск

    # Экзогенные признаки доступны только в эксперименте с проверенным календарём.
    # Температура измерена в прошлом, а календарь доступен к моменту выдачи.
    temperature: Optional[np.ndarray] = None
    calendar: Optional[np.ndarray] = None

    def facts(self, indices: np.ndarray) -> np.ndarray:
        if self.observed is None:
            return self.y[indices]
        return np.where(self.observed[indices], self.y[indices], np.nan)

    def __len__(self) -> int:
        return len(self.y)

    def head(self, n: int) -> "SeriesData":
        index = self.index[:n] if self.index is not None else None
        return SeriesData(self.y[:n], self.slot[:n], self.dow[:n], self.spd, index,
                          self.observed[:n] if self.observed is not None else None,
                          self.temperature[:n] if self.temperature is not None else None,
                          self.calendar[:n] if self.calendar is not None else None)

    def target_calendar(self, origins: np.ndarray, horizons: np.ndarray):
        """Шаг суток и день недели для моментов origin + h (матрицы origins x horizons)."""
        ahead = self.slot[origins][:, None] + horizons[None, :]
        slot = ahead % self.spd
        dow = (self.dow[origins][:, None] + ahead // self.spd) % 7
        return slot, dow


def to_regular(
    counts: pd.Series,
    freq_minutes: int,
    tz: str,
    end: Optional[pd.Timestamp] = None,
) -> pd.Series:
    """Минутные подсчёты (UTC) -> средние по шагам freq_minutes в местном времени.

    Шаги без данных получают NaN. Если задан end (UTC), сетка доводится до последнего
    полного шага перед end, даже если данных там нет.
    """
    if counts.empty:
        return pd.Series(dtype=float)
    local = counts.copy()
    local.index = pd.DatetimeIndex(local.index).tz_localize("UTC").tz_convert(tz)
    rule = f"{freq_minutes}min"
    regular = local.resample(rule).mean()
    if end is not None:
        last = pd.Timestamp(end).tz_localize("UTC").floor(rule).tz_convert(tz) - pd.Timedelta(minutes=freq_minutes)
        if last > regular.index[-1]:
            regular = regular.reindex(pd.date_range(regular.index[0], last, freq=rule))
        else:
            regular = regular[:last]
    return regular


def fill_gaps(series: pd.Series, spd: int) -> pd.Series:
    """Только прошлое: среднее в этот день недели и слот, затем в этот слот, затем последний замер."""
    if not series.isna().any():
        return series
    slot = (series.index.hour * 60 + series.index.minute) * spd // (24 * 60)

    def previous_mean(keys):
        sums = series.fillna(0).groupby(keys).cumsum()
        counts = series.notna().astype(int).groupby(keys).cumsum()
        return sums / counts.replace(0, np.nan)

    return (series.fillna(previous_mean([series.index.weekday, slot]))
            .fillna(previous_mean(slot)).ffill().fillna(0.0))


def make_data(series: pd.Series, freq_minutes: int) -> SeriesData:
    """Собрать SeriesData из ряда на равномерной сетке без пропусков."""
    spd = 24 * 60 // freq_minutes
    index = pd.DatetimeIndex(series.index)
    slot = ((index.hour * 60 + index.minute) // freq_minutes).to_numpy().astype(int)
    return SeriesData(
        y=series.to_numpy(dtype=float),
        slot=slot,
        dow=index.weekday.to_numpy().astype(int),
        spd=spd,
        index=index,
    )


def prepare(counts: pd.Series, freq_minutes: int, tz: str, end: Optional[pd.Timestamp] = None) -> SeriesData:
    """Полный путь от минутных подсчётов до данных для моделей."""
    spd = 24 * 60 // freq_minutes
    regular = to_regular(counts, freq_minutes, tz, end)
    if regular.empty:
        return SeriesData(np.array([]), np.array([], dtype=int), np.array([], dtype=int), spd)
    first = regular.first_valid_index()
    regular = regular[first:]
    data = make_data(fill_gaps(regular, spd), freq_minutes)
    data.observed = regular.notna().to_numpy()
    return data
