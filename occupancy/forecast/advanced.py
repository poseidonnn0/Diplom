"""Сезонная модель, временные свёртки и Transformer с одним протоколом прогноза."""
from __future__ import annotations

import numpy as np

from .models import Forecaster, RecurrentNetwork, GradientBoosting


class Sarima(Forecaster):
    """SARIMA(2,0,0)×(1,1,0)ₛ с суточной разностью. Оценка условным МНК.

    d(t) = y(t) - y(t-s)
    (1 - φ₁B - φ₂B²)(1 - ΦBˢ) d(t) = ε(t).
    Параметризация через частные автокорреляции обеспечивает устойчивость AR.
    """

    name = "sarima"
    title = "SARIMA"

    def fit(self, data):
        from scipy.optimize import least_squares

        s = data.spd
        d = data.y[s:] - data.y[:-s]
        t = np.arange(s + 2, len(d))
        if data.observed is not None:
            # Пропуски в истории допустимы только как вход для прогноза.
            idx = t[:, None] - np.array([0, 1, 2, s, s + 1, s + 2])
            t = t[(data.observed[idx] & data.observed[idx + s]).all(axis=1)]
        if len(t) < 12:
            # На разреженном ряду сохраняем известные цели и причинно заполненные лаги.
            t = np.arange(s + 2, len(d))
            if data.observed is not None:
                t = t[data.observed[t + s] & data.observed[t]]
        if len(t) < 3:
            raise ValueError("Для SARIMA нужны общие наблюдения хотя бы за три дня")

        def coefficients(k):
            return k[0] * (1 - k[1]), k[1], k[2]

        def residuals(k):
            a, b, p = coefficients(k)
            return (d[t] - a * d[t - 1] - b * d[t - 2]
                    - p * (d[t - s] - a * d[t - s - 1] - b * d[t - s - 2]))

        self.coef = coefficients(least_squares(residuals, [0., 0., 0.], bounds=(-.99, .99)).x)
        return self

    def predict_many(self, data, origins, horizon):
        s = data.spd
        if np.min(origins) < 2 * s + 1:
            raise ValueError("Для рекурсии SARIMA не хватает истории")
        a, b, p = self.coef
        # Строка матрицы содержит только своё прошлое и уже выданные оценки.
        n = 2 * s + 2
        y = np.empty((len(origins), n + horizon))
        y[:, :n] = data.y[origins[:, None] - np.arange(n - 1, -1, -1)]
        d = np.empty((len(origins), n + horizon))
        d[:, s:n] = y[:, s:n] - y[:, :n - s]
        for i in range(n, n + horizon):
            d[:, i] = (a * d[:, i - 1] + b * d[:, i - 2]
                       + p * (d[:, i - s] - a * d[:, i - s - 1] - b * d[:, i - s - 2]))
            y[:, i] = y[:, i - s] + d[:, i]
        return y[:, n:].clip(min=0)


class CalendarBoost(GradientBoosting):
    """Отдельный вариант бустинга для проверки вклада внешних факторов."""

    name = "calendar_boost"
    title = "Бустинг + календарь"

    def _features(self, data, origins, horizons):
        if data.calendar is None:
            raise ValueError("Не задан календарь")
        indices = origins[:, None] + horizons
        base = super()._features(data, origins, horizons)
        extra = data.calendar[indices].reshape(len(base), -1)
        return np.column_stack((base, extra))


class ContextBoost(CalendarBoost):
    name = "context_boost"
    title = "Бустинг + календарь и погода"

    def _features(self, data, origins, horizons):
        if data.temperature is None:
            raise ValueError("Нет истории температуры")
        base = super()._features(data, origins, horizons)
        # На каждом горизонте видна только температура последнего завершённого шага.
        return np.column_stack((base, np.repeat(data.temperature[origins], len(horizons))))


class TemporalNet(RecurrentNetwork):
    """Единый декодер для кодировщиков двух суток истории."""

    def __init__(self, hidden=32, **kwargs):
        super().__init__(hidden=hidden, **kwargs)

    def _build(self):
        import torch
        from torch import nn

        hidden, encoder = self.hidden, self._encoder()

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.decoder = nn.Sequential(nn.Linear(hidden + 4, hidden), nn.GELU(), nn.Linear(hidden, 1))

            def forward(self, past, future):
                context = self.encoder(past).unsqueeze(1).expand(-1, future.shape[1], -1)
                out = self.decoder(torch.cat([context, future], dim=-1)).squeeze(-1)
                return torch.relu(out + future[..., 3])

        return Net()


class TemporalConv(TemporalNet):
    """Семь причинных свёрток с удваивающейся дилатацией, поле обзора — 255 шагов."""

    name = "tcn"
    title = "TCN"

    def _encoder(self):
        import torch.nn.functional as F
        from torch import nn

        hidden = self.hidden

        class Block(nn.Module):
            def __init__(self, dilation):
                super().__init__()
                self.left = 2 * dilation
                self.conv = nn.Conv1d(hidden, hidden, 3, dilation=dilation)
                self.out = nn.Sequential(nn.GELU(), nn.Dropout(.05), nn.Conv1d(hidden, hidden, 1))

            def forward(self, x):
                return x + self.out(self.conv(F.pad(x, (self.left, 0))))

        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.network = nn.Sequential(nn.Conv1d(5, hidden, 1), *(Block(2 ** i) for i in range(7)))

            def forward(self, inputs):
                return self.network(inputs.transpose(1, 2))[:, :, -1]

        return Encoder()


class PatchTransformer(TemporalNet):
    """Самовнимание только внутри истории. Один токен на четыре прошлых шага."""

    name = "transformer"
    title = "Transformer"

    def _encoder(self):
        import math
        import torch
        from torch import nn

        hidden = self.hidden

        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = nn.Conv1d(5, hidden, 4, stride=4)
                self.net = nn.Sequential(*(nn.TransformerEncoderLayer(
                    hidden, nhead=4, dim_feedforward=hidden * 2, dropout=.05,
                    activation="gelu", batch_first=True) for _ in range(2)))

            def forward(self, past):
                gap = (-past.shape[1]) % 4
                x = self.patch(nn.functional.pad(past.transpose(1, 2), (gap, 0))).transpose(1, 2)
                freq = torch.arange(0, hidden, 2, device=x.device) * (-math.log(10000.) / hidden)
                phase = torch.arange(x.shape[1], device=x.device)[:, None] * freq.exp()
                position = torch.cat((phase.sin(), phase.cos()), dim=-1)
                return self.net(x + position)[:, -1]

        return Encoder()
