"""Воспроизводимый эксперимент Campus Gym. Не использует рабочие камеры или БД."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .datasets import read_gym_csv
from .forecast.advanced import CalendarBoost, ContextBoost
from .forecast.dataset import prepare
from .forecast.evaluate import backtest
from .forecast.models import candidates, model_titles

TZ = "America/Los_Angeles"
# Семь недель в каждом блоке. Нет пересечений и переходов на летнее / зимнее время.
STARTS = ("2015-08-31", "2015-11-02", "2016-01-11", "2016-03-14", "2016-05-02",
          "2016-06-27", "2016-09-12", "2016-11-07")
WEEK = 7 * 96
EXTRA = ["is_holiday", "is_during_semester", "is_start_of_semester"]


def load_inputs(path):
    frame = read_gym_csv(path)
    counts = frame.groupby(frame.ts.dt.floor("min"))["count"].median().round()
    raw = pd.read_csv(path)
    raw.index = pd.to_datetime(raw.date, utc=True).dt.tz_convert(TZ)
    raw = raw.sort_index()
    # Оператор должен знать календарь до начала дня. Никаких будущих датчиков.
    if (raw.groupby(raw.index.date)[EXTRA].nunique() > 1).any().any():
        raise ValueError("Календарные флаги меняются внутри дня")
    calendar = raw.groupby(raw.index.date)[EXTRA].first()
    temperature = raw.temperature.resample("15min").last().ffill(limit=4)
    return counts, calendar, temperature, len(frame)


def make_window(inputs, start):
    counts, calendar, temperature, _ = inputs
    left = pd.Timestamp(start, tz=TZ).tz_convert("UTC").tz_localize(None)
    right = left + pd.Timedelta(weeks=7)
    data = prepare(counts[(counts.index >= left) & (counts.index < right)], 15, TZ, end=right)
    if len(data) != 7 * WEEK or data.index[0].utcoffset() != data.index[-1].utcoffset():
        raise ValueError(f"Нет полной сетки с {start} или внутри периода перевод часов")
    data.calendar = calendar.reindex(data.index.date).to_numpy(dtype=float)
    data.temperature = temperature.reindex(data.index).to_numpy(dtype=float)
    return data


def summarize_trace(result, threshold):
    """Фиксированные выпуски в полночь. Оценка качества использует все выпуски."""
    idx = np.arange(0, len(result.origins), 24)
    actual, preds = result.actual, result.predictions
    metrics = result.metrics
    valid = np.isfinite(actual)
    peak = valid & (actual >= threshold)
    alert = valid & (preds >= threshold)
    metrics["peak_mae"] = float(np.abs(preds[peak] - actual[peak]).mean()) if peak.any() else None
    metrics["peak_pairs"] = int(peak.sum())
    metrics["peak_recall"] = float(alert[peak].mean()) if peak.any() else None
    metrics["peak_precision"] = float(peak[alert].mean()) if alert.any() else None
    metrics["missed_peaks"] = int((peak & ~alert).sum())
    metrics["false_peaks"] = int((~peak & alert).sum())
    metrics["radii"] = result.intervals.q.round(3).tolist()
    metrics["traces"] = preds[idx].round(3).tolist()
    metrics["at"] = {}
    lo, hi = result.intervals.apply(preds)
    for h in (1, 4, 12, 24, 48, 96):
        i = h - 1
        mask = valid[:, i]
        y = actual[mask, i]
        diff = preds[mask, i] - y
        metrics["at"][h] = {
            "mae": float(np.mean(np.abs(diff))), "rmse": float(np.sqrt(np.mean(diff ** 2))),
            "bias": float(diff.mean()), "pairs": int(mask.sum()),
            "coverage": float(((lo[mask, i] <= y) & (y <= hi[mask, i])).mean()),
        } if mask.any() else None
    return metrics


def run(path: Path, neural: bool, out: Path, *, starts=STARTS, artifact=None, report=print) -> dict:
    inputs = load_inputs(path)
    registry = candidates(include_neural=neural)
    registry.update(calendar_boost=CalendarBoost, context_boost=ContextBoost)
    if neural and "transformer" not in registry:
        raise RuntimeError("Установите PyTorch или укажите --no-neural")
    packages = ["numpy", "pandas", "scipy", "scikit-learn"] + (["torch"] if neural else [])
    result = {
        "format": 2, "dataset": "Campus Gym",
        "software": {"python": platform.python_version(), **{p: version(p) for p in packages}},
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": inputs[-1], "timezone": TZ, "freq_minutes": 15, "horizon": 96,
        "stride": 4, "coverage_target": 0.8, "windows": [],
        "titles": {name: model_titles()[name] for name in registry},
    }
    for start in starts:
        data = make_window(inputs, start)
        metrics = {}
        cutoff = 4 * WEEK
        threshold = max(1, int(np.ceil(np.quantile(data.y[:cutoff][data.observed[:cutoff]], .8))))
        window = {
            "start": start, "selection_start": str(data.index[cutoff].date()),
            "calibration_start": str(data.index[5 * WEEK].date()),
            "test_start": str(data.index[6 * WEEK].date()), "end": str(data.index[-1].date()),
            "observed_steps": int(data.observed.sum()), "total_steps": len(data),
            "test_observed_steps": int(data.observed[-WEEK:].sum()), "models": metrics,
            "peak_threshold": threshold,
            "actual": [[float(v) if np.isfinite(v) else None for v in day]
                       for day in data.facts(np.arange(len(data) - WEEK, len(data))).reshape(7, 96)],
        }
        report(f"Тест {window['test_start']} — {window['end']}")
        best = None
        for name, factory in registry.items():
            model = factory()
            evaluated = backtest(model, data, horizon=96, test_steps=WEEK)
            m = summarize_trace(evaluated, threshold)
            metrics[name] = m
            if best is None or m["selection_mae"] < best[0]:
                best = (m["selection_mae"], name, model, evaluated.intervals)
            report(f"{model_titles()[name]:34} выбор {m['selection_mae']:.3f}  "
                   f"тест MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}  покрытие {m['coverage']:.1%}")
        window["selected"] = best[1]
        result["windows"].append(window)
        if artifact and start == starts[-1]:
            # Один локальный снимок для повторной проверки. С рабочими зонами не смешивается.
            artifact.parent.mkdir(exist_ok=True, parents=True)
            joblib.dump(dict(name=best[1], model=best[2], intervals=best[3],
                             start=start, sha256=result["csv_sha256"]), artifact, compress=3)
    out.parent.mkdir(exist_ok=True, parents=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(out)
    report(f"Результаты сохранены в {out}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/datasets/data.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/reports/gym.json"))
    parser.add_argument("--artifact", type=Path, help="Сохранить победителя валидации последнего блока")
    parser.add_argument("--no-neural", action="store_true")
    args = parser.parse_args()
    run(args.path, not args.no_neural, args.out, artifact=args.artifact)
