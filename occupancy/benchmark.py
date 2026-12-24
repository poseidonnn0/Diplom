"""Воспроизводимое сравнение на Campus Gym. Не использует рабочую БД."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .datasets import read_gym_csv
from .forecast.dataset import prepare
from .forecast.evaluate import backtest
from .forecast.models import candidates, model_titles

TZ = "America/Los_Angeles"
# Три непересекающихся отрезка по 7 недель без перевода часов внутри отрезка.
STARTS = ("2016-06-27", "2016-09-12", "2016-11-07")
WEEK = 7 * 96


def run(path: Path, neural: bool, out: Path) -> dict:
    frame = read_gym_csv(path)
    counts = frame.groupby(frame.ts.dt.floor("min"))["count"].median().round()
    registry = candidates(include_neural=neural)
    if neural and "lstm" not in registry:
        raise RuntimeError("Установите PyTorch или укажите --no-neural")
    result = {
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame), "timezone": TZ, "freq_minutes": 15, "horizon": 96,
        "stride": 4, "coverage_target": 0.8, "windows": [],
    }
    for start in STARTS:
        left = pd.Timestamp(start, tz=TZ).tz_convert("UTC").tz_localize(None)
        right = left + pd.Timedelta(weeks=7)
        data = prepare(counts[(counts.index >= left) & (counts.index < right)], 15, TZ, end=right)
        if len(data) != 7 * WEEK:
            raise ValueError(f"В файле нет полной сетки с {start}. Проверьте версию набора.")
        metrics = {}
        window = {
            "start": start, "selection_start": str(data.index[4 * WEEK].date()),
            "calibration_start": str(data.index[5 * WEEK].date()),
            "test_start": str(data.index[6 * WEEK].date()), "end": str(data.index[-1].date()),
            "observed_steps": int(data.observed.sum()), "total_steps": len(data),
            "test_observed_steps": int(data.observed[-WEEK:].sum()), "models": metrics,
        }
        print(f"Тест {window['test_start']} — {window['end']}", flush=True)
        for name, factory in registry.items():
            m = backtest(factory(), data, horizon=96, test_steps=WEEK).metrics
            metrics[name] = m
            print(f"{model_titles()[name]:28} выбор {m['selection_mae']:.3f}  "
                  f"тест MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}  покрытие {m['coverage']:.1%}", flush=True)
        window["selected"] = min(metrics, key=lambda name: metrics[name]["selection_mae"])
        result["windows"].append(window)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Результаты сохранены в {out}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/datasets/data.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/reports/gym.json"))
    parser.add_argument("--no-neural", action="store_true")
    args = parser.parse_args()
    run(args.path, not args.no_neural, args.out)
