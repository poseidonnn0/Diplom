"""Дополнительные ориентиры для Campus Gym без изменения исходного конкурса моделей."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark import STARTS, WEEK, load_inputs, make_window
from .forecast.evaluate import backtest
from .forecast.recent import RecentChoice
from .forecast.robust import RobustLevel

STATIC = Path(__file__).parent / "web" / "static"
LEADS = (1, 4, 12, 24, 48, 96)
METHODS = ("average", "median", "last", "robust_level", "recent_choice")
KEYS = ("mae", "rmse", "bias", "coverage", "pairs")


class Constant:
    """Среднее и медиана измерений обучения либо последнее известное измерение."""

    def __init__(self, name):
        if name not in ("average", "median", "last"):
            raise ValueError("Неизвестная база сравнения")
        self.name = name

    def fit(self, data):
        values = data.facts(np.arange(len(data)))
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError("В обучении нет измерений")
        self.level = float(np.mean(values) if self.name == "average" else np.median(values))
        return self

    def predict_many(self, data, origins, horizon):
        forecast = np.full((len(origins), horizon), self.level)
        if self.name == "last":
            grid = np.arange(len(data))
            raw = data.facts(grid)
            past = np.maximum.accumulate(np.where(np.isfinite(raw), grid, -1))[origins]
            if np.any(past < 0):
                raise ValueError("На момент выпуска нет известного измерения")
            forecast[:] = raw[past, None]
        return forecast


def metrics(result, reference):
    """Проверяем всю маску целей, включая пропуски и повторные выпуски."""
    actual = np.array(reference["actual"], dtype=float).ravel()
    expected = actual[4 * np.arange(145)[:, None] + np.arange(96)]
    if not np.allclose(expected, result.actual, rtol=0, atol=1e-10, equal_nan=True):
        raise ValueError("Расхождение фактов Campus Gym")
    data = {key: result.metrics[key] for key in KEYS}
    data["interval_width"] = result.metrics["interval_width"]
    data["at"] = {}
    lower, upper = result.intervals.apply(result.predictions)
    for h in LEADS:
        i = h - 1
        valid = np.isfinite(expected[:, i])
        y = expected[valid, i]
        delta = result.predictions[valid, i] - y
        data["at"][str(h)] = dict(
            pairs=len(y), mae=float(np.abs(delta).mean()),
            rmse=float(np.sqrt(np.mean(delta ** 2))), bias=float(delta.mean()),
            coverage=float(((lower[valid, i] <= y) & (y <= upper[valid, i])).mean()))
    base = reference["models"]["adaptive"]
    if data["pairs"] != base["pairs"] or any(
            r["pairs"] != base["at"][h]["pairs"] for h, r in data["at"].items()):
        raise ValueError("Для V1 и контрольных методов различаются сроки или число пар")
    return data


def calculate(csv: Path, original: Path) -> dict:
    baseline = json.loads(original.read_text(encoding="utf-8"))
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    if digest != baseline["csv_sha256"]:
        raise ValueError("Нужен исходный CSV из отчёта Campus Gym")
    if (tuple(w["start"] for w in baseline["windows"]) != STARTS or
            (baseline["freq_minutes"], baseline["horizon"], baseline["stride"],
             baseline["coverage_target"]) != (15, 96, 4, .8)):
        raise ValueError("Изменился протокол Campus Gym")
    inputs = load_inputs(csv)
    windows = []
    for w in baseline["windows"]:
        data = make_window(inputs, w["start"])
        if w["test_start"] != str(data.index[-WEEK].date()) or w["end"] != str(data.index[-1].date()):
            raise ValueError("Границы тестовой недели расходятся с календарём")
        models = {}
        for model in (Constant("average"), Constant("median"), Constant("last"),
                      RobustLevel(), RecentChoice()):
            result = backtest(model, data, 96, WEEK)
            models[model.name] = metrics(result, w)
        windows.append(dict(test_start=w["test_start"], end=w["end"], models=models))
    return dict(csv_sha256=digest, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("data/datasets/data.csv"))
    parser.add_argument("--original", type=Path, default=STATIC / "gym.json")
    parser.add_argument("--out", type=Path, help="Сохранить сводку вместо сверки с опубликованной")
    args = parser.parse_args()
    report = calculate(args.csv, args.original)
    raw = json.dumps(report, separators=(",", ":"), allow_nan=False)
    # В файл попадают только агрегаты, без значений отдельных наблюдений.
    compact = json.dumps(json.loads(raw, parse_float=lambda x: round(float(x), 10)),
                         separators=(",", ":"), allow_nan=False) + "\n"
    if args.out:
        if args.out.resolve() in {args.csv.resolve(), args.original.resolve()}:
            parser.error("Выберите отдельный файл для сводки")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(compact, encoding="utf-8", newline="\n")
    elif json.loads(compact) != json.loads((STATIC / "gym-controls.json").read_text(encoding="utf-8")):
        raise SystemExit("Расчёт отличается от опубликованного отчёта Campus Gym")
    else:
        print("Все восемь недель и пять контрольных методов совпали с отчётом.")
    for name in METHODS:
        rows = [w["models"][name] for w in report["windows"]]
        print(f"{name:16} MAE {np.mean([r['mae'] for r in rows]):.3f}, "
              f"{sum(r['pairs'] for r in rows)} пар")


if __name__ == "__main__":
    main()
