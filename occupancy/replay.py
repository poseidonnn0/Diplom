"""Локально воспроизвести один из восьми тестов на файле Campus Gym без записи в БД."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import joblib
import numpy as np

from .ablation import issues
from .benchmark import WEEK, load_inputs, make_window
from .config import DATA_DIR
from .forecast.adaptive import AdaptiveBlend
from .forecast.evaluate import backtest, compute_metrics
from .visit_check import REPORT

# Разрешён только точный отпечаток локального снимка эксперимента. Загруженные
# пользователем файлы joblib не десериализуем. В остальных случаях обучаем в ОЗУ.
TRUSTED = "5ef91b011585961f96242658a0d2496c46c7908ee63e1915396a909baf751c33"
SNAPSHOT = DATA_DIR / "reports/gym-champion.joblib"
GYM = DATA_DIR / "datasets/data.csv"


def known_snapshot(path, start, dataset):
    if not path.is_file() or path.stat().st_size > 1_000_000:
        return None
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != TRUSTED:
        return None
    pack = joblib.load(BytesIO(blob))
    if pack["start"] == start and pack["sha256"] == dataset and pack["name"] == "adaptive":
        return pack
    return None


def verify(period=7, refit=False, path=GYM, snapshot=SNAPSHOT):
    start_time = time.perf_counter()
    if not path.is_file():
        raise ValueError("Нужен data/datasets/data.csv из Campus Gym. Подготовка описана в README. "
                         "Опубликованные показатели доступны и без файла.")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if not 0 <= period < len(report["windows"]):
        raise ValueError("Выберите одну из восьми недель")
    if path.stat().st_size > 20_000_000 or sha256(path.read_bytes()).hexdigest() != report["csv_sha256"]:
        raise ValueError("Контрольная сумма CSV отличается от исходной. Для других данных запустите benchmark")
    window = report["windows"][period]
    reference = window["models"]["adaptive"]
    data = make_window(load_inputs(path), window["start"])
    pack = None if refit else known_snapshot(snapshot, window["start"], report["csv_sha256"])
    if pack:
        origins = issues(6 * WEEK)
        pred = pack["model"].predict_many(data, origins, 96)
        truth = data.facts(origins[:, None] + np.arange(1, 97))
        metrics = compute_metrics(pred, truth, 96, pack["intervals"])
        radii = pack["intervals"].q
    else:
        result = backtest(AdaptiveBlend(), data, horizon=96, test_steps=WEEK)
        metrics = result.metrics
        pred, radii = result.predictions, result.intervals.q
    gap = float(abs(pred[::24] - np.array(reference["traces"])).max())
    interval_gap = float(abs(radii - np.array(reference["radii"])).max())
    checks = ("mae", "rmse", "coverage", "bias")
    same = (metrics["pairs"] == reference["pairs"] and gap <= .00051 and interval_gap <= .00051 and
            all(np.isclose(metrics[k], reference[k], atol=.00001, rtol=0) for k in checks))
    return dict(test_start=window["test_start"], end=window["end"], match=bool(same),
                refit=not bool(pack), pairs=metrics["pairs"], max_gap=gap,
                interval_gap=interval_gap, original=reference["mae"],
                seconds=round(time.perf_counter() - start_time, 2),
                **{k: metrics[k] for k in checks})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--week", type=int, choices=range(1, 9), default=8, help="номер недели из отчёта")
    p.add_argument("--refit", action="store_true", help="обучить модель заново")
    p.add_argument("--path", type=Path, default=GYM)
    args = p.parse_args()
    try:
        r = verify(args.week - 1, args.refit, args.path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("Обучение в памяти." if r["refit"] else "Проверенный локальный снимок модели.")
    print(f"Campus Gym, {r['test_start']} — {r['end']}. Проверено пар {r['pairs']}.")
    print(f"MAE {r['mae']:.3f}   RMSE {r['rmse']:.3f}   Покрытие {r['coverage']:.1%}")
    print(f"Максимальное отличие точек на графиках {r['max_gap']:.6f}. Время {r['seconds']} с.")
    if not r["match"]:
        raise SystemExit("Есть расхождение с эталоном. Сравните версии библиотек")
    print("Числа и графики воспроизведены в пределах округления.")


if __name__ == "__main__":
    main()
