"""Сравнить вклад поправки на спрос, обновления весов и разделения горизонтов."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark import WEEK, load_inputs, make_window
from .forecast.adaptive import AdaptiveBlend, EXPERTS, combine_history, recent_weights
from .forecast.evaluate import HorizonIntervals, compute_metrics, horizon_buckets

H = 96


def issues(start):
    return np.arange(start - 1, start + WEEK - H, 4)


def fixed_weights(predictions, truth, spd):
    """По одной оценке экспертов на неделе выбора, дальше веса не меняются."""
    weights = np.empty((predictions.shape[1], predictions.shape[2]))
    for part in horizon_buckets(H, spd).values():
        target = truth[:, part]
        mask = np.isfinite(target)
        errors = np.abs(predictions[:, part][mask] - target[mask, None])
        weights[part] = recent_weights(errors, np.zeros(len(errors)))
    return weights


def evaluate_window(data, window):
    selection, calibration, test = [issues(i * WEEK) for i in (4, 5, 6)]
    all_issues = np.arange(selection[0], test[-1] + 1, 4)
    model = AdaptiveBlend().fit(data.head(4 * WEEK))
    predictions = np.stack([m.predict_many(data, all_issues, H) for m in model.models], axis=-1)
    step = np.arange(1, H + 1)
    selection_truth = data.facts(selection[:, None] + step)
    frozen = fixed_weights(predictions[np.searchsorted(all_issues, selection)], selection_truth, data.spd)
    origins = np.concatenate((calibration, test))
    values = predictions[np.searchsorted(all_issues, origins)]
    history = all_issues[:-1]
    args = data, origins, H, history, all_issues
    adaptive, logs = combine_history(*args, predictions)
    metrics = {}
    alternatives = {
        "equal": values.mean(axis=-1),
        "frozen": (frozen[None] * values).sum(axis=-1),
        "without_scale": combine_history(*args, predictions[:, :, :-1])[0],
        "without_groups": combine_history(*args, predictions, grouped=False)[0],
        "adaptive": adaptive,
    }
    truth = data.facts(origins[:, None] + step)
    split = len(calibration)
    for name, p in alternatives.items():
        band = HorizonIntervals(.8).fit(abs(p[:split] - truth[:split]))
        metrics[name] = compute_metrics(p[split:], truth[split:], data.spd, band)
    baseline = window["models"]["adaptive"]
    if not np.isclose(metrics["adaptive"]["mae"], baseline["mae"], atol=1e-6, rtol=0):
        raise ValueError("Разные результаты двух расчётов. Проверьте версии ПО и исходный CSV")
    if not np.allclose(adaptive[split::24], np.asarray(baseline["traces"]), atol=.00051, rtol=0):
        raise ValueError("Не воспроизвёлся суточный график")
    return dict(test_start=window["test_start"], metrics=metrics, issues=logs[split::24])


def run(path, report_path, output):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != report["csv_sha256"]:
        raise ValueError("Исходный набор отличается от эксперимента")
    inputs = load_inputs(path)
    results = []
    for window in report["windows"]:
        row = evaluate_window(make_window(inputs, window["start"]), window)
        results.append(row)
        print(row["test_start"], {name: round(m["mae"], 3) for name, m in row["metrics"].items()}, flush=True)
    data = {"experts": [m.name for m in EXPERTS], "csv_sha256": digest, "windows": results}
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=Path("data/datasets/data.csv"))
    p.add_argument("--report", type=Path, default=Path("data/reports/gym.json"))
    p.add_argument("--out", type=Path, default=Path("data/reports/ablation.json"))
    args = p.parse_args()
    run(args.path, args.report, args.out)
