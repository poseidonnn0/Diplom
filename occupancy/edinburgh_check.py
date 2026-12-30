"""Сквозной опыт на одном офисе. Повторный расчёт только по сохранённым суммам."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .config import ROOT
from .edinburgh_source import DATES, GRID, MIN_LABELS, OFFSETS, TOLERANCE, require
from .forecast.adaptive import AdaptiveBlend
from .forecast.dataset import prepare
from .forecast.evaluate import HorizonIntervals
from .visit_check import select_start

REPORT = ROOT / "occupancy/web/static/edinburgh.json"
TRAIN = (1, 2, 4, 5, 6, 7)
CALIBRATE = (8, 9)
CONTROL = (10, 11, 12)
HORIZONS = (1, 4, 12, 16, 96)
ZONE = "Europe/London"
DEFAULT = GRID.index(.5)
METHODS = ("adaptive", "last", "seasonal_naive", "weekly_profile", "average")


def validate(source):
    require(source["version"] == 1 and tuple(source["thresholds"]) == GRID
            and tuple(source["offsets"]) == OFFSETS and source["tolerance"] == TOLERANCE
            and source["min_labels"] == MIN_LABELS, "Изменился протокол выборки")
    days = source["days"]
    require(len(days) == len(DATES), "Выборка ещё не завершена")
    for i, day in enumerate(days, 1):
        require(day["day"] == i and day["date"] == DATES[i-1], "Изменились день или порядок записей")
        if i == 3:
            require(day.get("skip") == "index_mismatch" and "slots" not in day
                    and day["indexed"] != day["timestamps"] == day["annotations"], "День 3 должен быть исключён")
            continue
        require("skip" not in day and day["indexed"] == day["timestamps"] == day["annotations"], "Сдвиг записей")
        slots = day["slots"]
        code = [s[0] for s in slots]
        require(code and code == sorted(set(code)) and 0 <= code[0] <= code[-1] < 96, "Ошибка 15-минутной сетки")
        require(len(slots)*len(OFFSETS) == day["sampled"] >= day["matched"] > 0, "Ошибка числа кадров")
        require(np.shape(day["error_sums"]) == (len(GRID), 4), "Не все пороги проверены")
        for _, n, value, sampled, counts in slots:
            require(0 <= n <= 900 and ((n < MIN_LABELS and value is None) or
                    (n >= MIN_LABELS and value is not None and 0 <= value <= 4*n)), "Ошибка эталона")
            require(sampled is None or 0 <= sampled <= len(OFFSETS)*4, "Ошибка разметки кадра")
            require(len(counts) == len(GRID) and min(counts) >= 0 and list(counts) == sorted(counts, reverse=True),
                    "Ошибка подсчёта по порогам")
    return {d["day"]: d for d in days if "skip" not in d}


def frame_metrics(days, ids):
    """Отдельные ошибки в одной точке времени с независимыми рамками авторов архива."""
    tally = np.sum([days[i]["error_sums"] for i in ids], axis=0)
    n = sum(days[i]["matched"] for i in ids)
    return [dict(threshold=GRID[i], n=n, mae=float(row[0]/n), rmse=float(np.sqrt(row[1]/n)),
                 bias=float(row[2]/n), exact=float(row[3]/n)) for i, row in enumerate(tally)]


def select_threshold(days):
    # Исключительно ранние съёмки. При совпадении ошибок предпочитаем порог приложения.
    train = frame_metrics(days, TRAIN)
    return min(range(len(GRID)), key=lambda k: (train[k]["mae"], round(abs(GRID[k] - .5), 3), -GRID[k]))


def time_frame(days, threshold):
    rows = []
    for i, d in days.items():
        for slot, n, value, sampled, counts in d["slots"]:
            rows.append(dict(ts=pd.Timestamp(d["date"]) + pd.Timedelta(minutes=15*slot), day=i, n=n,
                             truth=value/n if value is not None else np.nan,
                             sample=sampled/len(OFFSETS) if sampled is not None else np.nan,
                             default=counts[DEFAULT]/len(OFFSETS), tuned=counts[threshold]/len(OFFSETS)))
    return pd.DataFrame(rows).set_index("ts").sort_index()


def metrics(y, predicted, radius=None):
    good = np.isfinite(y) & np.isfinite(predicted)
    errors = predicted[good] - y[good]
    if not len(errors):
        return dict(n=0, mae=None, rmse=None, bias=None, coverage=None, width=None)
    result = dict(n=len(errors), mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                  bias=float(errors.mean()), coverage=None, width=None)
    if radius is not None:
        low, high = np.maximum(0., predicted[good] - radius), predicted[good] + radius
        result.update(coverage=float(np.mean((y[good] >= low) & (y[good] <= high))),
                      width=float(np.mean(high-low)))
    return result


def replay_models(df, channel):
    """Только один ряд на вход. Даты сохраняются, в тесте веса меняются по прошлым ошибкам счётчика."""
    data = prepare(df[channel], 15, ZONE)
    index = data.index.tz_localize(None)
    require(index.equals(pd.date_range(df.index.min(), df.index.max(), freq="15min")), "Потеряна привязка времени")
    aligned = df.reindex(index)
    observed = data.observed
    train = np.flatnonzero(aligned.day.isin(TRAIN).to_numpy() & observed)
    model = AdaptiveBlend(horizon=96).fit(data.head(int(train[-1])+1))
    calibration = aligned.day.isin(CALIBRATE).to_numpy()
    control = aligned.day.isin(CONTROL).to_numpy()
    origins = np.flatnonzero(observed & (calibration | control))
    # Прогноз для каждого выпуска строится без целевой разметки.
    forecasts = {"adaptive": model.predict_many(data, origins, 96)}
    if channel == "default":
        forecasts.update({m.name: m.predict_many(data, origins, 96) for m in model.models
                          if m.name in {"seasonal_naive", "weekly_profile"}})
        forecasts["last"] = np.repeat(data.y[origins, None], 96, axis=1)
        forecasts["average"] = np.full((len(origins), 96), data.y[train].mean())
    return index, aligned, origins, calibration, control, forecasts


def radii_for(prediction, facts, calibration, origins):
    """Пары для калибровки целиком предшествуют тесту. Без пяти пар интервал не выдаём."""
    errors = np.full(prediction.shape, np.nan)
    for i, t in enumerate(origins):
        if calibration[t]:
            cols = np.arange(min(96, len(facts)-t-1))
            cols = cols[calibration[t+cols+1]]
            errors[i, cols] = np.abs(prediction[i, cols] - facts[t+cols+1])
    n = np.isfinite(errors).sum(axis=0)
    valid = n >= 5
    q = np.full(96, np.nan)
    if valid.any():
        q[valid] = HorizonIntervals(.8).fit(errors[:, valid]).q
    return q, n


def choose_visit(prediction, q):
    """Выбираем час от 12 до 16 до чтения фактических значений."""
    if not (np.isfinite(prediction[:16]).all() and np.isfinite(q[:16]).all()):
        return None
    return select_start(prediction, q, length=4, first=0, last=16)


def visits(index, aligned, origins, prediction, q):
    selected = {}
    for pos, t in enumerate(origins):
        if aligned.day.iloc[t] in CONTROL and index[t].strftime("%H:%M") == "11:45":
            selected[int(aligned.day.iloc[t])] = (t, pos, choose_visit(prediction[pos], q))
    results = []
    for day in CONTROL:
        if day not in selected or selected[day][2] is None:
            continue
        t, pos, chosen = selected[day]
        future = aligned.truth.iloc[t+1:t+17].to_numpy()
        if len(future) != 16 or not np.isfinite(future).all():
            continue
        peaks = [float(np.max(future[i:i+4])) for i in range(13)]
        best = int(np.argmin(peaks))
        results.append(dict(day=day, choice=int(chosen), oracle=best, actual=peaks[chosen],
                            first=peaks[0], last=peaks[-1], best=peaks[best], peaks=peaks,
                            expected=prediction[pos, :16].tolist(), upper=(prediction[pos, :16]+q[:16]).tolist(),
                            facts=future.tolist()))
    return results


def evaluate_channel(df, channel):
    index, aligned, origins, cal, test, predictions = replay_models(df, channel)
    truth = aligned.truth.to_numpy()
    if channel == "default":
        require(set(predictions) == set(METHODS), "Изменились методы сравнения")
    method_results = {}
    for key, matrix in predictions.items():
        require(np.isfinite(matrix).all(), "В прогнозе есть пропуски")
        q, cal_n = radii_for(matrix, truth, cal, origins)
        result = {}
        for h in HORIZONS:
            valid = test[origins] & (origins + h < len(index))
            selected = np.flatnonzero(valid)
            target = origins[selected] + h
            ok = test[target] & np.isfinite(truth[target])
            selected, target = selected[ok], target[ok]
            estimate = matrix[selected, h-1]
            actual = truth[target]
            radius = float(q[h-1]) if np.isfinite(q[h-1]) else None
            entry = metrics(actual, estimate, radius)
            entry.update(calibration_n=int(cal_n[h-1]), radius=radius)
            entry["points"] = [[int(aligned.day.iloc[t]), index[t].hour*4+index[t].minute//15, float(v)]
                               for t, v in zip(target, estimate)]
            result[str(h)] = entry
        method_results[key] = result
    matrix = predictions["adaptive"]
    q, _ = radii_for(matrix, truth, cal, origins)
    return dict(models=method_results, visits=visits(index, aligned, origins, matrix, q))


def calculate(source):
    days = validate(source)
    chosen = select_threshold(days)
    df = time_frame(days, chosen)
    control = df[df.day.isin(CONTROL)]
    reference = control.truth.to_numpy()
    channels = {k: evaluate_channel(df, k) for k in ("default", "truth", "sample")}
    # При совпадении порога второй прогон тех же чисел не образует новый эксперимент.
    if chosen != DEFAULT:
        channels["tuned"] = evaluate_channel(df, "tuned")
    report = dict(
        chosen=chosen, default=DEFAULT,
        slots=dict(train=int(df.day.isin(TRAIN).sum()), calibration=int(df.day.isin(CALIBRATE).sum()),
                   control=len(control), evaluated=int(control.truth.notna().sum()),
                   valid_labels=int(df.n.sum()), control_labels=int(control.n.sum())),
        frames=dict(train=frame_metrics(days, TRAIN), control=frame_metrics(days, CONTROL)),
        measurement={k: metrics(reference, control[k].to_numpy()) for k in ("default", "tuned", "sample")},
        channels=channels)
    return report


def normalize(obj):
    if isinstance(obj, float):
        require(np.isfinite(obj), "Некорректная метрика")
        return round(obj, 8)
    if isinstance(obj, list):
        return [normalize(t) for t in obj]
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items()}
    return obj


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def build(source):
    content = sha256(encoded(source).encode("utf8")).hexdigest()
    from importlib.metadata import version

    libs = {p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn")}
    return dict(source=source, software=libs, input_sha256=content, report=normalize(calculate(source)))


def verify(reference=None):
    """Повторяем все модели и решения с того места, где уже закончился подсчёт людей."""
    then = time.monotonic()
    reference = reference or json.loads(REPORT.read_text("utf-8"))
    new = build(reference["source"])
    summary = new["report"]
    score = summary["channels"]["default"]["models"]["adaptive"]["4"]
    same = (new["input_sha256"] == reference["input_sha256"] and
            encoded(new["report"]) == encoded(reference["report"]))
    return dict(match=same, seconds=round(time.monotonic()-then, 2),
                mae=score["mae"], pairs=score["n"], coverage=score["coverage"],
                slots=summary["slots"]["control"], input_sha256=new["input_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Суммы после выборочного чтения видео")
    parser.add_argument("--out", type=Path, help="Локальный отчёт по указанным суммам")
    parser.add_argument("--html", type=Path, help="Автономная интерактивная версия")
    args = parser.parse_args()
    if args.input:
        if not (args.out or args.html):
            parser.error("Укажите --out или --html")
        data = build(json.loads(args.input.read_text("utf8")))
    else:
        data = json.loads(REPORT.read_text("utf8"))
        check = verify(data)
        print(json.dumps(check, ensure_ascii=False))
        if not check["match"]:
            raise SystemExit("Расчёты отличаются от эталона. Сравните версии библиотек.")
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(encoded(data) + "\n", encoding="utf8", newline="\n")
    if args.html:
        from .edinburgh_page import export_html
        export_html(data, args.html)


if __name__ == "__main__":
    main()
