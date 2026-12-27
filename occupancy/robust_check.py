"""Повторяем сравнение версий из числовых сумм. См. docs/ROBUST.md."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import edinburgh_check as ed
from .config import ROOT
from .forecast.adaptive import AdaptiveBlend
from .forecast.dataset import fill_gaps, make_data
from .forecast.evaluate import HorizonIntervals
from .forecast.robust import RobustLevel
from .transfer_source import (
    FPS, GRID, LABELS_SHA, LIBRARY, LIBRARY_FILE, LIBRARY_SHA, OFFSETS,
    SECONDS, STATION, VIDEO_SHA, WEIGHTS_SHA, check,
)
from .visit_check import select_start

REPORT = ROOT / "occupancy/web/static/robust.json"
OFFICE_ID = "39cbbe11654516e9a3592e2897b37fdf0b01ff9ca453e540fa6c0f39bfb54645"


def digest(obj):
    return sha256(ed.encoded(obj).encode("utf8")).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def describe(model, horizons):
    return dict(calendar=model.calendar, selection=model.scores, center=model.center.tolist(),
                weight={str(h): float(model.weights[h-1]) for h in horizons},
                support={str(h): int(model.support[h-1]) for h in horizons})


def simple(train, now, horizon):
    shape = (len(now), horizon)
    return dict(average=np.full(shape, np.mean(train)), median=np.full(shape, np.median(train)),
                last=np.broadcast_to(now[:, None], shape))


def calendar_replay(frame, tz, cut, *, audit=False):
    """Вход ограничен подсчётами. Ни одной метки контроля для подбора параметров."""
    index = pd.date_range(frame.index.min(), frame.index.max(), freq="15min")
    frame = frame.reindex(index)
    series = frame["input"].tz_localize(tz)
    data = make_data(fill_gaps(series, 96), 15)
    data.observed = series.notna().to_numpy()
    train, cal, control = (frame.block.eq(i).to_numpy() & data.observed for i in range(3))
    end = int(np.flatnonzero(train)[-1]) + 1
    check(train.sum() == cut and not (cal | control)[:end].any(), "Нарушены границы обучения")
    past = data.head(end)
    origins = np.flatnonzero(cal | control)
    v1 = AdaptiveBlend(96).fit(past)
    new = RobustLevel(96).fit(past)
    forecasts = simple(data.y[train], data.y[origins], 96)
    forecasts["adaptive"] = v1.predict_many(data, origins, 96)
    forecasts["v2"] = new.predict_many(data, origins, 96)
    if audit:
        forecasts["observed"] = v1.predict_many(data, origins, 96, observed_history=True)
    return data, train, cal, control, origins, frame.truth.to_numpy(), forecasts, new


def pairs(origins, mask, h):
    pos = np.flatnonzero(mask[origins] & (origins+h < len(mask)))
    pos = pos[mask[origins[pos]+h]]
    return pos, origins[pos] + h


def calibrate(matrix, truth, origins, mask):
    radii = np.full(matrix.shape[1], np.nan)
    n = np.zeros(len(radii), dtype=int)
    for col in range(len(radii)):
        pos, target = pairs(origins, mask & np.isfinite(truth), col+1)
        n[col] = len(target)
        if len(target) >= 5:
            errors = np.abs(matrix[pos, col] - truth[target])
            radii[col] = HorizonIntervals(.8).fit(errors[:, None]).q[0]
    return radii, n


def evaluate(truth, origins, forecasts, cal, control, days, slots, *, detail="all", horizons=ed.HORIZONS):
    """Один индекс пар для всех методов. В библиотеке публикуем пример первого дня и суточные ошибки."""
    fitted = {k: calibrate(v, truth, origins, cal) for k, v in forecasts.items()}
    report = {}
    for h in horizons:
        pos, target = pairs(origins, control & np.isfinite(truth), h)
        check(len(target) > 0, "Нет общих проверочных пар")
        actual = truth[target]
        scores, errors = {}, {}
        keys = list(forecasts)
        for key, matrix in forecasts.items():
            predicted = matrix[pos, h-1]
            check(np.isfinite(predicted).all(), "Некорректный прогноз")
            q, n = fitted[key]
            radius = float(q[h-1]) if np.isfinite(q[h-1]) else None
            stats = ed.metrics(actual, predicted, radius)
            stats.update(radius=radius)
            scores[key] = stats
            errors[key] = np.abs(predicted-actual)
        dates = days[target]
        by_day = []
        for d in np.unique(dates):
            ix = dates == d
            by_day.append(dict(date=str(d), n=int(ix.sum()),
                               mae={k: float(e[ix].mean()) for k, e in errors.items()}))
        keep = np.arange(len(pos)) if detail == "all" else np.flatnonzero(dates == dates[0])
        points = [[str(dates[i]), int(slots[target[i]]), float(actual[i]),
                   *[float(forecasts[k][pos[i], h-1]) for k in keys]] for i in keep]
        report[str(h)] = dict(n=len(target), calibration=int(n[h-1]), scores=scores, by_day=by_day,
                              columns=keys, points=points, example_only=len(keep) < len(pos))
    return report, {k: f[0] for k, f in fitted.items()}


def decisions(truth, origins, forecasts, q, control, days, slots, *, seconds=False):
    """Решение фиксируется до просмотра будущего. У вокзала две непересекающиеся проверки."""
    output = []
    methods = [k for k in ("adaptive", "v2", "last") if k in forecasts]
    for i, t in enumerate(origins):
        if not control[t] or (seconds and t not in (77, 93)) or (not seconds and slots[t] != 47):
            continue
        stop = t + 17
        if stop > len(truth) or not control[t:stop].all():
            continue
        if any(not np.isfinite(q[k][:16]).all() for k in methods):
            continue
        chosen = {k: int(select_start(forecasts[k][i], q[k], 4, 0, 16)) for k in methods}
        future = truth[t+1:stop]
        if not np.isfinite(future).all():
            continue
        peaks = [float(max(future[start:start+4])) for start in range(13)]
        chosen.update(first=0, last_slot=12, best=int(np.argmin(peaks)))
        output.append(dict(date=str(days[t]), start=int(slots[t])+1, choices=chosen,
                           peaks={k: peaks[offset] for k, offset in chosen.items()}))
    check(output, "Не осталось полных окон планирования")
    return dict(cases=output, means={k: float(np.mean([row["peaks"][k] for row in output]))
                                     for k in output[0]["peaks"]})


def calendar_summary(data, train, cal, test, origins, truth, forecasts, new, *, library=False):
    days = data.index.strftime("%Y-%m-%d").to_numpy()
    scope = (data.slot >= 36) & (data.slot < 84) if library else np.ones(len(truth), dtype=bool)
    detail = "first" if library else "all"
    scores, q = evaluate(truth, origins, forecasts, cal & scope, test & scope, days,
                         data.slot, detail=detail)
    result = dict(horizons=scores, model=describe(new, ed.HORIZONS), split=[int(m.sum()) for m in (train, cal, test)],
                  dates=[np.unique(days[m]).tolist() for m in (train, cal, test)],
                  visits=decisions(truth, origins, forecasts, q, test & scope, days, data.slot),
                  min=float(np.nanmin(truth[test & scope])), max=float(np.nanmax(truth[test & scope])),
                  mean=float(np.nanmean(truth[test & scope])))
    if library:
        result["all_hours"] = evaluate(truth, origins, forecasts, cal, test, days,
                                       data.slot, detail=detail)[0]
    return result



def diagnosis(data, train, _cal, test, origins, truth, forecasts):
    pos, target = pairs(origins, test & np.isfinite(truth), 4)
    actual = truth[target]
    old, mean = (forecasts[k][pos, 3] for k in ("adaptive", "average"))
    delta = np.abs(actual-old) - np.abs(actual-mean)
    days = data.dow[target]
    slots = data.slot[target]
    support = np.array([np.count_nonzero(train & (data.dow == day) & (data.slot == slot))
                        for day, slot in zip(days, slots)])
    groups = []
    for label, keep in (("empty", actual == 0), ("one", actual == 1), ("other", (actual != 0) & (actual != 1))):
        groups.append(dict(group=label, n=int(keep.sum()), excess=float(delta[keep].sum()),
                           adaptive=float(np.abs(old[keep]-actual[keep]).mean()),
                           average=float(np.abs(mean[keep]-actual[keep]).mean())))
    lags = []
    for h in range(1, 5):
        origin = np.flatnonzero(train[:-h] & train[h:])
        x, y = data.y[origin], data.y[origin+h]
        lags.append(dict(h=h, n=len(origin), r=float(np.corrcoef(x, y)[0, 1]),
                         last=float(np.abs(x-y).mean()), average=float(np.abs(data.y[train].mean()-y).mean())))
    return dict(groups=groups, lags=lags, excess=float(delta.sum()), support=np.bincount(support).tolist(),
                train_grid=int(np.flatnonzero(train)[-1])+1)


def office():
    saved = read(ed.REPORT)
    check(digest(saved["source"]) == OFFICE_ID, "Изменились данные Эдинбурга")
    df = ed.time_frame(ed.validate(saved["source"]), ed.DEFAULT)
    df["input"] = df["default"]
    df["block"] = np.select([df.day.isin(ed.TRAIN), df.day.isin(ed.CALIBRATE)], [0, 1], default=2)
    args = calendar_replay(df, ed.ZONE, 117, audit=True)
    result = calendar_summary(*args)
    result.update(diagnosis=diagnosis(*args[:-1]), input_sha256=OFFICE_ID)
    channels = saved["report"]["channels"]
    result["reference_input"] = channels["truth"]["models"]["adaptive"]["4"]["mae"]
    for key, row in result["horizons"].items():
        for method in ("adaptive", "average", "last"):
            old = channels["default"]["models"][method][key]
            col = 3 + row["columns"].index(method)
            points = [[ed.DATES.index(p[0])+1, p[1], round(p[col], 8)] for p in row["points"]]
            check(points == old["points"], f"Расхождение с Эдинбургом на горизонте {key}, метод {method}")
    return result


def library(source):
    check(source["sha256"] == LIBRARY_SHA and source["url"] == LIBRARY_FILE, "Изменился вход ROBOD")
    days = sorted(source["days"])
    y = np.array([source["days"][day] for day in days], dtype=float)
    check(y.shape == (47, 96) and np.isfinite(y).all() and (y >= 0).all() and (y % 1 == 0).all(),
          "Ожидались 47 суточных рядов ROBOD")
    index = pd.DatetimeIndex([t for day in days for t in pd.date_range(day, periods=96, freq="15min")])
    labels = np.repeat(np.repeat([0, 1, 2], [26, 7, 14]), 96)
    df = pd.DataFrame({"truth": y.ravel()/3, "input": y.ravel()/3, "block": labels}, index=index)
    args = calendar_replay(df, "Asia/Singapore", 26*96)
    result = calendar_summary(*args, library=True)
    result.update(input_sha256=digest(source), source_sha256=LIBRARY_SHA, peak=float(y.max()/3))
    return result


def correct_detector(truth, matrix, end=55):
    """Подбор порога и неотрицательного наклона исключительно на первых секундах."""
    errors = np.mean(np.abs(matrix[:end]-truth[:end, None]), axis=0)
    best = min(range(len(GRID)), key=lambda i: (errors[i], round(abs(GRID[i]-.5), 3), -GRID[i]))
    tuned = matrix[:, best]
    x, y = tuned[:end], truth[:end]
    dx = x - x.mean()
    slope = float(max(0., np.dot(dx, y-y.mean()) / max(1.e-8, np.dot(dx, dx))))
    intercept = float(y.mean()-slope*x.mean())
    adjusted = np.maximum(0, slope*tuned+intercept)
    return dict(threshold=GRID[best], slope=slope, intercept=intercept, train_mae=errors.tolist()), tuned, adjusted


def station(source):
    check((source["labels_sha256"], source["video_sha256"], source["weights_sha256"]) ==
          (LABELS_SHA, VIDEO_SHA, WEIGHTS_SHA), "Изменился вход MOT20")
    check(source["fps"] == FPS and source["offsets"] == list(OFFSETS) and source["thresholds"] == list(GRID),
          "Неверные параметры выборки MOT20")
    counts = np.asarray(source["counts"], dtype=float)
    sums = np.asarray(source["truth"], dtype=float)
    check(sums.shape == (SECONDS,) and counts.shape == (SECONDS, len(GRID)) and (sums >= 0).all()
          and (counts >= 0).all() and (np.diff(counts, axis=1) <= 0).all()
          and (sums % 1 == 0).all() and (counts % 1 == 0).all(), "Ошибка агрегатов MOT20")
    truth = sums / FPS
    detected = counts / len(OFFSETS)
    raw = detected[:, GRID.index(.5)]
    params, tuned, corrected = correct_detector(truth, detected)
    slots = np.arange(SECONDS)
    train, cal, test = slots < 55, (slots >= 55) & (slots < 77), slots >= 77
    origins = np.flatnonzero(cal | test)
    horizons = (1, 4, 12, 16)
    forecasts = simple(corrected[train], corrected[origins], 16)
    models = {}
    for key, signal in (("v2", corrected), ("raw", raw), ("labels", truth)):
        model = RobustLevel(16).fit_plain(signal[train])
        forecasts[key] = model.predict_plain(signal[origins])
        models[key] = describe(model, horizons)
    days = np.full(SECONDS, "MOT20-02")
    scores, q = evaluate(truth, origins, forecasts, cal, test, days, slots, horizons=horizons)
    measurement = {k: ed.metrics(truth[test], y[test]) for k, y in
                   (("raw", raw), ("tuned", tuned), ("adjusted", corrected),
                    ("constant", np.full(len(truth), truth[train].mean())))}
    return dict(horizons=scores, model=models["v2"], split=[55, 22, 33], detector=params,
                measurement=measurement, series=np.column_stack((truth, raw, tuned, corrected)).tolist(),
                min=float(truth[test].min()), max=float(truth[test].max()), mean=float(truth[test].mean()),
                visits=decisions(truth, origins, forecasts, q, test, days, slots, seconds=True),
                input_sha256=digest(source))



def build(*, station_input, library_input=None):
    result = dict(version=1, office=office(), station=station(station_input), station_input=station_input)
    if library_input is not None:
        result["library"] = library(library_input)
    return ed.normalize(result)


def verify():
    start = time.monotonic()
    expected = read(REPORT)
    current = build(station_input=read(STATION) if STATION.is_file() else expected["station_input"],
                    library_input=read(LIBRARY) if LIBRARY.is_file() else None)
    rooms = {k: digest(current[k]) == digest(expected[k]) if k in current else None
             for k in ("office", "station", "library")}
    return dict(rooms=rooms, seconds=round(time.monotonic()-start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Пересчитать все три отчёта из локальных сумм")
    args = parser.parse_args()
    if args.out:
        data = build(station_input=read(STATION), library_input=read(LIBRARY))
        args.out.write_text(ed.encoded(data)+"\n", encoding="utf8", newline="\n")
        print(args.out, args.out.stat().st_size, "байт")
    else:
        result = verify()
        print(json.dumps(result, ensure_ascii=False))
        if False in result["rooms"].values():
            raise SystemExit("Есть расхождения с отчётом")
        if None in result["rooms"].values():
            print("Библиотека пропущена. Для повтора нужны локальные суммы ROBOD.")


if __name__ == "__main__":
    main()
