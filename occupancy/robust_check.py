"""Повторяем сравнение версий из числовых сумм. См. docs/ROBUST.md."""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd

from . import edinburgh_check as ed
from .config import ROOT
from .forecast.adaptive import AdaptiveBlend
from .forecast.dataset import fill_gaps, make_data
from .forecast.evaluate import HorizonIntervals
from .forecast.robust import RobustLevel
from .forecast.recent import RecentChoice, NAMES
from .transfer_source import (
    FPS, GRID, LABELS_SHA, LARGE, OFFSETS, ROOMS,
    SECONDS, STATION, VIDEO_SHA, WEIGHTS_SHA, check,
)
from .visit_check import select_start

REPORT = ROOT / "occupancy/web/static/robust.json"
DAYS = ROOT / "data/reports/comparison-days.json.gz"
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
    new = RecentChoice(96).fit(past)
    forecasts = simple(data.y[train], data.y[origins], 96)
    forecasts["adaptive"] = v1.predict_many(data, origins, 96)
    forecasts["v2"] = RobustLevel.predict_many(new, data, origins, 96)
    forecasts["v3"], selected = new.predict_many(data, origins, 96, details=True)
    if audit:
        forecasts["observed"] = v1.predict_many(data, origins, 96, observed_history=True)
    return data, train, cal, control, origins, frame.truth.to_numpy(), forecasts, new, selected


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


def evaluate(truth, origins, forecasts, cal, control, days, slots, selected, *, horizons=ed.HORIZONS):
    """Один индекс пар для всех методов. Разделение на примеры выполняется после расчёта."""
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
            # Разрез по факту только после прогнозирования, недоступен при реальной выдаче.
            for name, subset in (("occupied", actual > 0), ("empty", actual == 0)):
                stats[name] = float(errors[key][subset].mean()) if subset.any() else None
        dates = days[target]
        by_day = []
        for d in np.unique(dates):
            ix = dates == d
            by_day.append(dict(date=str(d), n=int(ix.sum()),
                               mae={k: float(e[ix].mean()) for k, e in errors.items()}))
        keep = np.arange(len(pos))
        points = [[str(dates[i]), int(slots[target[i]]), float(actual[i]),
                   *[float(forecasts[k][pos[i], h-1]) for k in keys]] for i in keep]
        choices = selected[pos, h-1]
        report[str(h)] = dict(n=len(target), peak_day=str(dates[np.argmax(actual)]), calibration=int(n[h-1]), scores=scores, by_day=by_day,
                              active=int((actual > 0).sum()),
                              choice_count={k: int((choices == i).sum()) for i, k in enumerate(NAMES)},
                              choices=[NAMES[choices[i]] for i in keep],
                              columns=keys, points=points, example_only=len(keep) < len(pos))
    return report, {k: f[0] for k, f in fitted.items()}


def decisions(truth, origins, forecasts, q, control, days, slots, *, seconds=False):
    """Решение фиксируется до просмотра будущего. У вокзала две непересекающиеся проверки."""
    output = []
    methods = [k for k in ("adaptive", "v2", "v3", "last") if k in forecasts]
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


def calendar_summary(data, train, cal, test, origins, truth, forecasts, new, selected, *, library=False):
    days = data.index.strftime("%Y-%m-%d").to_numpy()
    scope = (data.slot >= 36) & (data.slot < 84) if library else np.ones(len(truth), dtype=bool)
    scores, q = evaluate(truth, origins, forecasts, cal & scope, test & scope, days,
                         data.slot, selected)
    result = dict(horizons=scores, model=describe(new, ed.HORIZONS), split=[int(m.sum()) for m in (train, cal, test)],
                  dates=[np.unique(days[m]).tolist() for m in (train, cal, test)],
                  visits=decisions(truth, origins, forecasts, q, test & scope, days, data.slot),
                  min=float(np.nanmin(truth[test & scope])), max=float(np.nanmax(truth[test & scope])),
                  mean=float(np.nanmean(truth[test & scope])))
    if library:
        result["all_hours"] = evaluate(truth, origins, forecasts, cal, test, days,
                                       data.slot, selected)[0]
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
    result.update(diagnosis=diagnosis(*args[:-2]), input_sha256=OFFICE_ID)
    channels = saved["report"]["channels"]
    result["reference_input"] = channels["truth"]["models"]["adaptive"]["4"]["mae"]
    for key, row in result["horizons"].items():
        for method in ("adaptive", "average", "last"):
            old = channels["default"]["models"][method][key]
            col = 3 + row["columns"].index(method)
            points = [[ed.DATES.index(p[0])+1, p[1], round(p[col], 8)] for p in row["points"]]
            check(points == old["points"], f"Расхождение с Эдинбургом на горизонте {key}, метод {method}")
    return result


def split_examples(result, traces):
    """Для Git сохраняем два явных примера. Полная детализация — только в локальном кэше."""
    series = {}
    for scope in ("horizons", "all_hours"):
        series[scope] = {}
        for h, r in result[scope].items():
            series[scope][h] = dict(points=r["points"], choices=r["choices"])
            dates = (r["points"][0][0], r["peak_day"])
            selected = [(p, k) for p, k in zip(r["points"], r["choices"]) if p[0] in dates]
            r.update(points=[p for p, _ in selected], choices=[k for _, k in selected],
                     example_only=len(selected) < r["n"])
    details = ed.normalize(series)
    result["details_sha256"] = digest(details)
    if traces is not None:
        traces.update(details)


def library(source, room="library", *, traces=None):
    _, url, _, source_sha, count = ROOMS[room]
    check(source["sha256"] == source_sha and source["url"] == url, "Изменился вход ROBOD")
    days = sorted(source["days"])
    y = np.array([source["days"][day] for day in days], dtype=float)
    check(y.shape == (count, 96) and np.isfinite(y).all() and (y >= 0).all() and (y % 1 == 0).all(),
          "Неожиданные суточные ряды ROBOD")
    split = [26, 7, 14] if room == "library" else [15, 7, 7]
    index = pd.DatetimeIndex([t for day in days for t in pd.date_range(day, periods=96, freq="15min")])
    labels = np.repeat(np.repeat([0, 1, 2], split), 96)
    df = pd.DataFrame({"truth": y.ravel()/3, "input": y.ravel()/3, "block": labels}, index=index)
    args = calendar_replay(df, "Asia/Singapore", split[0]*96)
    result = calendar_summary(*args, library=True)
    result.update(input_sha256=digest(source), source_sha256=source_sha, peak=float(y.max()/3))
    split_examples(result, traces)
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
    recent = RecentChoice(16).fit_plain(corrected[train])
    forecasts["v3"], selected = recent.replay_plain(corrected, origins, details=True)
    days = np.full(SECONDS, "MOT20-02")
    scores, q = evaluate(truth, origins, forecasts, cal, test, days, slots, selected, horizons=horizons)
    measurement = {k: ed.metrics(truth[test], y[test]) for k, y in
                   (("raw", raw), ("tuned", tuned), ("adjusted", corrected),
                    ("constant", np.full(len(truth), truth[train].mean())))}
    return dict(horizons=scores, model=models["v2"], split=[55, 22, 33], detector=params,
                measurement=measurement, series=np.column_stack((truth, raw, tuned, corrected)).tolist(),
                min=float(truth[test].min()), max=float(truth[test].max()), mean=float(truth[test].mean()),
                visits=decisions(truth, origins, forecasts, q, test, days, slots, seconds=True),
                input_sha256=digest(source))



def station_source(data, size):
    source = dict(data, image_size=data.get("image_size", 640))
    check(source["image_size"] == size, "Неверный размер входа YOLO")
    return source


def build(*, small, large, inputs, details=None):
    small, large = station_source(small, 640), station_source(large, 1280)
    check(small["truth"] == large["truth"], "Две разные разметки вокзала")
    result = dict(version=2, office=office(), station=station(small), station1280=station(large),
                  station_input=small, large_input=large)
    for key, source in inputs.items():
        traces = details.setdefault(key, {}) if details is not None else None
        result[key] = library(source, key, traces=traces)
    return ed.normalize(result)


def write_days(details):
    payload = gzip.compress(ed.encoded(details).encode("utf8"), compresslevel=6, mtime=0)
    check(len(payload) < 500000, "Превышен лимит кэша по дням")
    DAYS.parent.mkdir(parents=True, exist_ok=True)
    temp = DAYS.with_suffix(".part")
    temp.write_bytes(payload)
    temp.replace(DAYS)


def display_report():
    """Если дополнительных чисел нет или версия другая, останутся подписанные примеры."""
    result = read(REPORT)
    if not DAYS.is_file():
        return result
    try:
        with gzip.open(DAYS, "rb") as f:
            raw = f.read(4_000_001)
        if len(raw) > 4_000_000:
            return result
        details = json.loads(raw)
        for key in ROOMS:
            if isinstance(details, dict) and key in details and digest(details[key]) == result[key]["details_sha256"]:
                for scope, values in details[key].items():
                    for h, rows in values.items():
                        result[key][scope][h].update(rows, example_only=False)
    except (OSError, EOFError, ValueError, RecursionError, zlib.error):
        pass
    return result


def verify():
    start = time.monotonic()
    expected = read(REPORT)
    inputs = {name: read(path) for name, (path, *_) in ROOMS.items() if path.is_file()}
    current = build(small=read(STATION) if STATION.is_file() else expected["station_input"],
                    large=read(LARGE) if LARGE.is_file() else expected["large_input"], inputs=inputs)
    rooms = {k: digest(current[k]) == digest(expected[k]) if k in current else None
             for k in ("office", "station", "station1280", *ROOMS)}
    return dict(rooms=rooms, seconds=round(time.monotonic()-start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Пересчитать все отчёты из локальных сумм")
    parser.add_argument("--days", action="store_true", help="Заменить локальную детализацию ROBOD без видео")
    args = parser.parse_args()
    if args.out or args.days:
        saved = read(REPORT) if REPORT.is_file() else {}
        details = {}
        data = build(small=read(STATION) if STATION.is_file() else saved["station_input"],
                     large=read(LARGE) if LARGE.is_file() else saved["large_input"],
                     inputs={name: read(path) for name, (path, *_) in ROOMS.items()}, details=details)
        if args.out:
            args.out.write_text(ed.encoded(data)+"\n", encoding="utf8", newline="\n")
            print(args.out, args.out.stat().st_size, "байт")
        if args.days:
            if not args.out and any(saved[k]["details_sha256"] != data[k]["details_sha256"] for k in ROOMS):
                raise SystemExit("Результат отличается от отчёта. Сверьте версии окружения и суммы.")
            write_days(details)
            print(DAYS.name, DAYS.stat().st_size, "байт")
    else:
        result = verify()
        print(json.dumps(result, ensure_ascii=False))
        if False in result["rooms"].values():
            raise SystemExit("Есть расхождения с отчётом")
        if None in result["rooms"].values():
            print("Пропущены помещения ROBOD без локальных сумм. См. docs/ROBUST.md.")


if __name__ == "__main__":
    main()
