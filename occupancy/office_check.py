"""Независимая проверка на счётчиках офисов AAU. Сырые показания обрабатываются в памяти."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .ablation import issues
from .benchmark import WEEK
from .forecast.adaptive import AdaptiveBlend, EXPERTS, combine_history
from .forecast.dataset import fill_gaps, make_data
from .forecast.evaluate import HorizonIntervals

SOURCE = "https://doi.org/10.5281/zenodo.10673763"
CSV = "https://zenodo.org/api/records/10673763/files/dataset__2023_02_27__2023_12_31.csv/content"
TZ = "Europe/Copenhagen"
ROOMS = {k: f"Room{k}:People__amount" for k in "ABCDEF"}
# Все понедельники. Соседние блоки обучения перекрываются, тестовые недели — нет.
# В этой проверке не переставляем местные часы внутри 49-дневного блока.
def starts():
    for first in pd.date_range("2023-02-27", "2023-11-13", tz=TZ, freq="W-MON"):
        if first.utcoffset() == (first + pd.DateOffset(days=49)).utcoffset():
            yield str(first.date())


H = 96
MIN_SHARE = .60


def load_offices(path=None):
    buf = BytesIO()
    if path:
        if path.stat().st_size > 100_000_000:
            raise ValueError("Превышен размер файла")
        buf.write(path.read_bytes())
    else:
        with requests.get(CSV, stream=True, timeout=(10, 45)) as r:
            r.raise_for_status()
            for block in r.iter_content(256 * 1024):
                buf.write(block)
                if buf.tell() > 100_000_000:
                    raise ValueError("Превышен размер ответа Zenodo")
    digest = sha256(buf.getbuffer()).hexdigest()
    buf.seek(0)
    df = pd.read_csv(buf, sep=";", encoding="utf-8-sig", usecols=["timestamp", *ROOMS.values()], na_values="#N/A")
    buf.close()
    df.index = pd.to_datetime(df.pop("timestamp"), utc=True, errors="coerce").dt.tz_convert(TZ)
    undated = int(df.index.isna().sum())
    df = df.loc[df.index.notna()]
    repeated = df.index.duplicated(keep=False)
    print(f"AAU: {len(df)} dates, duplicated rows {repeated.sum()}, "
          f"sorted {df.index.is_monotonic_increasing}, {df.index.min()} - {df.index.max()}", flush=True)
    print(f"Без времени пропущено {undated}", flush=True)
    if len(df) < 85000:
        raise ValueError("Неполный набор AAU или некорректные метки времени")
    # Одинаковую UTC-метку нельзя приписать двум разным моментам. Пропускаем спорные строки.
    if repeated.any():
        print("Повторяющиеся метки", df.index[repeated].min(), df.index[repeated].max(), flush=True)
    df = df.loc[~repeated].sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.where((df >= 0) & np.isfinite(df))
    return df, digest, int(repeated.sum()), undated


def office_series(raw, start):
    grid = pd.date_range(pd.Timestamp(start, tz=TZ), periods=7 * WEEK, freq="15min")
    if grid[0].utcoffset() != grid[-1].utcoffset():
        raise ValueError("Недопустим переход времени внутри блока")
    bins = raw.resample("15min")
    series = bins.mean().where(bins.count() >= 2).reindex(grid)
    data = make_data(fill_gaps(series, 96), 15)
    data.observed = series.notna().to_numpy()
    return data


def by_schedule(abs_errors, is_day, global_radii, target_day):
    """80%-квантиль того же горизонта отдельно для буднего дня и остальных часов.

    Период суток для цели известен заранее. При менее чем десяти фактах на
    калибровке в соответствующем слое сохраняем общий радиус этого горизонта.
    """
    radii, support = [], []
    for label in (False, True):
        local = np.where(is_day == label, abs_errors, np.nan)
        counts = np.isfinite(local).sum(axis=0)
        rank = np.clip(np.ceil(.8 * (counts + 1)).astype(int), 1, local.shape[0])
        q = np.sort(local, axis=0)[rank - 1, np.arange(len(counts))]
        support.append(counts >= 10)
        radii.append(np.where(counts >= 10, q, global_radii))
    return (np.where(target_day, radii[1], radii[0]),
            np.where(target_day, support[1], support[0]))


def band_metrics(y, lo, hi):
    # Интервальная оценка Винклера для уровня 80 %. Штраф за выход за границы — 2/0,2.
    penalty = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return dict(coverage=float(((lo <= y) & (y <= hi)).mean()),
                width=float((hi - lo).mean()), interval_score=float((hi - lo + 10 * penalty).mean()))


def score(truth, estimate, lo, hi, part, radius, specific):
    mask = np.isfinite(truth) & part
    if not mask.any():
        return None
    y, p = truth[mask], estimate[mask]
    err = p - y
    actual_present = y >= .5
    indicated = p >= .5
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err ** 2))),
                bias=float(err.mean()), pairs=int(len(y)), occupancy=float(actual_present.mean()),
                recall=float(indicated[actual_present].mean()) if actual_present.any() else None,
                false_alarm=float(indicated[~actual_present].mean()) if (~actual_present).any() else None,
                **band_metrics(y, lo[mask], hi[mask]),
                by_schedule=dict(**band_metrics(y, np.maximum(0, p - radius[mask]), p + radius[mask]),
                                 fallback=int((~specific[mask]).sum())))


def check(data):
    masks = [data.observed[:4 * WEEK]] + [data.observed[i * WEEK:(i + 1) * WEEK] for i in (4, 5, 6)]
    shares = [float(mask.mean()) for mask in masks]
    result = dict(shares=shares, test_steps=int(masks[-1].sum()))
    if min(shares) < MIN_SHARE:
        return dict(**result, skipped="coverage")
    work = (data.dow[-WEEK:] < 5) & (data.slot[-WEEK:] >= 32) & (data.slot[-WEEK:] < 72)
    result["day_steps"] = int(masks[-1][work].sum())
    if result["day_steps"] < MIN_SHARE * work.sum():
        return dict(**result, skipped="day")
    calibration, test = [issues(n * WEEK) for n in (5, 6)]
    origins = np.concatenate([calibration, test])
    targets = origins[:, None] + np.arange(1, H + 1)
    actual = data.facts(targets)
    split = len(calibration)
    reference = actual[split:]
    if np.min(np.isfinite(actual[:split]).sum(axis=0)) < 5:
        return dict(**result, skipped="calibration")
    model = AdaptiveBlend().fit(data.head(4 * WEEK))
    grid = np.arange(4 * WEEK - 1, origins[-1] + 1, 4)
    full = np.stack([m.predict_many(data, grid, H) for m in model.models], axis=-1)
    predictions = {"zero": np.zeros_like(actual)}
    for i, expert in enumerate(EXPERTS):
        predictions[expert.name] = full[np.searchsorted(grid, origins), :, i]
    predictions["adaptive"] = combine_history(data, origins, H, grid[:-1], grid, full)[0]
    idx = targets
    # Окно сравнения, а не утверждение о рабочем расписании университета.
    weekday = (data.dow[idx] < 5) & (data.slot[idx] >= 32) & (data.slot[idx] < 72)
    result["models"] = {}
    for name, values in predictions.items():
        intervals = HorizonIntervals(.8).fit(np.abs(values[:split] - actual[:split]))
        forecasts = values[split:]
        lo, hi = intervals.apply(forecasts)
        radius, specific = by_schedule(np.abs(values[:split] - actual[:split]), weekday[:split],
                                       intervals.q, weekday[split:])
        result["models"][name] = {
            "all": score(reference, forecasts, lo, hi, True, radius, specific),
            "day": score(reference, forecasts, lo, hi, weekday[split:], radius, specific),
        }
    return result


def run(path, out):
    frame, digest, duplicates, undated = load_offices(path)
    result = {"source": SOURCE, "csv_sha256": digest, "rows": len(frame), "timezone": TZ,
              "periods": [], "min_share": MIN_SHARE, "min_calibration_per_group": 10, "duplicate_rows_excluded": duplicates,
              "undated": undated}
    for start in starts():
        for room, field in ROOMS.items():
            data = office_series(frame[field], start)
            report = check(data)
            row = dict(room=room, start=start, test_start=str(data.index[-WEEK].date()),
                       end=str(data.index[-1].date()), **report)
            result["periods"].append(row)
            print(row["test_start"], room, row.get("skipped", "OK"),
                  [round(x, 2) for x in report["shares"]], flush=True)
    if not any("models" in r for r in result["periods"]):
        raise ValueError("Для проверки нет пригодных недель")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    valid = [r for r in result['periods'] if 'models' in r]
    print(out, digest, f"{len(valid)} / {len(result['periods'])}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="прочитать CSV из Zenodo в оперативную память")
    source.add_argument("--csv", type=Path, help="готовая полная таблица AAU за 2023 год")
    cli.add_argument("--out", type=Path, default=Path("data/reports/offices.json"))
    args = cli.parse_args()
    run(args.csv, args.out)
