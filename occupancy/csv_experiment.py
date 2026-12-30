"""Разовый прогноз по пользовательскому CSV. Запрос не меняет рабочую БД и модели."""
from __future__ import annotations

import csv
from datetime import date
from hashlib import sha256
from io import StringIO
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .forecast.dataset import fill_gaps, make_data
from .forecast.evaluate import backtest
from .forecast.models import candidates, model_titles
from .forecast.service import QUICK_MODELS

LIMIT = 8 * 1024 * 1024
MAX_ROWS = 150_000
SPD = 96
GYM_DIGEST = "490412204d0d90c58036788adaaba1a16968dfab525fad3fefe78a18bc998ff4"


def parse_rows(blob, timezone):
    if not blob or len(blob) > LIMIT:
        raise ValueError("Выберите непустой CSV до 8 МБ")
    try:
        text = blob.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Сохраните CSV в UTF-8") from exc
    if "\0" in text:
        raise ValueError("Нужен текстовый CSV в UTF-8")
    digest = sha256(blob).hexdigest()
    if digest == GYM_DIGEST:
        timezone = "America/Los_Angeles"
    first = text.partition("\n")[0]
    delim = ";" if first.count(";") > first.count(",") else ","
    reader = csv.reader(StringIO(text), delimiter=delim, strict=True)
    try:
        header = [s.strip().lower() for s in next(reader)]
        if len(set(header)) != len(header) or len(header) > 40:
            raise ValueError("Проверьте заголовки. Допустимы до 40 разных столбцов")
        def field(*keys):
            return next((header.index(name) for name in keys if name in header), None)
        t, y = field("время", "ts", "time", "date", "timestamp"), field("людей", "count", "number_people")
        zone, origin = field("зона", "zone"), field("источник", "source")
        if t is None or y is None:
            raise ValueError("Нужны столбцы «Время» и «Людей» или ts и count")
        values = []
        for row in reader:
            if not row or not any(row):
                continue
            if len(row) != len(header):
                raise ValueError("В строке CSV число полей отличается от заголовка")
            if len(values) >= MAX_ROWS:
                raise ValueError("Слишком много строк. Оставьте до 150 000 измерений")
            name = row[zone].strip() if zone is not None else "Одна зона"
            if not name or len(name) > 80 or len(row[t]) > 42 or len(row[y]) > 24:
                raise ValueError("Проверьте названия зон, дату и число людей")
            source = row[origin].strip().lower() if origin is not None else ""
            values.append((name, row[t].strip(), row[y].strip().replace(",", "."), source))
    except (csv.Error, StopIteration) as exc:
        raise ValueError("Проверьте формат и разделители CSV") from exc
    if not values:
        raise ValueError("В CSV нет измерений")
    df = pd.DataFrame(values, columns=["zone", "time", "count", "source"])
    if df.zone.nunique() > 50:
        raise ValueError("В одном CSV допускается до 50 зон")
    parsed = pd.to_numeric(df["count"], errors="coerce")
    if ((df["count"] != "") & ~parsed.between(0, 1000000)).any():
        raise ValueError("Число людей должно быть неотрицательным числом. Пропуск оставляйте пустым")
    df["count"] = parsed
    aware = df.time.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$")
    if aware.any() and not aware.all():
        raise ValueError("Время укажите единообразно, с часовым поясом во всех строках или без него")
    ts = pd.to_datetime(df.time, format="ISO8601", utc=bool(aware.all()), errors="coerce")
    if not aware.all():
        ts = ts.dt.tz_localize(ZoneInfo(timezone), ambiguous="NaT", nonexistent="NaT")
    if ts.isna().any() or not ts.dt.year.between(1900, 2100).all():
        raise ValueError("Проверьте дату и время. Пример допустимого формата 2025-04-21 12:15:00")
    df["time"] = ts.dt.tz_convert(timezone)
    return df, timezone, digest


def inspect_csv(blob, timezone):
    df, tz, digest = parse_rows(blob, timezone)
    dates = df.time.dt.strftime("%Y-%m-%d")
    return dict(zones=list(df.zone.unique()), rows=len(df), timezone=tz,
                first=dates.min(), last=dates.max(), campus=digest == GYM_DIGEST)


def build_series(df, zone, end, integer_minutes=False):
    names = df.zone.unique()
    if not 0 <= zone < len(names):
        raise ValueError("Выберите зону из загруженного файла")
    frame = df.loc[df.zone == names[zone]].dropna(subset=["count"]).sort_values("time")
    if end:
        frame = frame[frame.time.dt.date <= end]
    if frame.empty:
        raise ValueError("Нет замеров выбранной зоны за этот период")
    last = frame.time.iloc[-1]
    right = last.tz_convert("UTC").floor("15min") + pd.Timedelta(minutes=15)
    left = right - pd.Timedelta(days=49)
    window = frame.loc[frame.time >= left]
    times = window.time.dt.tz_convert("UTC").dt.floor("min")
    source = set(window.source)
    counts = window.groupby(times)["count"].median()
    if integer_minutes:
        counts = counts.round()
    slots = counts.resample("15min").mean().tz_convert(last.tz)
    n_days = min(len(slots) // SPD, 49)
    if n_days < 28:
        raise ValueError("Нужно не менее 28 суток на сетке 15 минут. Короткий тест не подходит")
    slots = slots.iloc[-n_days * SPD:]
    if slots.index[0].utcoffset() != (slots.index[-1] + pd.Timedelta(days=1)).utcoffset():
        raise ValueError("Выберите период без смены часового пояса или передайте даты в UTC и установите OCC_TIMEZONE=UTC")
    block = min(7, n_days // 7) * SPD
    split = len(slots) - 3 * block
    groups = [slots.iloc[:split]] + [slots.iloc[i:i + block] for i in range(split, len(slots), block)]
    shares = [float(s.notna().mean()) for s in groups]
    if min(shares) < .6 or slots.iloc[-SPD:].notna().mean() < .6:
        raise ValueError("Много пропусков. Нужно от 60 % наблюдений на каждом этапе и в последние сутки")
    data = make_data(fill_gaps(slots, SPD), 15)
    data.observed = slots.notna().to_numpy()
    return data, block, shares, str(names[zone]), source


def calculate(blob: bytes, timezone: str, zone: int = 0, end: date | None = None, quick: bool = True,
              compare: bool = False):
    df, tz, digest = parse_rows(blob, timezone)
    data, block, shares, name, sources = build_series(df, zone, end, digest == GYM_DIGEST)
    stats = {}
    best = None
    from .forecast.comparison import comparison_models
    registry = comparison_models() if compare else candidates(include_neural=False)
    for key, factory in registry.items():
        if not compare and quick and key not in QUICK_MODELS:
            continue
        model = factory()
        test = backtest(model, data, horizon=SPD, test_steps=block)
        stats[key] = dict(title=model_titles()[key], **test.metrics)
        if best is None or test.metrics["selection_mae"] < stats[best[0]]["selection_mae"]:
            best = (key, model, test.intervals)
    key, model, intervals = best
    # Продолжаем именно проверенную модель. Входы на момент выдачи известны.
    future = model.predict(data, len(data) - 1, SPD)
    lo, hi = intervals.apply(future)
    start = data.index[-1] + pd.Timedelta(minutes=15)
    axis = pd.date_range(start, periods=SPD, freq="15min")
    columns = [arr.round(3).tolist() for arr in (future, lo, hi)]
    provenance = "Пользовательский CSV — происхождение не проверено"
    if "demo" in sources:
        provenance = "В файле есть имитация"
    if "sample" in sources:
        provenance = "В файле есть тестовый ролик"
    if digest == GYM_DIGEST:
        provenance = "Campus Gym — nsrose7224, Kaggle, ODbL"
    return dict(zone=name, timezone=tz, source=provenance, checksum=digest,
                start=data.index[0].isoformat(), issued=start.isoformat(),
                days=len(data) // SPD, block_days=block // SPD, shares=shares,
                selected=key, models=stats, time=axis.strftime("%Y-%m-%d %H:%M").tolist(),
                forecast=columns[0], lo=columns[1], hi=columns[2])
