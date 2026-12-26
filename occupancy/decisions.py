"""Выбор времени визита, ожидаемые пики и сверка прошлых прогнозов с фактом."""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import select

from .analytics import active_zones, current_counts
from .demo import OPEN_HOUR, CLOSE_HOUR
from .forecast.service import active_run, latest_forecast
from .models import Forecast, Setting
from .store import load_counts
from .timeutil import floor_to, to_local


def hours(session, settings):
    if settings.workspace == "demo":
        return {"start": OPEN_HOUR, "end": CLOSE_HOUR}
    item = session.get(Setting, "hours")
    return item.value if item else {"start": 0, "end": 24}


def open_period(moment, step, schedule, timezone):
    start = to_local(moment, timezone)
    last = to_local(moment + step - timedelta(seconds=1), timezone)
    return (start.date() == last.date() and schedule["start"] <= start.hour
            and last.hour < schedule["end"])


def candidates_for_visit(rows, zone, now, settings, schedule, group, minutes,
                         preference="quiet", earliest=None, latest=None):
    """Фиксированная длина визита. Начало каждого окна лежит в будущем."""
    freq, tz = settings.freq_minutes, settings.timezone
    step = timedelta(minutes=freq)
    steps = math.ceil(minutes / freq)
    result = []
    for i in range(len(rows) - steps + 1):
        block = rows[i:i + steps]
        start, end = block[0].ts, block[-1].ts + step
        if start < now or any(row.ts != start + j * step or row.created_at != block[0].created_at
                              for j, row in enumerate(block)):
            continue
        if any(not open_period(r.ts, step, schedule, tz) for r in block):
            continue
        local = to_local(start, tz)
        finish = to_local(end, tz)
        if earliest is not None and local.hour * 60 + local.minute < earliest:
            continue
        if latest is not None and (local.hour * 60 + local.minute + steps * freq > latest):
            continue
        peak = max(r.yhat for r in block)
        upper = max(r.hi for r in block)
        seats = max(0, zone.capacity - math.ceil(upper))
        expected = max(0, zone.capacity - math.ceil(peak))
        if expected < group:
            continue
        robust = seats >= group
        score = (upper / zone.capacity, peak / zone.capacity, start)
        if preference == "soon":
            score = (start, upper / zone.capacity, peak / zone.capacity)
        result.append(dict(
            key=(not robust, *score, zone.id), start=start, end=end,
            zone=zone.name, id=zone.id, capacity=zone.capacity,
            day="Сегодня" if local.date() == to_local(now, tz).date() else "Завтра",
            date=local.strftime("%d.%m"), begin=local.strftime("%H:%M"), finish=finish.strftime("%H:%M"),
            peak=round(peak, 1), upper=round(upper, 1), seats=seats, expected=expected, robust=robust,
            issued=to_local(block[0].created_at, tz).strftime("%d.%m %H:%M"),
        ))
    return result


def available_forecasts(session, settings, live, now, zone_id=None):
    """План визита и планирование пиков используют один критерий свежести."""
    zones = [z for z in active_zones(session) if zone_id is None or z.id == zone_id]
    fresh = current_counts(session, zones, live, now)
    paused = live.get("state") in {"error", "stopped"}
    run = active_run(session)
    available = []
    for zone in zones:
        if paused or not run or zone.id not in fresh:
            continue
        rows = latest_forecast(session, zone.id)
        if not rows or rows[0].run_id != run.id:
            continue
        age = (now - rows[0].created_at).total_seconds()
        if 0 <= age <= 120 * settings.forecast_refresh_minutes:
            available.append((zone, rows))
    return available, paused, len(zones)


def peak_for_zone(rows, zone, now, settings, schedule, threshold, upper):
    """Ищем пик в рабочие часы. Длина дана только для непрерывного окна вокруг него."""
    step = timedelta(minutes=settings.freq_minutes)
    tz = settings.timezone
    slots = [r for r in rows if r.ts >= now and open_period(r.ts, step, schedule, tz)]
    if not slots:
        return None

    def value(row):
        return row.hi if upper else row.yhat

    def high(row):
        return value(row) * 100 >= threshold * zone.capacity

    i = max(range(len(slots)), key=lambda pos: value(slots[pos]))
    peak = slots[i]
    left = right = i
    if high(peak):
        def continuous(a, b):
            return a.ts + step == b.ts and a.created_at == b.created_at and high(a) and high(b)
        while left and continuous(slots[left - 1], slots[left]):
            left -= 1
        while right + 1 < len(slots) and continuous(slots[right], slots[right + 1]):
            right += 1
    peak_local = to_local(peak.ts, tz)
    start, end = to_local(slots[left].ts, tz), to_local(slots[right].ts + step, tz)
    return dict(
        id=zone.id, zone=zone.name, capacity=zone.capacity, date=peak_local.strftime("%d.%m"),
        begin=peak_local.strftime("%H:%M"), peak=round(peak.yhat, 2), upper=round(peak.hi, 2),
        ratio=value(peak) / zone.capacity, high=high(peak),
        from_time=start.strftime("%d.%m %H:%M") if high(peak) else None,
        to_time=end.strftime("%d.%m %H:%M") if high(peak) else None,
        minutes=(right - left + 1) * settings.freq_minutes if high(peak) else 0,
        total_minutes=sum(map(high, slots)) * settings.freq_minutes,
        accounted_minutes=len(slots) * settings.freq_minutes,
        issued=to_local(peak.created_at, tz).strftime("%d.%m.%Y %H:%M"),
    )


def peaks(session, settings, live, now, *, threshold=85, upper=False):
    schedule = hours(session, settings)
    available, paused, requested = available_forecasts(session, settings, live, now)
    results = [peak_for_zone(rows, zone, now, settings, schedule, threshold, upper)
               for zone, rows in available]
    ranked = sorted((r for r in results if r), key=lambda r: -r["ratio"])
    return dict(hours=schedule, threshold=threshold, upper=upper, paused=paused,
                requested=requested, zones=ranked)


def visit(session, settings, live, now, *, group, minutes, preference, zone_id=None, earliest=None, latest=None):
    schedule = hours(session, settings)
    pool = []
    forecasts, paused, requested = available_forecasts(session, settings, live, now, zone_id)
    available = []
    for zone, rows in forecasts:
        available.append(zone.id)
        pool += candidates_for_visit(rows, zone, now, settings, schedule, group, minutes,
                                     preference, earliest, latest)
    selected = []
    for choice in sorted(pool, key=lambda x: x["key"]):
        if any(previous["id"] == choice["id"] and
               choice["start"] < previous["end"] and previous["start"] < choice["end"]
               for previous in selected):
            continue
        selected.append(choice)
        if len(selected) == 3:
            break
    return dict(hours=schedule, paused=paused, available=available, requested=requested,
                duration=math.ceil(minutes / settings.freq_minutes) * settings.freq_minutes, group=group,
                choices=[{k: v for k, v in row.items() if k not in ("key", "start", "end")} for row in selected])


def audit(session, zone, settings, now: datetime, horizon: int, days: int):
    """Только прогнозы, выпущенные до целевого интервала. Повторный расчёт его не перевешивает."""
    freq = settings.freq_minutes
    end = floor_to(now, freq)
    start = end - timedelta(days=days)
    counts = load_counts(session, zone.id, start=start, end=end)
    means = counts.resample(f"{freq}min").mean() if not counts.empty else {}
    rows = session.scalars(select(Forecast).where(
        Forecast.zone_id == zone.id, Forecast.horizon == horizon,
        Forecast.ts >= start, Forecast.ts < end, Forecast.created_at <= Forecast.ts,
    ).order_by(Forecast.ts, Forecast.created_at)).all()
    pairs, used = [], set()
    for r in rows:
        if r.ts in used:
            continue
        used.add(r.ts)
        observed = means.get(r.ts)
        if observed is None or not np.isfinite(observed):
            continue
        pairs.append(dict(
            at=to_local(r.ts, settings.timezone).strftime("%d.%m %H:%M"),
            issued=to_local(r.created_at, settings.timezone).strftime("%d.%m %H:%M"),
            prediction=r.yhat, lo=r.lo, hi=r.hi, fact=float(observed),
            error=r.yhat - float(observed), inside=bool(r.lo <= observed <= r.hi),
        ))
    errors = np.array([pair["error"] for pair in pairs])
    return dict(zone=zone.name, horizon=horizon, days=days, step=freq, rows=pairs, missing=len(used) - len(pairs),
                mae=float(np.abs(errors).mean()) if pairs else None,
                rmse=float(np.sqrt((errors ** 2).mean())) if pairs else None,
                coverage=sum(p["inside"] for p in pairs) / len(pairs) if pairs else None)
