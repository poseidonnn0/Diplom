"""Ретроспективная проверка выбора времени визита по сохранённым выпускам в полночь."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np

from .config import ROOT

REPORT = ROOT / "occupancy/web/static/gym.json"


def select_start(forecast, radii, length, first, last, cautious=True):
    """Порядок такой же, как в планировщике для одной зоны без ограничения по местам."""
    def score(i):
        peak = max(forecast[i:i + length])
        upper = max(forecast[j] + radii[j] for j in range(i, i + length))
        return (upper, peak, i) if cautious else (peak, i)

    return min(range(first, last - length + 1), key=score)


def assess(report, model="adaptive", minutes=60, start=8, end=22, period=None, cautious=True):
    if (not 0 <= start < end <= 24 or minutes < 15 or minutes % 15
            or minutes > (end - start) * 60):
        raise ValueError("Выберите интервал длиннее визита и длительность с шагом 15 минут")
    if model not in report["titles"]:
        raise ValueError("Выберите метод из эксперимента Campus Gym")
    weeks = report["windows"]
    if period is not None:
        if not 0 <= period < len(weeks):
            raise ValueError("Неизвестный период")
        weeks = [weeks[period]]
    first, last, length = start * 4, end * 4, minutes // 15
    methods = {"chosen": model, "naive": "seasonal_naive", "profile": "weekly_profile", "auto": None}
    days, excluded = [], []
    for w in weeks:
        for day, y in enumerate(w["actual"]):
            stamp = str(date.fromisoformat(w["test_start"]) + timedelta(days=day))
            if not np.isfinite(np.array(y[first:last], dtype=float)).all():
                excluded.append(stamp)
                continue
            # Сначала фиксируем выбор только по прогнозам. Факт нужен исключительно для проверки.
            starts = {"early": first, "late": last - length}
            for key, name in methods.items():
                stored = w["models"][name or w["selected"]]
                starts[key] = select_start(stored["traces"][day], stored["radii"], length, first, last, cautious)
            def peak(i):
                return max(y[i:i + length])
            oracle = min(range(first, last - length + 1), key=peak)
            starts["oracle"] = oracle
            values = {k: {"step": i, "peak": peak(i), "excess": peak(i) - peak(oracle)}
                      for k, i in starts.items()}
            days.append({"date": stamp, "auto": w["selected"], "values": values})
    stats = {}
    if days:
        for key in days[0]["values"]:
            err = [d["values"][key]["excess"] for d in days]
            delta = [d["values"][key]["peak"] - d["values"]["chosen"]["peak"] for d in days]
            stats[key] = dict(mean_peak=float(np.mean([d["values"][key]["peak"] for d in days])),
                              mean_excess=float(np.mean(err)), median_excess=float(np.median(err)),
                              optimal=err.count(0), chosen_better=sum(x > 0 for x in delta),
                              tied=delta.count(0), chosen_worse=sum(x < 0 for x in delta))
    return {"model": model, "start": start, "end": end, "minutes": minutes, "cautious": cautious,
            "days": days, "excluded": excluded, "stats": stats}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--model", default="adaptive")
    p.add_argument("--minutes", type=int, default=60)
    p.add_argument("--start", type=int, default=8)
    p.add_argument("--end", type=int, default=22)
    p.add_argument("--point", action="store_true", help="выбирать по точечному прогнозу")
    args = p.parse_args()
    result = assess(json.loads(args.report.read_text(encoding="utf-8")), args.model, args.minutes,
                    args.start, args.end, cautious=not args.point)
    print(f"Проверено дней {len(result['days'])}, исключено {len(result['excluded'])}")
    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))
