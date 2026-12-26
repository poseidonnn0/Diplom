"""Замер и краткий итог сеанса. Весь буфер существует только в оперативной памяти."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


@dataclass(frozen=True)
class Reading:
    stream: str
    label: str
    measured: int
    value: int
    capacity: Optional[int]
    time_basis: str
    kind: str = "counter"
    tz: str = "Europe/Paris"
    observations: int = 1
    method: str = "operator"
    quality: str = "ok"


def iso_utc(stamp: int) -> str:
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat()


MAX_ROWS = 720


class MemorySeries:
    """Убираем повторные публикации. Нет кадра или пропуск в API — нет замера."""

    def __init__(self):
        self.rows = deque(maxlen=MAX_ROWS)
        self.last = {}
        self._totals = {}  # только суммы и границы по фиксированному набору зон
        self.total = 0
        self.skipped = 0

    def add(self, rows, received):
        rows = tuple(rows)
        if not rows:
            raise ValueError("Нет пригодных наблюдений")
        # При ошибке в последней зоне отклоняем ответ целиком.
        for row in rows:
            if isinstance(row.value, bool) or not isinstance(row.value, int) or row.value < 0:
                raise ValueError("Некорректное число людей")
            if row.measured > received + 60:
                raise ValueError("Метка позже времени получения")
        inserted = 0
        for row in rows:
            if self.last.get(row.stream, -1) >= row.measured:
                self.skipped += 1
                continue
            self.rows.append((row, received))
            self.last[row.stream] = row.measured
            inserted += 1
            self.total += 1
            t = self._totals.setdefault(row.stream, dict(
                zone=row.label, method=row.method, time_basis=row.time_basis, first=row.measured,
                n=0, sum=0, low=row.value, high=row.value, flagged=0,
            ))
            t["n"] += 1
            t["sum"] += row.value
            t["low"] = min(t["low"], row.value)
            t["high"] = max(t["high"], row.value)
            t["flagged"] += int(row.quality != "ok")
        return inserted

    def statistics(self):
        """Сводка всего теста. Вытеснение старых точек графика её не меняет."""
        return [dict(zone=t["zone"], method=t["method"], time_basis=t["time_basis"],
                     first_utc=iso_utc(t["first"]), last_utc=iso_utc(self.last[key]),
                     n=t["n"], min=t["low"], max=t["high"], mean=round(t["sum"] / t["n"], 4),
                     flagged=t["flagged"]) for key, t in self._totals.items()]

    def summary(self):
        parts = {}
        for reading, received in self.rows:
            line = parts.setdefault(reading.stream, dict(
                label=reading.label, capacity=reading.capacity, kind=reading.kind, method=reading.method,
                time_basis=reading.time_basis, values=[], last_received=received,
            ))
            line["values"].append([reading.measured, reading.value, reading.quality])
            line["last_received"] = received
        return list(parts.values())
