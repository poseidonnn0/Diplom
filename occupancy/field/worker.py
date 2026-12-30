"""Один явный тест на процесс. Ничего не включается при импорте или старте сервиса."""
from __future__ import annotations

from dataclasses import asdict
import threading
import time

import requests

from .counters import COUNTERS
from .frames import VideoInput, encode, open_video, read_clip
from .storage import MAX_ROWS, MemorySeries, Reading, iso_utc


def friendly_error(exc):
    if isinstance(exc, requests.HTTPError):
        return f"Источник вернул HTTP {exc.response.status_code}"
    if isinstance(exc, requests.RequestException):
        return "Не удалось связаться с поставщиком данных"
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "Для видео запустите setup.cmd full"
    if type(exc) is ValueError and str(exc) and str(exc)[0].isupper() and "://" not in str(exc):
        return str(exc)[:155]
    return "Источник недоступен. Проверьте сеть и установку видеоаналитики"


def readings_for_points(zones, points, stamp, kind):
    counts = [0] * len(zones)
    for p in points:
        for i, z in enumerate(zones):
            if z.contains(p["x"], p["y"]):
                counts[i] += 1
                break
    return [Reading(str(z.id), z.name, stamp, value, z.capacity,
                    {"snapshot": "operator_time", "stream": "reception_time"}.get(kind, "processing_time"),
                    kind=kind, method="YOLO", tz="UTC") for z, value in zip(zones, counts)]


class Trials:
    def __init__(self, settings, counters=COUNTERS):
        self.video = VideoInput(settings)
        self.counters = {c.code: c for c in counters}
        self._lock = threading.RLock()
        self._thread = None
        self._halt = threading.Event()
        self._state = "off"
        self._error = None
        self._code = None
        self._start = self._end = self._period = self._attempts = 0
        self._data = MemorySeries()
        self._preview = None
        self._last_request = {}
        self._report = None

    def options(self):
        items = [dict(code=v.code, title=v.title, kind=v.kind, seconds=v.period, by=v.attribution,
                      page=v.page) for v in self.video.options.values()]
        items += [dict(code=c.code, title=c.title, kind="counter", seconds=c.period,
                       by=c.attribution, page=c.url) for c in self.counters.values()]
        return items

    def _summary(self):
        if self._report is None:
            return None
        return dict(self._report, attempts=self._attempts, readings=self._data.total,
                    rows_in_buffer=len(self._data.rows), skipped_readings=self._data.skipped,
                    statistics=self._data.statistics())

    def info(self, include_frame=False):
        with self._lock:
            running = bool(self._thread and self._thread.is_alive())
            return dict(running=running, state=self._state, code=self._code, error=self._error,
                        rows=len(self._data.rows), limit=MAX_ROWS, attempts=self._attempts, seconds=self._period,
                        minutes=(self._end - self._start) // 60, started=self._start,
                        remaining=max(0, self._end - int(time.time())) if running else 0,
                        report=self._summary(), series=self._data.summary(), frame=self._preview if include_frame else None)

    def start(self, code, minutes, seconds, zones, threshold=None):
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Сначала завершите текущую проверку")
            ch = self.counters.get(code) or self.video.options.get(code)
            if not ch or not 1 <= minutes <= 60 or not 1 <= seconds <= 900:
                raise ValueError("Выберите источник, интервал и длительность до 60 минут")
            if code not in self.counters and not zones:
                raise ValueError("Нужна хотя бы одна зона")
            if code in self.counters:
                wait = int(self._last_request.get(code, 0) + ch.period - time.time())
                if wait > 0:
                    raise ValueError(f"Данные обновятся через {wait + 1} с. Попробуйте позже")
            self._data = MemorySeries()
            self._halt = threading.Event()
            self._preview = None
            self._code = code
            self._start = int(time.time())
            self._end = self._start + minutes * 60
            self._period = max(seconds, ch.period)
            self._threshold = threshold
            video = code not in self.counters
            # Не сохраняем URL частной камеры, пароль, адрес файла, кадры и траектории.
            self._report = dict(
                version=1, source=code, title=ch.title, attribution=ch.attribution,
                page=ch.page if video else ch.url, kind=ch.kind, started_utc=iso_utc(self._start),
                ended_utc=None, end_reason=None, minutes_requested=minutes, interval_seconds=self._period,
                with_new_data=0, without_new_data=0, failed=0, interrupted=0,
                layout=dict(threshold=threshold if threshold is not None else self.video.settings.confidence,
                            anchor=self.video.settings.anchor, zones=[asdict(z) for z in zones]) if video else None,
            )
            self._state = "starting"
            self._error = None
            self._attempts = 0
            self._thread = threading.Thread(target=self._loop, args=(ch, tuple(zones)), name="test-input", daemon=True)
            self._thread.start()
            return self.info()

    def stop(self):
        with self._lock:
            self._halt.set()
            if self._thread and self._thread.is_alive():
                self._state = "stopping"
            self._preview = None
        return self.info()

    def clear(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Дождитесь остановки теста")
            self._state, self._error, self._code = "off", None, None
            self._start = self._end = self._period = self._attempts = 0
            self._preview = None
            self._data = MemorySeries()
            self._report = None
            self.video.clear()
            return self.info()

    def close(self):
        self.stop()
        if self._thread:
            self._thread.join(2)

    def _loop(self, ch, zones):
        cap = None
        failures = 0
        reason = "timeout"
        duration = None
        deadline = time.monotonic() + (self._end - self._start)
        try:
            while not self._halt.is_set() and time.monotonic() < deadline and time.time() < self._end:
                if duration is not None and self._attempts * self._period >= duration:
                    reason = "end_of_clip"
                    break
                began = time.monotonic()
                now = int(time.time())
                preview = None
                with self._lock:
                    self._attempts += 1
                    self._last_request[ch.code] = time.time()
                try:
                    if ch.code in self.counters:
                        rows = ch.fetch(now)
                    else:
                        fraction = None
                        if ch.kind in ("snapshot", "stream"):
                            frame, stamp = self.video.get_snapshot(ch)
                        else:
                            if cap is None:
                                cap = open_video(ch)
                            if self._halt.is_set():
                                break
                            if ch.kind == "clip":
                                import cv2
                                duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS))
                                elapsed = (self._attempts - 1) * self._period
                                if duration <= 0:
                                    raise ValueError("Не удалось определить длительность ролика")
                                fraction = elapsed / duration
                            frame = read_clip(cap, fraction)
                            stamp = int(time.time())
                        if self._halt.is_set():
                            break
                        points = self.video.detect(frame, self._threshold)
                        preview = encode(frame, points, stamp, fraction)
                        rows = readings_for_points(zones, points, stamp, ch.kind)
                    with self._lock:
                        if self._halt.is_set() or time.monotonic() >= deadline or time.time() >= self._end:
                            break
                        n = self._data.add(rows, int(time.time()))
                        self._report["with_new_data" if n else "without_new_data"] += 1
                        self._preview = preview
                        self._error = None
                        self._state = "running"
                        failures = 0
                except Exception as exc:
                    failures += 1
                    with self._lock:
                        if self._halt.is_set():
                            break
                        self._report["failed"] += 1
                        self._error = friendly_error(exc)
                        self._state = "retry"
                        self._preview = None
                    if failures >= 3 or ch.kind == "clip":
                        reason = "unavailable"
                        break
                pause = min(deadline - time.monotonic(), self._end - time.time(),
                            self._period * (2 ** max(0, failures - 1)) - (time.monotonic() - began))
                self._halt.wait(max(0., pause))
        finally:
            if cap is not None:
                cap.release()
            self.video.clear()
            with self._lock:
                r = self._report
                r["ended_utc"] = iso_utc(int(time.time()))
                r["end_reason"] = "stopped" if self._halt.is_set() else reason
                r["interrupted"] = self._attempts - r["with_new_data"] - r["without_new_data"] - r["failed"]
                self._state = "error" if self._error and not self._halt.is_set() else "finished"
                self._preview = None
