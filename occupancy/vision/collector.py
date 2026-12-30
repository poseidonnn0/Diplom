"""Сбор подсчётов: кадр -> люди -> числа по зонам -> одна запись в минуту на зону."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import delete, select

from ..config import Settings
from ..db import session_scope
from ..demo import live_count
from ..models import Observation, Setting, Zone
from ..store import check_collector_source
from ..timeutil import floor_minute, utcnow
from .zones import ZoneRect, count_by_zone

log = logging.getLogger("occupancy.collector")

Row = Tuple[datetime, int, int, int]  # минута, зона, число людей, сколько кадров усреднено


class MinuteAggregator:
    """Копит измерения внутри минуты и отдаёт медиану, когда минута закончилась.

    Медиана гасит одиночные ошибки детектора: пропущенного на одном кадре человека
    или случайное ложное срабатывание.
    """

    def __init__(self) -> None:
        self._minute: Optional[datetime] = None
        self._samples: Dict[int, List[int]] = {}

    def add(self, ts: datetime, counts: Dict[int, int]) -> List[Row]:
        minute = floor_minute(ts)
        finished: List[Row] = []
        if self._minute is not None and minute != self._minute:
            finished = self.flush()
        self._minute = minute
        for zone_id, count in counts.items():
            self._samples.setdefault(zone_id, []).append(int(count))
        return finished

    def flush(self) -> List[Row]:
        if self._minute is None:
            return []
        rows = [
            (self._minute, zone_id, int(round(median(values))), len(values))
            for zone_id, values in self._samples.items()
            if values
        ]
        self._minute = None
        self._samples = {}
        return rows


def save_observations(rows: List[Row], source: str, days: Optional[int] = None) -> None:
    """Записать минутные значения. Повторная запись той же минуты обновляет строку."""
    if not rows:
        return
    with session_scope() as session:
        if days:
            cutoff = max(r[0] for r in rows) - timedelta(days=days)
            session.execute(delete(Observation).where(Observation.source == source, Observation.ts < cutoff))
        for ts, zone_id, count, samples in rows:
            existing = session.scalar(
                select(Observation).where(Observation.zone_id == zone_id, Observation.ts == ts)
            )
            if existing is None:
                session.add(Observation(zone_id=zone_id, ts=ts, count=count, samples=samples, source=source))
            elif existing.source == source:
                existing.count, existing.samples = count, samples
            else:
                raise ValueError("У этой зоны уже есть наблюдение другого источника")


def load_zones() -> List[ZoneRect]:
    with session_scope() as session:
        rows = session.scalars(select(Zone).where(Zone.active.is_(True)).order_by(Zone.position, Zone.id)).all()
        return [ZoneRect.from_row(row) for row in rows]


class BaseCollector(threading.Thread):
    """Общий цикл: раз в sample_seconds получить подсчёт и передать его в агрегатор."""

    source_name = "video"
    zones_ttl = 5.0  # как часто перечитывать зоны из базы, секунды

    def __init__(self, settings: Settings):
        super().__init__(daemon=True, name="collector")
        self.settings = settings
        self.state = "starting"
        self.error: Optional[str] = None
        self.last_counts: Dict[int, int] = {}
        self.last_update: Optional[datetime] = None
        self.last_jpeg: Optional[bytes] = None
        self.frame_id = 0
        self._halt = threading.Event()
        self._aggregator = MinuteAggregator()
        self._zones: List[ZoneRect] = []
        self._zones_loaded: Optional[datetime] = None
        self._record = settings.record_counts or (
            ":memory:" in settings.database_url and settings.workspace in ("demo", "sample")
        )

    # --- переопределяется в наследниках ---
    def prepare(self) -> None:
        """Тяжёлая инициализация (загрузка нейросети), выполняется уже в рабочем потоке."""

    def sample(self, now: datetime) -> Optional[Dict[int, int]]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    # --- общая часть ---
    def zones(self, now: datetime) -> List[ZoneRect]:
        if self._zones_loaded is None or (now - self._zones_loaded).total_seconds() > self.zones_ttl:
            self._zones = load_zones()
            self._zones_loaded = now
        return self._zones

    def stop(self) -> None:
        self._halt.set()

    def info(self) -> dict:
        return {
            "mode": self.source_name,
            "state": self.state,
            "error": self.error,
            "last_update": self.last_update,
            "counts": dict(self.last_counts),
        }

    def run(self) -> None:
        try:
            self.prepare()
        except Exception as exc:
            log.exception("Сборщик не запустился")
            self.state, self.error = "error", str(exc)
            return
        while not self._halt.is_set():
            now = utcnow()
            try:
                counts = self.sample(now)
            except Exception as exc:  # одна неудача не должна останавливать сбор
                log.exception("Ошибка при обработке кадра")
                self.state, self.error = "error", str(exc)
                counts = None
            if self._halt.is_set():
                break
            if counts is not None:
                self.state, self.error = "running", None
                self.last_counts, self.last_update = counts, now
                if self._record:
                    save_observations(self._aggregator.add(now, counts), self.source_name,
                                      max(1, min(90, self.settings.retention_days)))
            self._halt.wait(self.settings.sample_seconds)
        if self._record:
            save_observations(self._aggregator.flush(), self.source_name, max(1, min(90, self.settings.retention_days)))
        self.close()
        self.state = "stopped"


class DemoCollector(BaseCollector):
    """Имитация камеры: числа берутся из типового профиля дня с шумом."""

    source_name = "demo"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self._rng = np.random.default_rng()

    def sample(self, now: datetime) -> Dict[int, int]:
        zones = self.zones(now)
        return {
            zone.id: live_count(zone, index, now, self.settings.timezone, self._rng)
            for index, zone in enumerate(zones)
        }


class VideoCollector(BaseCollector):
    """Реальный источник: файл, USB-камера или сетевой поток плюс детектор YOLO."""

    source_name = "video"

    def __init__(self, settings: Settings, url: str):
        super().__init__(settings)
        self.url = url
        self.frame_size = (0, 0)
        self._grabber = None
        self._detector = None
        self._seen_frame = -1
        self.latest_preview = None

    def prepare(self) -> None:  # pragma: no cover - требует OpenCV и весов нейросети
        from .detector import PersonDetector
        from .sources import FrameGrabber

        # Сохраняем в текущем кадре всех кандидатов. Редактор применит порог
        # заново к тем же точкам, без перемотки и повторного открытия камеры.
        self._detector = PersonDetector(self.settings.weights, .05)
        self._grabber = FrameGrabber(self.url, loop=self.settings.video_loop)
        self._grabber.start()

    def sample(self, now: datetime) -> Optional[Dict[int, int]]:  # pragma: no cover
        frame, frame_id = self._grabber.latest()
        if frame is None or frame_id == self._seen_frame:
            if self._grabber.error:
                self.state, self.error = "error", self._grabber.error
            return None
        self._seen_frame = frame_id
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        zones = self.zones(now)
        candidates = self._detector.detect(frame)
        detections = [d for d in candidates if d.confidence > self.settings.confidence]
        counts = count_by_zone(detections, zones, width, height, self.settings.anchor)
        from ..field.frames import encode
        from .zones import anchor_point
        points = [{"x": x / width, "y": y / height, "score": d.confidence,
                   "rect": [d.x1 / width, d.y1 / height, d.x2 / width, d.y2 / height]}
                  for d in candidates for x, y in (anchor_point(d, self.settings.anchor),)]
        self.latest_preview = encode(frame, points, int(now.replace(tzinfo=timezone.utc).timestamp()))
        self.last_jpeg = self._annotate(frame, detections)
        self.frame_id += 1
        return counts

    def _annotate(self, frame, detections) -> Optional[bytes]:  # pragma: no cover
        import cv2

        from .zones import anchor_point

        # Рамки людей рисуются на кадре, а границы и названия зон накладывает браузер:
        # так они сразу отражают правки в редакторе и не зависят от шрифтов OpenCV.
        canvas = frame.copy()
        for det in detections:
            p1, p2 = (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2))
            cv2.rectangle(canvas, p1, p2, (36, 178, 255), 2)
            ax, ay = anchor_point(det, self.settings.anchor)
            cv2.circle(canvas, (int(ax), int(ay)), 5, (36, 178, 255), -1)
        ok, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes() if ok else None

    def close(self) -> None:  # pragma: no cover
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber.join(1)
        self.latest_preview = self.last_jpeg = None

    def info(self) -> dict:
        data = super().info()
        data.update({"url": self.url, "frame_size": list(self.frame_size), "has_video": self.last_jpeg is not None})
        return data


class CollectorManager:
    """Запускает и перезапускает сборщик. Выбор в админке действует только на этот запуск."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.collector: Optional[BaseCollector] = None
        self._lock = threading.Lock()
        self.startup_mode: Optional[str] = None
        self.startup_url: Optional[str] = None

    def config(self) -> dict:
        if self.startup_url is not None:
            return {"mode": self.startup_mode or self.settings.source, "url": self.startup_url}
        return {"mode": self.startup_mode or self.settings.source, "url": self.settings.video_url}

    def set_config(self, mode: str, url: Optional[str]) -> dict:
        if mode not in ("off", "demo", "video"):
            raise ValueError("Режим должен быть off, demo или video")
        if self.settings.workspace == "demo" and mode == "video":
            raise ValueError("Камеру можно проверить в разделе «Сбор данных»")
        if self.settings.workspace == "sample":
            if mode == "demo":
                raise ValueError("Имитация запускается отдельно")
            url = "data/samples/test_video.mp4"
        if mode == "video" and url and url.strip() != self.settings.video_url.strip():
            raise ValueError("Задайте адрес камеры в OCC_VIDEO_URL и перезапустите рабочий режим")
        self.validate(mode, (url or "").strip() or self.settings.video_url)
        # Адрес может содержать секрет. Сеанс не возобновляется на следующем запуске.
        self.startup_mode = mode
        self.startup_url = (url or "").strip() or self.settings.video_url
        self.restart()
        return self.config()

    def validate(self, mode: str, url: str) -> None:
        """Не смешивать записи двух разных камер в одном обучающем ряду."""
        check_collector_source(mode)
        if self.settings.workspace != "local" or mode != "video":
            return
        from hashlib import sha256
        from .sources import describe_source

        if self.settings.record_counts and describe_source(url) == "file":
            raise ValueError("Для ролика выключите запись в базу. Файл не является прямым эфиром")
        stamp = sha256(url.strip().encode("utf-8")).hexdigest()
        with session_scope() as session:
            key = "video_source"
            previous = session.get(Setting, key)
            recorded = session.scalar(select(Observation.id).join(Zone).where(
                Zone.active.is_(True), Observation.source == "video").limit(1))
            if recorded is not None and (previous is None or previous.value.get("id") != stamp):
                raise ValueError("Нельзя подтвердить совпадение камер. Для нового адреса выберите отдельную базу.")
            if self.settings.record_counts and recorded is None:
                session.merge(Setting(key=key, value={"id": stamp}))

    def start(self) -> None:
        with self._lock:
            if self.collector is not None and self.collector.is_alive():
                return
            config = self.config()
            self.validate(config["mode"], config["url"])
            if config["mode"] == "demo":
                self.collector = DemoCollector(self.settings)
            elif config["mode"] == "video":
                self.collector = VideoCollector(self.settings, config["url"])
            else:
                self.collector = None
                return
            self.collector.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            collector, self.collector = self.collector, None
        if collector is not None:
            collector.stop()
            collector.join(timeout)

    def restart(self) -> None:
        self.stop()
        self.start()

    def info(self) -> dict:
        config = self.config()
        collector = self.collector
        if collector is None:
            return {"mode": config["mode"], "url": config["url"], "state": "stopped", "error": None,
                    "last_update": None, "counts": {}}
        data = collector.info()
        data.setdefault("url", config["url"])
        return data
