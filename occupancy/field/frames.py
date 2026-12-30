"""Однокадровый доступ к разрешённым источникам. Ни кадры, ни адреса не пишутся в БД."""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock

import numpy as np
import requests

from ..config import ROOT
from ..vision.zones import anchor_point
from .counters import HEADERS

INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
NPS = "https://www.nps.gov/webcams-glac/"
SAMPLE = ROOT / "data/samples/test_video.mp4"


@dataclass(frozen=True)
class Video:
    code: str
    title: str
    url: str
    kind: str
    period: int
    attribution: str
    page: str


INTEL_BY = "Intel IoT DevKit — CC BY 4.0"
INTEL_PAGE = "https://github.com/intel-iot-devkit/sample-videos"
NPS_BY = "National Park Service — Glacier National Park"
NPS_PAGE = "https://www.nps.gov/glac/learn/photosmultimedia/webcams.htm"
VIDEOS = [
    Video("sample", "Улица (ролик из проекта)", str(SAMPLE), "clip", 3, "Локальный ролик проекта", ""),
    # Публичный HLS-плеер университета. Один запрос кадра открывает и сразу закрывает поток.
    Video("mtu-sdc", "Спортзал SDC (прямой эфир)",
          "https://streamingwebcams.mtu.edu:1935/rtplive/camera004.stream/playlist.m3u8",
          "stream", 60, "Michigan Technological University — Student Development Complex",
          "https://www.mtu.edu/webcams/sdc/index.html"),
    Video("intel-aisle", "Проход магазина", INTEL + "store-aisle-detection.mp4", "clip", 5, INTEL_BY, INTEL_PAGE),
    Video("intel-people", "Люди в кадре", INTEL + "people-detection.mp4", "clip", 5, INTEL_BY, INTEL_PAGE),
    Video("apgar-plaza", "Вход в центр Apgar", NPS + "ApgarVisitorCenter.jpg", "snapshot", 120, NPS_BY, NPS_PAGE),
    Video("apgar-village", "Площадь Apgar Village", NPS + "ApgarVillage.jpg", "snapshot", 120, NPS_BY, NPS_PAGE),
]


def video_options(settings):
    options = {v.code: v for v in VIDEOS}
    url = settings.video_url.strip()
    if settings.workspace == 'local' and url and url not in (str(SAMPLE), "data/samples/test_video.mp4"):
        options["configured"] = Video("configured", "Свой источник из .env", url, "configured", 5,
                                      "Только при явном выборе", "")
    return options


def encode(frame, points, stamp, fraction=None):
    import cv2

    h, w = frame.shape[:2]
    if w > 1100:
        frame = cv2.resize(frame, (1100, round(1100 * h / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("Не удалось подготовить кадр")
    return {"image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
            "width": w, "height": h, "points": points, "measured": stamp, "fraction": fraction}


def snapshot(url, now):
    import cv2

    with requests.get(url, headers=HEADERS, timeout=(5, 8), stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        if response.headers.get("Content-Type", "").split(";")[0] != "image/jpeg":
            raise ValueError("Ожидался кадр JPEG")
        when = parsedate_to_datetime(response.headers["Last-Modified"])
        stamp = int(when.timestamp())
        if not -60 <= now - stamp <= 600:
            raise ValueError("Камера прислала старый кадр")
        blob = bytearray()
        for block in response.iter_content(64 * 1024):
            blob.extend(block)
            if len(blob) > 4_000_000:
                raise ValueError("Слишком большой кадр")
        image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Не удалось прочитать кадр")
        return image, stamp


def read_clip(cap, fraction=None):
    import cv2

    if fraction is not None:
        length = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, int((length - 1) * fraction)) and fraction > 0:
            raise ValueError("Перемотка недоступна")
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError("Нет кадра. Проверьте доступность видео")
    return frame


def open_video(video):
    from ..vision.sources import open_capture
    cap = open_capture(video.url, open_timeout_ms=25000) if video.kind == "stream" else open_capture(video.url)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Нет доступа к источнику. Попробуйте локальный ролик")
    return cap


class VideoInput:
    def __init__(self, settings):
        self.settings = settings
        self.options = video_options(settings)
        self._detector = None
        self._lock = Lock()
        self._snapshot = None
        self._request_times = {}

    def get_snapshot(self, v):
        with self._lock:
            now = int(time.time())
            if now - self._request_times.get(v.code, 0) < v.period:
                if self._snapshot and self._snapshot[0] == v.code:
                    return self._snapshot[1:]
                remain = v.period - (now - self._request_times[v.code])
                raise ValueError(f"До нового кадра осталось {remain} с")
            self._request_times[v.code] = now
            if v.kind == "stream":
                cap = open_video(v)
                try:
                    frame = read_clip(cap)
                    stamp = int(time.time())
                finally:
                    cap.release()
                if (self._snapshot and self._snapshot[0] == v.code
                        and np.array_equal(self._snapshot[1], frame)):
                    raise ValueError("Получен тот же кадр. Повтор в замеры не включён")
            else:
                frame, stamp = snapshot(v.url, now)
            self._snapshot = (v.code, frame, stamp)
            return frame, stamp

    def clear(self):
        with self._lock:
            self._snapshot = None
            self._detector = None

    def detect(self, frame, threshold=None):
        from ..vision.detector import PersonDetector

        with self._lock:
            if self._detector is None:
                if not Path(self.settings.weights).is_file():
                    raise ValueError("Для подсчёта укажите локальный файл весов YOLO")
                self._detector = PersonDetector(self.settings.weights, self.settings.confidence)
            self._detector.confidence = threshold if threshold is not None else self.settings.confidence
            boxes = self._detector.detect(frame)
        h, w = frame.shape[:2]
        return [{"x": x / w, "y": y / h, "score": d.confidence,
                 "rect": [d.x1 / w, d.y1 / h, d.x2 / w, d.y2 / h]}
                for d in boxes for x, y in (anchor_point(d, self.settings.anchor),)]

    def preview(self, code, fraction=.33, detect=False):
        if code not in self.options:
            raise ValueError("Неизвестный источник")
        v = self.options[code]
        if v.kind in ("snapshot", "stream"):
            frame, stamp = self.get_snapshot(v)
        else:
            cap = open_video(v)
            try:
                frame = read_clip(cap, fraction if v.kind == "clip" else None)
                stamp = int(time.time())
            finally:
                cap.release()
        return encode(frame, self.detect(frame, .05) if detect else None, stamp, fraction if v.kind == "clip" else None)
