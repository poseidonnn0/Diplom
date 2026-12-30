"""Сверка пяти кадров по запросу. Только фиксированные диапазоны raw-видео MOT20-02."""
from __future__ import annotations

import base64
from hashlib import sha256
import io
import os

import requests

from . import robust_check as report
from .config import ROOT
from .transfer_source import FPS, FRAMES, GRID, OFFSETS, VIDEO, WEIGHTS_SHA, check, open_video
from .vision.detector import PersonDetector

SIZE = 76066403
INDEX = (
    (0, 524288, "51adce29290c647d0f760f8d8d4b643d6ff8b51e6fc453a6db1c1d8f860dce11"),
    (76021760, SIZE, "28a46b69f466d8c4a77a3c995f395ef4d3be0f9180fa1365f56de6f233cd1d50"),
)
SEGMENTS = {
    77: (49807360, 51904512, "49e938a2e0e9e5eb2890370ebe997e8a61fd6637251f629ff74a8b50ed3e5967"),
    92: (62390272, 64487424, "5ded661b37a445905e1eef443ee01c97c089f5dec7f02bb5f0d0714435f5ab19"),
    109: (73924608, 75497472, "a8d4d108fd7bb85369bf78dccd416757a31f512b870a7407c7b61bf00a0ea999"),
}


class PartialVideo(io.BufferedIOBase):
    """OpenCV получает только заранее проверенные блоки. Нет скачивания из обратных вызовов."""

    def __init__(self, chunks):
        super().__init__()
        self._chunks = chunks
        self._position = 0

    def tell(self):
        return self._position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            return -1
        new = (0, self._position, SIZE)[whence]+offset
        if new < 0 or new > SIZE:
            return -1
        self._position = new
        return new

    def read(self, n=-1):
        for start, chunk in self._chunks.items():
            offset = self._position - start
            if 0 <= offset < len(chunk):
                result = chunk[offset:None if n < 0 else offset+n]
                self._position += len(result)
                return result
        return b""


def blocks(session, second):
    check(second in SEGMENTS, "Выберите доступную секунду")
    chunks = {}
    for start, end, signature in (*INDEX, SEGMENTS[second]):
        headers = {"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"}
        with session.get(VIDEO, stream=True, headers=headers, allow_redirects=False, timeout=(6, 16)) as response:
            check(response.status_code == 206 and
                  response.headers.get("Content-Range") == f"bytes {start}-{end-1}/{SIZE}",
                  "Архив перестал поддерживать чтение фрагментов")
            part = response.raw.read(end-start+1)
            check(len(part) == end-start and sha256(part).hexdigest() == signature,
                  "Фрагмент отличается от проверенного видеоряда")
            chunks[start] = part
    return chunks


def sample_frames(stream, detector, second):
    import cv2

    cap = open_video(stream)
    frames, sums = [], [0]*len(GRID)
    try:
        check(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == FPS and
              cap.get(cv2.CAP_PROP_FRAME_COUNT) == FRAMES and
              cap.set(cv2.CAP_PROP_POS_FRAMES, second*FPS) and
              cap.get(cv2.CAP_PROP_POS_FRAMES) == second*FPS, "Не удалось открыть выбранную секунду")
        for offset in range(FPS):
            check(cap.grab(), "Не удалось декодировать фрагмент")
            if offset not in OFFSETS:
                continue
            ok, image = cap.retrieve()
            check(ok and image.shape == (540, 960, 3), "Неверный формат кадра")
            boxes = detector.detect(image)
            for i, threshold in enumerate(GRID):
                sums[i] += sum(d.confidence >= threshold for d in boxes)
            # Проверка идёт на оригинале, для иллюстрации возвращается только уменьшенная копия.
            small = cv2.resize(image, (240, 135), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 78])
            check(ok, "Ошибка подготовки миниатюры")
            frames.append(dict(frame=second*FPS+offset+1, image=base64.b64encode(encoded).decode("ascii"),
                               boxes=[[round(d.x1), round(d.y1), round(d.x2), round(d.y2),
                                       sum(d.confidence >= threshold for threshold in GRID)] for d in boxes]))
    finally:
        cap.release()
    return frames, sums


def inspect(second, size):
    check(second in SEGMENTS and size in (640, 1280), "Неизвестный кадр или размер входа")
    weights = ROOT / "yolov8n.pt"
    check(weights.is_file() and sha256(weights.read_bytes()).hexdigest() == WEIGHTS_SHA,
          "Для сверки нужны локальные веса YOLOv8n из инструкции")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/yolo"))
    try:
        with requests.Session() as session:
            chunks = blocks(session, second)
    except (requests.RequestException, OSError) as exc:
        raise ValueError("Не удалось прочитать архив. Графики доступны без сети.") from exc
    detector = PersonDetector(str(weights), confidence=min(GRID), device="cpu", image_size=size)
    with PartialVideo(chunks) as stream:
        frames, sums = sample_frames(stream, detector, second)
    ref = report.read(report.REPORT)["large_input" if size == 1280 else "station_input"]
    return dict(second=second, size=size, frames=frames, thresholds=list(GRID),
                match=sums == ref["counts"][second], counts=sums, truth=ref["truth"][second]/FPS,
                bytes=sum(map(len, chunks.values())))
