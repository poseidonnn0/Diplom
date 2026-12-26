"""Пять кадров для ручной сверки. Только по запросу администратора, без записи на диск."""
from __future__ import annotations

import base64
from hashlib import sha256
import json
import os

import numpy as np
import requests

from .config import ROOT
from .edinburgh_check import CONTROL, REPORT, validate
from .edinburgh_source import (Archive, DATES, GRID, OFFSETS, count_detections, detect_frame,
                               frame_second, label_count, require, sample_slots)
from .vision.detector import PersonDetector

LIMIT = 8 * 1024**2


def inspect_slot(day: int, slot: int):
    """Запрашивать можно только опубликованные интервалы контрольного блока."""
    require(day in CONTROL, "Доступны только контрольные даты")
    source = json.loads(REPORT.read_text("utf8"))["source"]
    record = validate(source)[day]
    target = next((r for r in record["slots"] if r[0] == slot), None)
    require(target is not None, "Для выбранного времени нет выборки")
    weights = ROOT / "yolov8n.pt"
    require(weights.is_file() and sha256(weights.read_bytes()).hexdigest() == source["weights_sha256"],
            "Для разбора кадра нужны исходные локальные веса YOLOv8n. См. README.")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    detector = PersonDetector(str(weights), confidence=min(GRID), device="cpu")
    try:
        with requests.Session() as session:
            archive = Archive(session, transfer_limit=LIMIT, attempts=1)
            return inspect_sample(archive, record, target, detector)
    except requests.RequestException as exc:
        raise ValueError("Архив недоступен. Для просмотра графиков и сохранения результатов сеть не нужна.") from exc


def inspect_sample(archive, record, target, detector):
    day, slot = record["day"], target[0]
    date = DATES[day - 1]
    path = f"AVI/day_{day}.avi"
    names, _ = archive.metadata(f"NAMES/Name{day:02}.mat", "name", record["names_sha256"])
    labels, _ = archive.metadata(f"GT/day{day:02}.mat", "labels", record["labels_sha256"])
    segments, length, digest = archive.video_index(path)
    require(digest == record["index_sha256"] and length == record["video_bytes"]
            and len(names) == len(labels) == len(segments) == record["indexed"], "Изменился индекс видео")
    seconds = np.array([frame_second(str(row.item()), date) for row in names])
    selection = dict(sample_slots(seconds)).get(slot)
    require(selection is not None and len(selection) == len(OFFSETS), "Не удалось восстановить выборку кадров")
    frames, _ = archive.read(path, [segments[k] for k in selection], length)
    results = []
    for k, raw in zip(selection, frames):
        sec = int(seconds[k])
        reference = label_count(labels[k])
        require(reference >= 0, "В выборке повреждена разметка")
        detections = detect_frame(raw, detector)
        boxes = [[float(v) for v in (d.x1, d.y1, d.x2, d.y2, d.confidence)] for d in detections]
        results.append(dict(time=f"{sec//3600:02}:{sec//60%60:02}:{sec%60:02}", reference=reference,
                            counts=count_detections(detections), boxes=boxes,
                            jpeg=base64.b64encode(raw[8:]).decode("ascii")))
    require(len(results) == len(OFFSETS) and sum(f["reference"] for f in results) == target[3],
            "Не совпадает разметка пяти кадров")
    sums = np.sum([f["counts"] for f in results], axis=0).tolist()
    return dict(day=day, slot=slot, frames=results, match=sums == target[4], received=archive.used)
