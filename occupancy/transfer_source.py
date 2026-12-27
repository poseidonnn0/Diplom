"""Чтение ROBOD и MOT20 по явному запросу. На диск попадают только суммы по интервалам."""
from __future__ import annotations

import argparse
import configparser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from .config import ROOT
from .vision.detector import PersonDetector
from .vision_benchmark import GRID

REPORTS = ROOT / "data/reports"
LIBRARY = REPORTS / "library-input.json"
STATION = REPORTS / "station-input.json"
LARGE = REPORTS / "station-1280-input.json"
LIBRARY_FILE = "https://raw.githubusercontent.com/ideas-lab-nus/robod/6577c3b0fe734b6d6977cf23ef3ef8d79850d0c1/Data/combined_Room5.csv"
LABELS = "https://motchallenge.net/data/MOT20Labels.zip"
VIDEO = "https://motchallenge.net/sequenceVideos/MOT20-02-raw.mp4"
LIBRARY_SHA = "3105abcc33ac2a70389b4249f0df2c9345ea2e47c307fcf7bb89c045f49666ec"
VIDEO_SHA = "84b7a7d240522c82b24078de1c3084561b604f0360cec8a0e48d1b2ac06276de"
LABELS_SHA = "95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad"
WEIGHTS_SHA = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
ROOMS = {
    "library": (LIBRARY, LIBRARY_FILE, 5538615, LIBRARY_SHA, 47),
    "room1": (REPORTS / "room1-input.json", LIBRARY_FILE.replace("Room5", "Room1"), 2758657,
              "34a3d7a1946945c5321f06fbe38639d74e47e40fdd0df086c635d3ed73a63f3d", 29),
    "room2": (REPORTS / "room2-input.json", LIBRARY_FILE.replace("Room5", "Room2"), 2747950,
              "ac9a34cd7149814bc31be26c75d0481c6c205e3cc0e0775d42f963b86a90941f", 29),
}
FPS, FRAMES, SECONDS = 25, 2782, 110
OFFSETS = (2, 7, 12, 17, 22)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fetch(url, size, digest):
    """Нет распаковки на диск, произвольных URL, перенаправлений и неограниченных чтений."""
    out = BytesIO()
    with requests.get(url, stream=True, timeout=(10, 45), allow_redirects=False) as response:
        response.raise_for_status()
        check(response.status_code == 200, "Вместо полного ответа пришёл другой статус")
        for block in response.iter_content(128 * 1024):
            check(out.tell() + len(block) <= size, "Скачивание остановлено по ограничению размера")
            out.write(block)
    check(out.tell() == size, "Размер источника изменился")
    actual = sha256(out.getbuffer()).hexdigest()
    check(actual == digest, "Изменился SHA-256 источника")
    out.seek(0)
    return out, actual


def read_library(buf, room="library"):
    _, url, _, digest, expected = ROOMS[room]
    data = pd.read_csv(buf, usecols=["timestamp", "occupant_count"])
    idx = pd.to_datetime(data.timestamp, format="%Y-%m-%d %H:%M %z")
    check(len(idx) == 288 * expected and idx.is_monotonic_increasing and idx.is_unique,
          "Изменилось число или порядок записей ROBOD")
    values = data.occupant_count.to_numpy(dtype=float)
    check(np.isfinite(values).all() and (values >= 0).all() and (values % 1 == 0).all(),
          "Ожидались целые подсчёты ROBOD")
    check((idx.dt.strftime("%z") == "+0800").all(), "Изменилось смещение ROBOD")
    series = pd.Series(values.astype(int), index=pd.DatetimeIndex(idx).tz_localize(None))
    days = {}
    for day, rows in series.groupby(series.index.normalize()):
        check(rows.index.equals(pd.date_range(day, periods=288, freq="5min")), "Неполные сутки ROBOD")
        days[day.date().isoformat()] = rows.to_numpy().reshape(96, 3).sum(axis=1).tolist()
    check(len(days) == expected, "Неверное число дат ROBOD")
    return dict(url=url, sha256=digest, days=days)


def read_labels(buf):
    """Только активные размеченные пешеходы. Не считаем строки всех классов как людей."""
    root = "MOT20Labels/train/MOT20-02/"
    with ZipFile(buf) as z:
        meta = configparser.ConfigParser()
        check(z.getinfo(root + "seqinfo.ini").file_size < 4096, "Слишком длинный заголовок")
        meta.read_string(z.read(root + "seqinfo.ini").decode("ascii"))
        info = meta["Sequence"]
        check(info["name"] == "MOT20-02" and info.getint("frameRate") == FPS and
              info.getint("seqLength") == FRAMES, "Не совпадают серия, частота или длина")
        gt = z.getinfo(root + "gt/gt.txt")
        check(gt.file_size == 6875537, "Неожиданный размер разметки")
        with z.open(gt) as f:
            labels = np.loadtxt(f, dtype=int, delimiter=",", usecols=(0, 6, 7))
    check(labels.shape == (202215, 3) and labels[:, 0].min() == 1 and labels[:, 0].max() == FRAMES,
          "Нарушены границы разметки")
    active = (labels[:, 1] == 1) & (labels[:, 2] == 1)
    counts = np.bincount(labels[active, 0] - 1, minlength=FRAMES)
    return counts[:SECONDS*FPS].reshape(SECONDS, FPS).sum(axis=1).tolist()


def open_video(stream):
    import cv2

    try:
        return cv2.VideoCapture(stream, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    except (cv2.error, TypeError, AttributeError) as exc:
        raise ValueError("Нужна сборка OpenCV с FFmpeg и чтением из памяти. Проверено на 5.1.0.") from exc


def sample_video(buf, detector):
    import cv2

    capture = open_video(buf)
    try:
        props = (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                 cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS)
        check(capture.isOpened() and tuple(capture.get(i) for i in props) == (960, 540, FRAMES, FPS),
              "Нужна версия raw 960x540 и OpenCV с чтением потока из памяти")
        sums = np.zeros((SECONDS, len(GRID)), dtype=int)
        thresholds = np.array(GRID)
        for second in range(SECONDS):
            for frame in range(FPS):
                check(capture.grab(), "Запись закончилась раньше разметки")
                if frame not in OFFSETS:
                    continue
                valid, image = capture.retrieve()
                check(valid and image.shape == (540, 960, 3), "Ошибка при чтении кадра")
                scores = np.array([d.confidence for d in detector.detect(image)])
                sums[second] += (scores[:, None] >= thresholds).sum(axis=0)
            if (second + 1) % 10 == 0:
                print(f"MOT20-02: {(second+1)*len(OFFSETS)} из {SECONDS*len(OFFSETS)} кадров", flush=True)
        return sums.tolist()
    finally:
        capture.release()


def collect_station(weights, *, large=False):
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data/yolo"))
    import cv2
    import torch
    import ultralytics

    check(weights.is_file() and sha256(weights.read_bytes()).hexdigest() == WEIGHTS_SHA,
          "Нужны те же локальные веса YOLOv8n, что и для офиса")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    labels, _ = fetch(LABELS, 19246343, LABELS_SHA)
    with labels:
        truth = read_labels(labels)
    print("Разметка проверена. Загружаю raw в память.", flush=True)
    video, video_hash = fetch(VIDEO, 76066403, VIDEO_SHA)
    with video:
        detector = PersonDetector(str(weights), confidence=min(GRID), device="cpu",
                                  image_size=1280 if large else 640)
        counts = sample_video(video, detector)
    return dict(image_size=1280 if large else 640, labels_sha256=LABELS_SHA, video_sha256=video_hash, weights_sha256=WEIGHTS_SHA,
                cv2=cv2.__version__, ultralytics=ultralytics.__version__, torch=torch.__version__,
                fps=FPS, offsets=list(OFFSETS), thresholds=list(GRID), truth=truth, counts=counts)


def save(path, data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check(len(raw.encode("utf8")) < 32 * 1024, "Лимит локального файла сумм превышен")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.part")
    temp.write_text(raw, encoding="utf8")
    temp.replace(path)
    print(path.name, path.stat().st_size, "байт")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--research-download", action="store_true", required=True)
    ap.add_argument("--dataset", choices=(*ROOMS, "station", "both", "station1280", "classes", "robod"), required=True)
    ap.add_argument("--weights", type=Path, default=ROOT / "yolov8n.pt")
    args = ap.parse_args()
    for room, (path, url, size, digest, _) in ROOMS.items():
        group = "both" if room == "library" else "classes"
        if args.dataset in (room, group, "robod"):
            data, _ = fetch(url, size, digest)
            with data:
                save(path, read_library(data, room))
    if args.dataset in ("station", "both"):
        save(STATION, collect_station(args.weights))
    if args.dataset == "station1280":
        save(LARGE, collect_station(args.weights, large=True))


if __name__ == "__main__":
    main()
