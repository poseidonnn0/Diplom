"""Office 1, University of Edinburgh. Читаем только индексы и разреженные кадры MJPEG."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import time

import numpy as np
import requests
from scipy.io import loadmat

from .config import ROOT
from .vision.detector import PersonDetector
from .vision.zones import ZoneRect, count_by_zone
from .vision_benchmark import GRID

BASE = "https://homepages.inf.ed.ac.uk/rbf/OFFICEDATA/"
LICENSE = "https://creativecommons.org/licenses/by-nc-sa/3.0/"
CREDIT = "We thank the University of Edinburgh for the use of the low resolution video and ground truth data."
PAPER = "T. Qasim, R. B. Fisher, N. Bhatti (2021). Ground-truthing Large Human Behavior Monitoring Datasets. ICPR 2020."
DATES = ("2016-02-18", "2016-02-19", "2016-02-22", "2016-02-23", "2016-02-24", "2016-02-25",
         "2016-02-26", "2016-02-29", "2016-03-01", "2016-03-02", "2016-03-03", "2016-03-04")
ZONE = ZoneRect(0, "Весь кадр офиса", 0., 0., 1., 1.)
OFFSETS = (90, 270, 450, 630, 810)  # секунды от начала четверти часа
TOLERANCE = 10
MIN_LABELS = 630
BATCH = 10
MAX_CHUNK = 5 * 1024**2
MAX_TRANSFER = 270 * 1024**2
OUTPUT = ROOT / "data/reports/edinburgh-input.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def split_ranges(body, content_type, content_range, spans, length):
    """Сверяем каждый запрошенный диапазон с ответом. Работает с multipart/byteranges."""
    def check(value):
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value.strip(), re.I)
        require(match is not None, "У сервера нет точных адресов фрагментов")
        start, end, total = map(int, match.groups())
        require((start, end) in spans and (not length or total == length) and end < total,
                "Сервер вернул другой фрагмент или файл изменился")
        return start, end, total

    if len(spans) == 1:
        start, end, total = check(content_range)
        require(len(body) == end - start + 1, "Неполный ответ")
        return [body], total
    match = re.search(r'boundary="?([^";\s]+)', content_type, re.I)
    require(match and content_type.lower().startswith("multipart/byteranges"),
            "Сервер не поддерживает несколько диапазонов")
    boundary = b"--" + match[1].encode("ascii")
    pieces = {}
    for part in body.split(boundary)[1:]:
        if part.startswith(b"--"):
            break
        header, sep, payload = part.lstrip(b"\r\n").partition(b"\r\n\r\n")
        info = re.search(rb"(?im)^Content-Range:\s*([^\r\n]+)", header)
        require(sep and info and payload.endswith(b"\r\n"), "Повреждённый ответ архива")
        start, end, length = check(info[1].decode("ascii"))
        require(end - start + 1 == len(payload) - 2 and (start, end) not in pieces,
                "Повтор или обрыв кадра")
        pieces[start, end] = payload[:-2]
    require(len(pieces) == len(spans), "Сервер вернул не все кадры")
    return [pieces[span] for span in spans], length


class Archive:
    """Один последовательный сеанс, без временных файлов и без переходов на другие сайты."""
    def __init__(self, session, *, transfer_limit=MAX_TRANSFER, attempts=3):
        self.session = session
        self.transfer_limit = transfer_limit
        self.attempts = attempts
        self.used = 0
        self.calls = 0

    def read(self, path, spans=(), length=None):
        require(bool(spans) or path.endswith(".mat"), "Чтение целого видео запрещено")
        limit = sum(b - a + 1 for a, b in spans) + 16384 if spans else 2 * 1024**2
        require(len(spans) <= BATCH and 0 < limit <= MAX_CHUNK and
                all(0 <= a <= b for a, b in spans), "Превышен лимит одного запроса")
        headers = {"Accept-Encoding": "identity", "User-Agent": "OccupancyStudy/1.0 (non-commercial research)"}
        if spans:
            headers["Range"] = "bytes=" + ",".join(f"{a}-{b}" for a, b in spans)
        for attempt in range(self.attempts):
            require(self.used + limit <= self.transfer_limit, "Лимит трафика. Остановлено без загрузки видео")
            try:
                self.calls += 1
                with self.session.get(BASE + path, headers=headers, stream=True,
                                      timeout=(10, 35), allow_redirects=False) as response:
                    response.raise_for_status()
                    require(response.status_code == (206 if spans else 200), "Ожидался частичный ответ HTTP 206")
                    require(int(response.headers.get("Content-Length", 0)) <= limit, "Ответ слишком велик")
                    require(response.headers.get("Content-Encoding", "identity") == "identity", "Неожиданное сжатие")
                    buffer = bytearray()
                    for chunk in response.iter_content(65536):
                        self.used += len(chunk)
                        buffer.extend(chunk)
                        require(len(buffer) <= limit, "Превышен лимит ответа")
                    if not spans:
                        return bytes(buffer)
                    return split_ranges(bytes(buffer), response.headers.get("Content-Type", ""),
                                        response.headers.get("Content-Range", ""), spans, length)
            except requests.RequestException as exc:
                if attempt + 1 >= self.attempts or (exc.response is not None and exc.response.status_code < 500):
                    raise
                time.sleep(2 ** (attempt + 1))

    def metadata(self, path, key, fingerprint=None):
        data = self.read(path)
        digest = sha256(data).hexdigest()
        require(fingerprint is None or digest == fingerprint, "Метаданные архива изменились")
        require(data.startswith(b"MATLAB 5.0 MAT-file"), "Ожидались метаданные MATLAB 5")
        mat = loadmat(BytesIO(data), variable_names=[key])
        require(key in mat, "Отсутствует поле разметки")
        return mat[key].ravel(), digest

    def video_index(self, path):
        (hdr,), length = self.read(path, [(0, 511)])
        require(hdr[:4] == b"RIFF" and hdr[8:12] == b"AVI " and b"MJPG" in hdr, "Нужен Motion JPEG AVI")
        start = hdr.index(b"indx")
        parts = struct.unpack_from("<I", hdr, start + 12)[0]
        require(1 <= parts <= 8, "Неожиданная структура OpenDML")
        segments, digest = [], sha256(hdr)
        for i in range(parts):
            pos, size, frames = struct.unpack_from("<QII", hdr, start + 32 + 16 * i)
            require(0 < frames <= 40000 and size == 32 + 8 * frames, "Некорректный размер индекса")
            (index,), _ = self.read(path, [(pos, pos + size - 1)], length)
            digest.update(index)
            ident, size1, longs, sub, kind, entries, codec, base, _ = struct.unpack_from("<4sIHBBI4sQI", index)
            require((ident, size1, longs, sub, kind, entries, codec) ==
                    (b"ix00", size - 8, 2, 0, 1, frames, b"00dc"), "Неожиданная структура сегмента")
            for offset, n in struct.iter_unpack("<II", index[32:]):
                first = base + offset
                n &= 0x7FFFFFFF
                require(8 <= first < first + n <= length and n < 480000, "Кадр вне границ")
                require(not segments or segments[-1][1] < first - 8, "Нарушена последовательность кадров")
                segments.append((first - 8, first + n - 1))
        return segments, length, digest.hexdigest()


def frame_second(name, date_str):
    """Отбрасываем внешние часы плеера. Для записи важны имена, указанные авторами."""
    prefix = "inspacecam163_" + date_str.replace("-", "_") + "_"
    require(name.startswith(prefix) and name.endswith(".jpg"), "Другая камера или дата")
    h, m, s = map(int, name[len(prefix):-4].split("_"))
    require(0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60, "Некорректное время")
    return h * 3600 + m * 60 + s


def label_count(matrix):
    """Учитываем все положительные прямоугольники. Пятое поле с поведением не используется."""
    require(matrix.ndim == 2 and matrix.shape[1] >= 4, "Неизвестный формат рамок")
    rects = matrix[:, :4]
    valid = (rects[:, 2] > 0) & (rects[:, 3] > 0)
    if np.any((rects != 0).any(axis=1) & ~valid) or not np.isfinite(rects).all():
        return -1
    return int(valid.sum())


def sample_slots(seconds):
    """Берём пять фиксированных моментов, без доступа к числу людей и качеству детекций."""
    require(len(seconds) > 0 and (np.diff(seconds) > 0).all(), "Повтор времени или нарушение порядка")
    for slot in range(96):
        target = slot * 900 + np.array(OFFSETS)
        right = np.searchsorted(seconds, target).clip(0, len(seconds) - 1)
        left = (right - 1).clip(0)
        take = np.where(abs(seconds[left] - target) <= abs(seconds[right] - target), left, right)
        if max(abs(seconds[take] - target)) <= TOLERANCE:
            yield slot, take


def detect_frame(raw, detector):
    import cv2
    require(raw[:4] == b"00dc" and struct.unpack_from("<I", raw, 4)[0] == len(raw) - 8
            and raw[8:10] == b"\xff\xd8", "Заказанный кадр не совпал с индексом")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8, offset=8), cv2.IMREAD_COLOR)
    require(image is not None and image.shape[:2] == (720, 1280), "Неверный размер кадра")
    return detector.detect(image)


def count_detections(detections):
    return [count_by_zone((d for d in detections if d.confidence >= threshold),
                          [ZONE], 1280, 720, "center")[0] for threshold in GRID]


def measure_day(archive, day, detector):
    require(1 <= day <= len(DATES), "Можно читать только офис 1")
    today = DATES[day - 1]
    avi = f"AVI/day_{day}.avi"
    names, names_sha = archive.metadata(f"NAMES/Name{day:02}.mat", "name")
    labels, labels_sha = archive.metadata(f"GT/day{day:02}.mat", "labels")
    segments, length, index_sha = archive.video_index(avi)
    meta = dict(day=day, date=today, video_bytes=length, indexed=len(segments), timestamps=len(names),
                annotations=len(labels), names_sha256=names_sha, labels_sha256=labels_sha, index_sha256=index_sha)
    if len(names) != len(labels) or len(names) != len(segments):
        return dict(meta, skip="index_mismatch")
    seconds = np.array([frame_second(str(row.item()), today) for row in names])
    target = np.array([label_count(rects) for rects in labels])
    del names, labels
    planned = list(sample_slots(seconds))
    totals = np.zeros((len(GRID), 4), dtype=int)
    digest = sha256()
    slots = []
    filtered = matched = 0
    # Только короткие суммы по интервалам. Изображения, координаты и метки поведения не выдаются.
    for i in range(0, len(planned), BATCH // len(OFFSETS)):
        batch = planned[i:i + BATCH // len(OFFSETS)]
        addresses = [segments[k] for slot, take in batch for k in take]
        frames, _ = archive.read(avi, addresses, length)
        for j, (slot, take) in enumerate(batch):
            counts = []
            for k in range(len(take)):
                raw = frames[j * len(OFFSETS) + k]
                digest.update(raw)
                counts.append(count_detections(detect_frame(raw, detector)))
            counts = np.array(counts, dtype=int)
            sampled = target[take]
            good = sampled >= 0
            errors = counts[good] - sampled[good, None]
            matched += int(good.sum())
            totals += np.stack([abs(errors).sum(axis=0), (errors**2).sum(axis=0),
                                errors.sum(axis=0), (errors == 0).sum(axis=0)], axis=1)
            all_labels = target[(seconds // 900 == slot) & (target >= 0)]
            valid = len(all_labels) >= MIN_LABELS
            filtered += int(not valid)
            slots.append([slot, len(all_labels), int(all_labels.sum()) if valid else None,
                          int(sampled.sum()) if good.all() else None, counts.sum(axis=0).tolist()])
        del frames, raw
    return dict(meta, image_sha256=digest.hexdigest(), invalid_labels=int(sum(target < 0)),
                sampled=len(slots) * len(OFFSETS), matched=matched, discarded_targets=filtered,
                error_sums=totals.tolist(), slots=slots)


def collect(weights, output=OUTPUT, resume=False):
    """Сохраняется один небольшой файл сумм. При продолжении перечитываются лишь незаконченные даты."""
    import os

    os.environ.setdefault("YOLO_OFFLINE", "true")
    import ultralytics

    digest = sha256(weights.read_bytes()).hexdigest()
    details = dict(version=1, source=BASE, credit=CREDIT, license=LICENSE, paper=PAPER,
                   weights_sha256=digest, ultralytics=ultralytics.__version__, device="cpu",
                   thresholds=list(GRID), offsets=list(OFFSETS), tolerance=TOLERANCE, min_labels=MIN_LABELS)
    days = []
    used = calls = 0
    if resume and output.is_file():
        previous = json.loads(output.read_text("utf8"))
        require(all(previous[k] == v for k, v in details.items()), "Изменились настройки или модель")
        days = previous["days"]
        require([d["date"] for d in days] == list(DATES[:len(days)]), "Нарушен порядок дат")
        used, calls = previous["payload_bytes"], previous["requests"]
    if len(days) == len(DATES):
        return previous
    detector = PersonDetector(str(weights), confidence=min(GRID), device="cpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        archive = Archive(session)
        archive.used = used
        archive.calls = calls
        for num in range(len(days) + 1, len(DATES) + 1):
            day = measure_day(archive, num, detector)
            days.append(day)
            result = dict(details, days=days, payload_bytes=archive.used, requests=archive.calls)
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            require(len(encoded) < 150000, "Превышен лимит файла агрегатов")
            temp = output.with_suffix(".json.part")
            temp.write_text(encoded, encoding="utf-8", newline="\n")
            temp.replace(output)
            print(day["date"], day.get("skip", "ok"), day.get("sampled", 0),
                  "кадров, трафик", round(archive.used / 1e6, 2), "МБ", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-download", action="store_true", required=True,
                        help="Разрешить адресные запросы к открытому исследовательскому набору CC BY-NC-SA 3.0")
    parser.add_argument("--resume", action="store_true", help="Использовать готовые суточные суммы")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolov8n.pt")
    args = parser.parse_args()
    collect(args.weights, resume=args.resume)


if __name__ == "__main__":
    main()
