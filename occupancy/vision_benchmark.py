"""Исследовательская проверка подсчёта людей на Mall Dataset без распаковки архива."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import requests

from .vision.detector import PersonDetector

PAGE = "https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html"
ARCHIVE = "https://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip"
SPLIT = 800
TOTAL = 2000
DEFAULT = 0.50
GRID = (.05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .7, .8)
LIMIT = 110 * 1024 * 1024


def read_archive(path=None):
    if path:
        if path.stat().st_size > LIMIT:
            raise ValueError("Архив превышает лимит 110 МиБ")
        return BytesIO(path.read_bytes())
    buffer = BytesIO()
    with requests.get(ARCHIVE, stream=True, timeout=(10, 40)) as response:
        response.raise_for_status()
        for block in response.iter_content(256 * 1024):
            buffer.write(block)
            if buffer.tell() > LIMIT:
                raise ValueError("Архив превышает лимит 110 МиБ")
    buffer.seek(0)
    return buffer


def aggregate(truth, predicted):
    errors = predicted - truth
    return dict(mae=float(np.mean(abs(errors))), bias=float(errors.mean()),
                rmse=float(np.sqrt(np.mean(errors ** 2))),
                fact=float(truth.mean()), predicted=float(predicted.mean()),
                within_two=float(np.mean(abs(errors) <= 2)), n=len(truth))


def score(y, estimates, split=SPLIT):
    """Фиксированный ранний отрезок для настройки порога, всё остальное — проверка."""
    if len(y) <= split or estimates.shape != (len(y), len(GRID)):
        raise ValueError("Не хватает пар для проверки детектора")
    train = np.abs(estimates[:split] - y[:split, None]).mean(axis=0)
    best = int(train.argmin())
    raw = estimates[:, GRID.index(DEFAULT)]
    tuned = estimates[:, best]
    constant = np.full(y.shape, float(np.median(y[:split])))
    # Калибровка только для этой точки обзора, не переносится на другие камеры.
    x = tuned[:split].astype(float)
    slope = float(max(0., np.sum((x - x.mean()) * (y[:split] - y[:split].mean())) /
                      max(1e-8, np.sum((x - x.mean()) ** 2))))
    intercept = float(y[:split].mean() - x.mean() * slope)
    corrected = np.maximum(0, tuned * slope + intercept)
    variants = dict(constant=constant, default=raw, tuned=tuned, adjusted=corrected)
    return {
        "size": len(y), "split": split, "threshold": GRID[best], "default": DEFAULT,
        "slope": slope, "intercept": intercept, "constant": float(constant[0]),
        "threshold_train_mae": {str(k): float(v) for k, v in zip(GRID, train)},
        "metrics": {key: aggregate(y[split:], pred[split:]) for key, pred in variants.items()},
        "groups": [{"start": i + 1, "end": min(i + 100, len(y)),
                    **{key: aggregate(y[i:i + 100], pred[i:i + 100]) for key, pred in variants.items()}}
                   for i in range(split, len(y), 100)],
    }


def evaluate(buffer, weights):
    import cv2
    from scipy.io import loadmat

    predictions = []
    with ZipFile(buffer) as archive:
        files = [f for f in archive.infolist() if not f.filename.startswith("__MACOSX/")]
        frames = sorted((f for f in files if re.search(r"(^|/)seq_[0-9]+\.jpg$", f.filename)), key=lambda f: f.filename)
        gt = next((f for f in files if Path(f.filename).name == "mall_gt.mat"), None)
        if not gt or len(frames) != TOTAL or gt.file_size > 10_000_000 or any(
            f.file_size > 2_000_000 or int(Path(f.filename).stem.split("_")[-1]) != i
            for i, f in enumerate(frames, 1)
        ):
            raise ValueError("Ожидались mall_gt.mat и 2000 последовательных JPEG исходного набора")
        meta = loadmat(BytesIO(archive.read(gt)))
        y = np.asarray(meta["count"], dtype=float).ravel()
        if y.shape != (TOTAL,) or not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("Проверьте эталонную разметку")
        detector = PersonDetector(str(weights), confidence=min(GRID), device="cpu")
        for i, path in enumerate(frames, 1):
            frame = cv2.imdecode(np.frombuffer(archive.read(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (480, 640):
                raise ValueError(f"Ошибка кадра {i}")
            boxes = detector.detect(frame)
            predictions.append([sum(b.confidence > threshold for b in boxes) for threshold in GRID])
            if i == 1 or i % 200 == 0:
                print(f"Обработано {i} из {TOTAL}", flush=True)
    return score(y, np.asarray(predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--research-download", action="store_true", help="использовать набор в научных целях")
    source.add_argument("--archive", type=Path, help="ранее полученный mall_dataset.zip")
    parser.add_argument("--weights", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--out", type=Path, default=Path("data/reports/mall.json"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.exit(1, "Укажите локальные веса YOLO\n")
    print("Mall Dataset, CUHK. Только исследовательское использование. " + PAGE, flush=True)
    with read_archive(args.archive) as buf:
        digest = hashlib.sha256(buf.getbuffer()).hexdigest()
        result = evaluate(buf, args.weights)
    from importlib.metadata import version
    result.update(source=PAGE, archive_sha256=digest, model=args.weights.name,
                  weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                  ultralytics=version("ultralytics"), device="cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Порог", result["threshold"])
    for key, values in result["metrics"].items():
        print(key, "MAE", round(values["mae"], 3), "смещение", round(values["bias"], 3))


if __name__ == "__main__":
    main()
