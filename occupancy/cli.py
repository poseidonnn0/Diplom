"""Команды запуска: python -m occupancy <команда>."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path


def cmd_init_db(_args) -> None:
    from .db import init_db

    init_db()
    print("База данных готова.")


def cmd_serve(args) -> None:
    import uvicorn

    if args.source:
        os.environ["OCC_SOURCE"] = args.source
    if args.command == "serve":
        os.environ["OCC_WORKSPACE"] = "local"
    from .api.app import create_app

    app = create_app()
    app.state.manager.startup_mode = args.source
    if getattr(args, "sample", False):
        app.state.manager.startup_url = "data/samples/test_video.mp4"
    if getattr(args, "open_browser", False):
        import threading
        import secrets
        import json
        import urllib.request
        import webbrowser

        if args.host == "127.0.0.1" and (args.command in ("sample", "demo", "office") or not app.state.manager.settings.admin_password):
            app.state.local_login = secrets.token_urlsafe(24)

        def open_when_ready():
            url = f"http://127.0.0.1:{args.port}"
            for _ in range(60):
                try:
                    with urllib.request.urlopen(url + "/api/health", timeout=1) as response:
                        if response.status == 200 and json.load(response).get("instance") == app.state.instance:
                            fragment = "#local=" + app.state.local_login if app.state.local_login else ""
                            route = "/comparison" if getattr(args, "compare", False) else "/office"
                            webbrowser.open(url + (route if args.command == "office" else "") + fragment)
                            return
                except (OSError, ValueError, AttributeError):
                    pass
                time.sleep(0.5)

        threading.Thread(target=open_when_ready, daemon=True).start()
    if args.command == "office":
        server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="info"))

        def finish_show():
            server.should_exit = True

        app.state.finish_show = finish_show
        server.run()
    else:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def cmd_sample(args) -> None:
    """Локальный ролик в памяти. Камеры из .env здесь не включаются."""
    os.environ["OCC_DATABASE_URL"] = "sqlite:///:memory:"
    os.environ["OCC_WORKSPACE"] = "sample"
    os.environ["OCC_RECORD_COUNTS"] = "false"
    os.environ["OCC_ARTIFACTS_DIR"] = "data/models/sample"
    os.environ["OCC_VIDEO_LOOP"] = "true"
    os.environ["OCC_VIDEO_URL"] = "data/samples/test_video.mp4"
    os.environ["OCC_WEIGHTS"] = "yolov8n.pt"
    args.host, args.source, args.sample = "127.0.0.1", "video", True
    cmd_serve(args)


def prepare_demo(*, source="demo"):
    """Временная имитация. Данные и модели не пишутся на диск."""
    os.environ["OCC_DATABASE_URL"] = "sqlite:///:memory:"
    os.environ["OCC_WORKSPACE"] = "demo"
    os.environ["OCC_SOURCE"] = source
    os.environ["OCC_RECORD_COUNTS"] = "false"
    os.environ["OCC_ARTIFACTS_DIR"] = "data/models/demo"
    from .db import init_db
    from .forecast import service

    init_db()
    print("Готовлю временный пример за 45 дней. Рабочие данные не меняются.")
    cmd_demo_data(argparse.Namespace(clear=False, days=45, seed=42, after=None))
    cmd_train(argparse.Namespace(no_neural=True, only=service.QUICK_MODELS))


def cmd_demo(args) -> None:
    prepare_demo()
    args.host, args.source = "127.0.0.1", "demo"
    cmd_serve(args)


def cmd_office(args) -> None:
    """Архив в разделе «Один офис». Остальные экраны используют отдельный пример в памяти."""
    prepare_demo(source="off")
    args.host, args.source = "127.0.0.1", "off"
    cmd_serve(args)


def cmd_demo_data(args) -> None:
    from sqlalchemy import select

    from .config import get_settings
    from .db import init_db, session_scope
    from .demo import generate_history
    from .models import Zone
    from .store import clear_source, insert_observations
    from .timeutil import utcnow

    settings = get_settings()
    init_db()
    if args.clear:
        print(f"Удалено демо-записей: {clear_source('demo')}")
        return
    with session_scope() as session:
        zones = session.scalars(select(Zone).where(Zone.active.is_(True)).order_by(Zone.position, Zone.id)).all()
    frame = generate_history(zones, args.days, utcnow(), settings.timezone, seed=args.seed)
    if getattr(args, "after", None) is not None:
        frame = frame[frame["ts"] > args.after]
    if settings.workspace == "demo":
        frame = frame.loc[frame.ts.dt.minute % 5 == 0]
    written = insert_observations(frame, source="demo")
    print(f"Добавлено {written} демо-записей по {len(zones)} зонам.")


def cmd_import_gym(args) -> None:
    from .datasets import import_gym
    from .db import init_db

    init_db()
    info = import_gym(Path(args.path), zone_name=args.zone, capacity=args.capacity)
    print(f"Зона «{info['zone']}»: {info['rows']} записей с {info['start']} по {info['end']} (UTC), "
          f"вместимость {info['capacity']}.")


def cmd_train(args) -> None:
    from .config import get_settings
    from .db import init_db
    from .forecast import service

    init_db()
    result = service.train(get_settings(), include_neural=not args.no_neural, only=args.only, report=print)
    print()
    print(f"{'Модель':28s} {'Выбор':>7s} {'MAE':>7s} {'RMSE':>7s} {'WAPE':>7s} {'Покрытие':>9s}")
    for name, metrics in sorted(result["metrics"].items(), key=lambda item: item[1]["mae"]):
        mark = " *" if name == result["best"] else ""
        coverage = f"{metrics['coverage'] * 100:6.1f} %" if "coverage" in metrics else "      —"
        wape = f"{metrics['wape'] * 100:6.1f}%" if metrics["wape"] is not None else "      —"
        print(f"{service.model_titles()[name]:28s} {metrics['selection_mae']:7.3f} {metrics['mae']:7.3f} {metrics['rmse']:7.3f} "
              f"{wape} {coverage}{mark}")
    print(f"\n* используется для прогноза. Модель сохранена: {result['artifact']}")
    print(f"Прогноз обновлён, точек: {service.refresh_forecasts(get_settings())}")


def cmd_forecast(_args) -> None:
    from .config import get_settings
    from .db import init_db
    from .forecast import service

    init_db()
    written = service.refresh_forecasts(get_settings())
    print(f"Записано точек прогноза: {written}" if written else "Прогноз не построен: нет обученной модели или истории.")


def cmd_collect(args) -> None:
    from .config import get_settings
    from .db import init_db
    from .vision.collector import CollectorManager

    if args.source:
        os.environ["OCC_SOURCE"] = args.source
    init_db()
    manager = CollectorManager(get_settings())
    manager.startup_mode = args.source
    manager.start()
    if manager.collector is None:
        sys.exit("Источник выключен. Задайте OCC_SOURCE=demo или OCC_SOURCE=video.")
    print("Запись чисел в рабочую базу включена." if get_settings().record_counts
          else "Подсчёт без записи на диск. Только текущие значения.")
    print("Для остановки нажмите Ctrl+C.")
    try:
        while True:
            time.sleep(10)
            info = manager.info()
            print(f"{info['state']:9s} {info.get('counts')} {info.get('error') or ''}")
    except KeyboardInterrupt:
        manager.stop()
        print("Сбор остановлен.")


def cmd_count_video(args) -> None:
    """Прогнать видеофайл через детектор и показать подсчёты по зонам (проверка без сервера)."""
    import cv2

    from .config import get_settings
    from .db import init_db
    from .vision.collector import load_zones
    from .vision.detector import PersonDetector
    from .vision.zones import count_by_zone

    settings = get_settings()
    init_db()
    zones = load_zones()
    detector = PersonDetector(args.weights or settings.weights, settings.confidence)
    capture = cv2.VideoCapture(args.path)
    if not capture.isOpened():
        sys.exit(f"Не удалось открыть видео: {args.path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    every = max(1, int(round(fps * args.every)))
    print("Время, с  " + "  ".join(f"{zone.name:>12s}" for zone in zones) + "   Всего")
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % every == 0:
            height, width = frame.shape[:2]
            detections = detector.detect(frame)
            counts = count_by_zone(detections, zones, width, height, settings.anchor)
            print(f"{index / fps:8.1f}  " + "  ".join(f"{counts[zone.id]:12d}" for zone in zones)
                  + f"   {len(detections):5d}")
        index += 1
    capture.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m occupancy",
                                     description="Интеллектуальная система прогнозирования загруженности помещений")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="создать таблицы и зоны по умолчанию").set_defaults(func=cmd_init_db)

    serve = sub.add_parser("serve", help="запустить веб-сервис")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--source", choices=["off", "demo", "video"], help="источник подсчётов на этот запуск")
    serve.add_argument("--open", action=argparse.BooleanOptionalAction, dest="open_browser", help="открыть браузер")
    serve.set_defaults(func=cmd_serve)

    preview = sub.add_parser("demo", help="показать прогноз в изолированной демо-базе")
    preview.add_argument("--open", action=argparse.BooleanOptionalAction, dest="open_browser", help="открыть браузер")
    preview.add_argument("--port", type=int, default=8000)
    preview.set_defaults(func=cmd_demo)

    office = sub.add_parser("office", help="открыть эксперимент на одной камере без фонового сбора")
    office.add_argument("--open", action=argparse.BooleanOptionalAction, dest="open_browser", help="открыть браузер")
    office.add_argument("--port", type=int, default=8003)
    office.add_argument("--compare", action="store_true", help="открыть сравнение моделей и помещений")
    office.set_defaults(func=cmd_office)

    sample = sub.add_parser("sample", help="показать детекцию на тестовом видео в отдельной базе")
    sample.add_argument("--open", action=argparse.BooleanOptionalAction, dest="open_browser", help="открыть браузер")
    sample.add_argument("--port", type=int, default=8001)
    sample.set_defaults(func=cmd_sample)

    demo = sub.add_parser("demo-data", help="заполнить базу имитацией истории")
    demo.add_argument("--days", type=int, default=45)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--clear", action="store_true", help="удалить демо-записи вместо добавления")
    demo.set_defaults(func=cmd_demo_data)

    gym = sub.add_parser("import-gym", help="загрузить открытый набор Crowdedness at the Campus Gym (CSV)")
    gym.add_argument("path")
    gym.add_argument("--zone", default="Campus Gym")
    gym.add_argument("--capacity", type=int)
    gym.set_defaults(func=cmd_import_gym)

    train = sub.add_parser("train", help="сравнить модели, обучить лучшую и обновить прогноз")
    train.add_argument("--no-neural", action="store_true", help="не обучать нейросети (быстрее на процессоре)")
    train.add_argument("--only", nargs="+", help="имена моделей, например: weekly_profile gradient_boosting")
    train.set_defaults(func=cmd_train)

    sub.add_parser("forecast", help="пересчитать прогноз активной моделью").set_defaults(func=cmd_forecast)

    collect = sub.add_parser("collect", help="собирать подсчёты без веб-сервиса")
    collect.add_argument("--source", choices=["demo", "video"])
    collect.set_defaults(func=cmd_collect)

    video = sub.add_parser("count-video", help="проверить детектор на видеофайле")
    video.add_argument("path")
    video.add_argument("--every", type=float, default=1.0, help="шаг между кадрами, секунды")
    video.add_argument("--weights")
    video.set_defaults(func=cmd_count_video)
    return parser


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    args.func(args)
