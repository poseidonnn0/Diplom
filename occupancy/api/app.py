"""Веб-приложение: страницы интерфейса и JSON API."""
from __future__ import annotations

import asyncio
import hmac
import io
import logging
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy import select
from starlette.middleware.sessions import SessionMiddleware

from .. import analytics, decisions
from ..field.worker import Trials, friendly_error
from ..vision.zones import ZoneRect
from ..config import Settings, get_settings
from ..field.frames import SAMPLE
from ..db import SAMPLE_ZONES, init_db, session_scope
from ..forecast import service
from ..models import ModelRun, Observation, Setting, Zone
from ..store import data_bounds
from ..timeutil import floor_to, to_local, utcnow
from ..vision.collector import CollectorManager
from ..vision.zones import clamp_rect

log = logging.getLogger("occupancy.api")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_EXPORT_DAYS = 92


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    capacity: int = Field(ge=1, le=10000)
    color: str = Field(default="#0E4439", pattern=r"^#[0-9A-Fa-f]{6}$")
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 1.0
    y2: float = 1.0


class SourceIn(BaseModel):
    mode: str
    url: Optional[str] = None


class StationSampleIn(BaseModel):
    second: Literal[77, 92, 109]
    size: Literal[640, 1280]


class OfficeSampleIn(BaseModel):
    day: int = Field(ge=10, le=12)
    slot: int = Field(ge=0, le=95)


class TrainIn(BaseModel):
    compare: bool = False
    include_neural: bool = False
    quick: bool = False


class TrialIn(BaseModel):
    code: str = Field(max_length=60)
    minutes: int = Field(default=5, ge=1, le=60)
    seconds: int = Field(default=5, ge=1, le=900)
    zones: Optional[list[ZoneIn]] = Field(default=None, min_length=1, max_length=24)


class LayoutIn(BaseModel):
    threshold: float = Field(default=.50, ge=.05, le=.95)
    revision: int = Field(ge=0)
    zones: list[ZoneIn] = Field(min_length=1, max_length=24)


class HoursIn(BaseModel):
    start: int = Field(ge=0, le=23)
    end: int = Field(ge=1, le=24)


class PreviewIn(BaseModel):
    code: str = Field(default="sample", max_length=60)
    fraction: float = Field(default=0.33, ge=0, le=1)
    detect: bool = False
    live: bool = False


def zone_rect(body):
    if not body.name.strip():
        raise HTTPException(422, "Укажите название зоны")
    rect = clamp_rect(body.x1, body.y1, body.x2, body.y2)
    if (rect[2] - rect[0] < .01 or rect[3] - rect[1] < .01
            or not all(float("-inf") < v < float("inf") for v in (body.x1, body.y1, body.x2, body.y2))):
        raise HTTPException(422, "Ширина и высота зоны должны занимать хотя бы 1 % кадра")
    return rect


def zone_dict(zone: Zone) -> dict:
    return {
        "id": zone.id, "name": zone.name, "capacity": zone.capacity, "color": zone.color,
        "x1": zone.x1, "y1": zone.y1, "x2": zone.x2, "y2": zone.y2, "position": zone.position,
    }


def create_app(settings: Optional[Settings] = None, background: bool = True) -> FastAPI:
    """Собрать приложение. background=False отключает сборщик и планировщик (нужно в тестах)."""
    settings = settings or get_settings()
    admin_password = settings.admin_password or secrets.token_urlsafe(9)
    manager = CollectorManager(settings)
    trials = Trials(settings)
    training = {"state": "idle", "message": None, "started": None, "finished": None}
    training_lock = threading.Lock()
    editor_lock = threading.Lock()
    instance = secrets.token_urlsafe(12)
    login_lock = threading.Lock()
    research_lock = threading.Lock()

    async def forecast_loop() -> None:
        """Раз в минуту проверять, не начался ли новый шаг, и пересчитывать прогноз."""
        last_step = None
        while True:
            try:
                step = floor_to(utcnow(), settings.forecast_refresh_minutes)
                enabled = settings.record_counts or ":memory:" in settings.database_url
                if not enabled or manager.info()["mode"] == "off":
                    last_step = None
                elif step != last_step and training["state"] != "running":
                    written = await asyncio.to_thread(service.refresh_forecasts, settings)
                    last_step = step
                    if written:
                        log.info("Прогноз обновлён: %s точек", written)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Не удалось обновить прогноз")
            await asyncio.sleep(60)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        init_db()
        task = None
        if background:
            if settings.workspace == "local" and working_code():
                settings.confidence = layout(working_code())["threshold"]
            if not settings.admin_password:
                print(f"\n  Пароль администратора на этот запуск: {admin_password}\n"
                      "  Чтобы задать постоянный, укажите OCC_ADMIN_PASSWORD в файле .env\n", flush=True)
            manager.start()
            task = asyncio.create_task(forecast_loop())
        yield
        if task is not None:
            task.cancel()
        trials.close()
        manager.stop()

    app = FastAPI(title="Прогноз загруженности помещений", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
    app.add_middleware(SessionMiddleware, secret_key=settings.secret_key or secrets.token_urlsafe(32),
                       session_cookie=f"occ_session_{settings.workspace}", same_site="lax", max_age=12 * 3600)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=WEB_DIR / "templates")
    app.state.manager = manager
    app.state.trials = trials
    app.state.instance = instance
    app.state.local_login = None
    app.state.finish_show = None
    app.state.training = training
    app.state.admin_password = admin_password

    def is_admin(request: Request) -> bool:
        return bool(request.session.get("admin"))

    def require_admin(request: Request) -> None:
        if not is_admin(request):
            raise HTTPException(status_code=401, detail="Нужен вход администратора")

    def page(request: Request, name: str, **context) -> HTMLResponse:
        context.update({"admin": is_admin(request), "active": name, "workspace": settings.workspace,
                        "tz": settings.timezone, "freq": settings.freq_minutes,
                        "coverage": round(settings.interval_coverage * 100)})
        return templates.TemplateResponse(request, f"{name}.html", context)

    def get_zone(zone_id: int) -> Zone:
        with session_scope() as session:
            zone = session.get(Zone, zone_id)
            if zone is None:
                raise HTTPException(status_code=404, detail="Зона не найдена")
            return zone

    def parse_period(start: Optional[date], end: Optional[date], limit_days: int) -> tuple:
        today = to_local(utcnow(), settings.timezone).date()
        end = end or today
        start = start or end - timedelta(days=6)
        if start > end:
            raise HTTPException(status_code=422, detail="Начало периода позже конца")
        if (end - start).days + 1 > limit_days:
            raise HTTPException(status_code=422, detail=f"Период не длиннее {limit_days} дней")
        return start, end

    # ---------- страницы ----------
    @app.get("/", response_class=HTMLResponse)
    def dashboard_page(request: Request):
        return page(request, "dashboard")

    @app.get("/history", response_class=HTMLResponse)
    def history_page(request: Request):
        return page(request, "history")

    @app.get("/models", response_class=HTMLResponse)
    def models_page(request: Request):
        return page(request, "models")

    @app.get("/office", response_class=HTMLResponse)
    def office_page(request: Request):
        return page(request, "office", can_finish=app.state.finish_show is not None)

    @app.get("/comparison", response_class=HTMLResponse)
    def comparison_page(request: Request):
        return page(request, "comparison", can_finish=app.state.finish_show is not None)

    @app.get("/api/experiment/comparison")
    def comparison_report():
        from ..robust_check import display_report

        return JSONResponse(display_report(), headers={"Cache-Control": "no-store"})

    @app.get("/api/experiment/office")
    def office_report():
        # Один и тот же числовой отчёт во всех режимах, без обращения к камере и рабочей БД.
        return FileResponse(WEB_DIR / "static/edinburgh.json", media_type="application/json",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/guide", response_class=HTMLResponse)
    def guide_page(request: Request):
        return page(request, "guide")

    @app.get("/admin/tests", response_class=HTMLResponse)
    def trials_page(request: Request):
        if not is_admin(request):
            return page(request, "login", error=None, target="/admin/tests")
        return page(request, "trials")

    @app.get("/admin", response_class=HTMLResponse)
    def admin_page(request: Request):
        if not is_admin(request):
            return page(request, "login", error=None)
        return page(request, "admin")

    @app.post("/admin/login")
    async def admin_login(request: Request):
        form = await request.form()
        password = str(form.get("password", ""))
        if hmac.compare_digest(password.encode(), admin_password.encode()):
            request.session["admin"] = True
            return RedirectResponse("/admin/tests" if form.get("target") == "/admin/tests" else "/admin", status_code=303)
        return page(request, "login", error="Неверный пароль",
                    target="/admin/tests" if form.get("target") == "/admin/tests" else "/admin")

    @app.post("/admin/local")
    def local_login(request: Request, body: dict):
        with login_lock:
            token = app.state.local_login
            if (not token or not request.client or request.client.host != "127.0.0.1"
                    or not hmac.compare_digest(str(body.get("token", "")).encode(), token.encode())):
                raise HTTPException(401, "Ссылка истекла. Используйте пароль из окна запуска")
            app.state.local_login = None
        request.session["admin"] = True
        return {"ok": True}

    @app.post("/admin/logout")
    def admin_logout(request: Request):
        request.session.clear()
        return RedirectResponse("/", status_code=303)

    # ---------- открытое API ----------
    @app.get("/api/health")
    def health():
        return {"status": "ok", "time": utcnow().isoformat(), "instance": instance}

    @app.get("/api/overview")
    def api_overview():
        with session_scope() as session:
            return analytics.overview(session, settings, manager.info(), utcnow())

    @app.get("/api/peaks")
    def api_peaks(threshold: int = Query(85, ge=25, le=100), upper: bool = False):
        with session_scope() as session:
            return decisions.peaks(session, settings, manager.info(), utcnow(), threshold=threshold, upper=upper)

    @app.get("/api/visit")
    def api_visit(group: int = Query(1, ge=1, le=10000), minutes: int = Query(60, ge=15, le=360),
                  zone_id: Optional[int] = None, preference: str = Query("quiet", pattern="^(quiet|soon)$"),
                  earliest: int = Query(0, ge=0, le=1439), latest: int = Query(1440, ge=1, le=1440)):
        if earliest >= latest:
            raise HTTPException(422, "Укажите начало раньше окончания")
        if zone_id is not None:
            get_zone(zone_id)
        with session_scope() as session:
            return decisions.visit(session, settings, manager.info(), utcnow(), group=group, minutes=minutes,
                                   preference=preference, zone_id=zone_id, earliest=earliest, latest=latest)

    @app.get("/api/zones/{zone_id}/audit")
    def api_audit(zone_id: int, horizon: int = Query(4), days: int = Query(7, ge=1, le=30)):
        if horizon not in service.KEEP_HORIZONS[1:]:
            raise HTTPException(422, "Выберите один из контрольных горизонтов")
        zone = get_zone(zone_id)
        with session_scope() as session:
            return decisions.audit(session, zone, settings, utcnow(), horizon, days)

    @app.get("/api/zones")
    def api_zones():
        with session_scope() as session:
            return [zone_dict(zone) for zone in analytics.active_zones(session)]

    @app.get("/api/zones/{zone_id}/timeline")
    def api_timeline(zone_id: int, back_hours: int = Query(12, ge=1, le=72)):
        zone = get_zone(zone_id)
        with session_scope() as session:
            return analytics.timeline(session, zone, settings, utcnow(), back_hours)

    @app.get("/api/zones/{zone_id}/week")
    def api_week(zone_id: int, weeks: int = Query(8, ge=1, le=52)):
        zone = get_zone(zone_id)
        with session_scope() as session:
            return analytics.weekly_heatmap(session, zone, settings, utcnow(), weeks)

    @app.get("/api/history")
    def api_history(start: Optional[date] = None, end: Optional[date] = None):
        start, end = parse_period(start, end, 366)
        with session_scope() as session:
            data = analytics.history(session, settings, start, end)
        data.update({"start": start.isoformat(), "end": end.isoformat()})
        return data

    @app.get("/api/export")
    def api_export(start: Optional[date] = None, end: Optional[date] = None, provenance: bool = False,
                   step: int = Query(1, ge=1, le=1440), format: str = Query("xlsx", pattern="^(xlsx|csv)$")):
        start, end = parse_period(start, end, MAX_EXPORT_DAYS)
        with session_scope() as session:
            frame = analytics.export_frame(session, settings, start, end, step)
        if frame.empty:
            raise HTTPException(status_code=404, detail="За этот период данных нет")
        if provenance:
            frame["Источник"] = settings.workspace
        # Произвольное имя зоны должно открываться в электронной таблице как текст.
        frame["Зона"] = frame["Зона"].map(
            lambda s: "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s)
        name = f"occupancy_{start.isoformat()}_{end.isoformat()}.{format}"
        headers = {"Content-Disposition": f'attachment; filename="{name}"'}
        if format == "csv":
            body = frame.to_csv(index=False).encode("utf-8-sig")  # BOM, чтобы Excel правильно показал кириллицу
            return Response(body, media_type="text/csv; charset=utf-8", headers=headers)
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False, sheet_name="Посещаемость")
        return Response(buffer.getvalue(), headers=headers,
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    @app.get("/api/experiment/visits")
    def api_visit_check(model: str = "adaptive", minutes: int = Query(60, ge=15, le=360),
                        start: int = Query(8, ge=0, le=23), end: int = Query(22, ge=1, le=24),
                        period: Optional[int] = None, cautious: bool = True):
        import json
        from ..visit_check import REPORT, assess

        try:
            return assess(json.loads(REPORT.read_text(encoding="utf-8")), model, minutes,
                          start, end, period, cautious)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/admin/experiment/csv", dependencies=[Depends(require_admin)])
    async def api_custom_data(request: Request, inspect: bool = True, zone: int = Query(0, ge=0, le=49),
                              end: Optional[date] = None, quick: bool = True, compare: bool = False):
        from ..csv_experiment import LIMIT, calculate, inspect_csv

        if request.headers.get("content-type", "").split(";")[0] != "text/csv":
            raise HTTPException(415, "Передайте текстовый CSV в UTF-8")
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload) + len(chunk) > LIMIT:
                raise HTTPException(413, "Размер CSV должен быть не больше 8 МБ")
            payload.extend(chunk)

        def process():
            if not research_lock.acquire(blocking=False):
                raise HTTPException(409, "Дождитесь завершения предыдущего эксперимента")
            try:
                if inspect:
                    return inspect_csv(payload, settings.timezone)
                return calculate(payload, settings.timezone, zone, end, quick, compare)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            finally:
                research_lock.release()

        answer = await asyncio.to_thread(process)
        return JSONResponse(answer, headers={"Cache-Control": "no-store"})

    @app.post("/api/admin/experiment/office/finish", dependencies=[Depends(require_admin)])
    def api_finish_office(request: Request):
        if app.state.finish_show is None:
            raise HTTPException(404, "Остановка доступна только в отдельном запуске для показа")
        if (not request.client or request.client.host != "127.0.0.1"
                or request.headers.get("X-Prostor-Action") != "finish-office"):
            raise HTTPException(403, "Завершить показ можно на компьютере с приложением")
        app.state.finish_show()
        return {"ok": True}

    @app.post("/api/admin/experiment/office/frames", dependencies=[Depends(require_admin)])
    def api_office_frames(body: OfficeSampleIn):
        from ..edinburgh_preview import inspect_slot

        if not research_lock.acquire(blocking=False):
            raise HTTPException(409, "Дождитесь завершения предыдущей проверки")
        try:
            data = inspect_slot(body.day, body.slot)
            return JSONResponse(data, headers={"Cache-Control": "no-store, private"})
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except (ImportError, OSError) as exc:
            raise HTTPException(503, "Проверьте установку видеомодуля и доступ к архиву") from exc
        finally:
            research_lock.release()

    @app.post("/api/admin/experiment/office", dependencies=[Depends(require_admin)])
    def api_office_replay():
        from ..edinburgh_check import verify

        if not research_lock.acquire(blocking=False):
            raise HTTPException(409, "Дождитесь завершения предыдущего расчёта")
        try:
            return verify()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            research_lock.release()

    @app.post("/api/admin/experiment/station/frames", dependencies=[Depends(require_admin)])
    def api_station_frames(body: StationSampleIn):
        from ..station_preview import inspect

        if not research_lock.acquire(blocking=False):
            raise HTTPException(409, "Дождитесь завершения предыдущей проверки")
        try:
            result = inspect(body.second, body.size)
            return JSONResponse(result, headers={"Cache-Control": "no-store, private"})
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except (ImportError, OSError) as exc:
            raise HTTPException(503, "Проверьте установку видеомодуля и доступ к архиву") from exc
        finally:
            research_lock.release()

    @app.post("/api/admin/experiment/comparison", dependencies=[Depends(require_admin)])
    def api_comparison_replay():
        from ..robust_check import verify

        if not research_lock.acquire(blocking=False):
            raise HTTPException(409, "Дождитесь завершения предыдущего расчёта")
        try:
            return verify()
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(422, "Проверьте локальные суммы и версию отчёта") from exc
        finally:
            research_lock.release()

    @app.post("/api/admin/experiment/check", dependencies=[Depends(require_admin)])
    def api_replay(period: int = Query(7, ge=0, le=7), refit: bool = False):
        from ..replay import verify

        if not research_lock.acquire(blocking=False):
            raise HTTPException(409, "Расчёт уже запущен. Дождитесь результата")
        try:
            return verify(period, refit)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            research_lock.release()

    @app.get("/api/models")
    def api_models():
        with session_scope() as session:
            batch = session.scalar(select(ModelRun.batch).order_by(ModelRun.id.desc()).limit(1))
            runs = session.scalars(select(ModelRun).where(ModelRun.batch == batch).order_by(ModelRun.id)).all() if batch else []
            first, last, total = data_bounds(session)
            return {
                "trained": to_local(runs[0].created_at, settings.timezone).strftime("%d.%m.%Y %H:%M") if runs else None,
                "freq_minutes": settings.freq_minutes,
                "horizon_steps": settings.horizon_steps,
                "coverage_target": settings.interval_coverage,
                "runs": [{"name": run.name, "title": run.title, "active": run.active, "metrics": run.metrics} for run in runs],
                "data": {
                    "sources": list(session.scalars(select(Observation.source).distinct())),
                    "rows": total,
                    "start": to_local(first, settings.timezone).strftime("%d.%m.%Y") if first else None,
                    "end": to_local(last, settings.timezone).strftime("%d.%m.%Y") if last else None,
                },
                "training": dict(training),
            }

    # ---------- администрирование ----------
    @app.get("/api/admin/status", dependencies=[Depends(require_admin)])
    def api_status():
        info = manager.info()
        if info.get("last_update") is not None:
            info["last_update"] = to_local(info["last_update"], settings.timezone).strftime("%H:%M:%S")
        with session_scope() as session:
            schedule = decisions.hours(session, settings)
        info.pop("url", None)
        if info.get("error"):
            info["error"] = "Не удалось обработать источник. Проверьте соединение и локальные веса детектора."
        info["working_code"] = working_code()
        return {"source": info, "training": dict(training), "hours": schedule,
                "temporary": ":memory:" in settings.database_url, "recording": settings.record_counts,
                "anchor": settings.anchor, "options": trials.options(), "test": trials.info()}

    @app.put("/api/admin/hours", dependencies=[Depends(require_admin)])
    def api_hours(body: HoursIn):
        if settings.workspace == "demo" or body.start >= body.end:
            raise HTTPException(422, "Проверьте границы рабочего дня. В демо они заданы генератором")
        with session_scope() as session:
            session.merge(Setting(key="hours", value=body.model_dump()))
        return body.model_dump()

    def working_code():
        if settings.workspace == "demo":
            return None
        url = manager.config()["url"]
        if url in ("data/samples/test_video.mp4", str(SAMPLE)):
            return "sample"
        return "configured" if url == settings.video_url else None

    def layout(code):
        if code not in trials.video.options:
            raise HTTPException(422, "Неизвестный видеовход")
        with session_scope() as session:
            stored = session.get(Setting, f"layout:{code}")
            active = code == working_code()
            revision = stored.value["revision"] if stored else 0
            if stored and not active:
                zones = stored.value["zones"]
            elif not active and code == "sample":
                zones = SAMPLE_ZONES
            elif not active:
                zones = [ZoneIn(name="Весь кадр", capacity=10, color="#26D2AE").model_dump()]
            else:
                zones = [ZoneIn(**zone_dict(z)).model_dump() for z in analytics.active_zones(session)]
            threshold = stored.value.get("threshold", settings.confidence) if stored else settings.confidence
            return {"zones": zones, "revision": revision, "active": active, "threshold": threshold,
                    "live": active and manager.info()["mode"] == "video"}

    @app.get("/api/admin/layout/{code}", dependencies=[Depends(require_admin)])
    def api_layout(code: str):
        return layout(code)

    @app.put("/api/admin/layout/{code}", dependencies=[Depends(require_admin)])
    def api_save_layout(code: str, body: LayoutIn):
        with editor_lock:
            previous = layout(code)
            if trials.info()["running"]:
                raise HTTPException(409, "Завершите тест, чтобы изменить разметку")
            if body.revision != previous["revision"]:
                raise HTTPException(409, "Схема уже обновлена. Загрузите её заново")
            clean = []
            for item in body.zones:
                item.name = item.name.strip()
                item.x1, item.y1, item.x2, item.y2 = zone_rect(item)
                clean.append(item.model_dump())
            if len({z["name"].casefold() for z in clean}) != len(clean):
                raise HTTPException(422, "Названия зон должны отличаться")
            if clean == previous["zones"] and body.threshold == previous["threshold"]:
                return previous
            data = {"zones": clean, "revision": body.revision + 1, "threshold": body.threshold}
            active = previous["active"]
            with training_lock:
                if active and training["state"] == "running":
                    raise HTTPException(409, "Дождитесь окончания обучения")
                if previous["live"]:
                    manager.stop()
                try:
                    with session_scope() as session:
                        if active:
                            # При движении границ меняется сам объект учёта. У старых данных остаётся свой id.
                            from sqlalchemy import update
                            old = analytics.active_zones(session)
                            if session.scalar(select(Observation.id).where(Observation.source != "video").limit(1)):
                                raise HTTPException(409, "Выберите отдельную рабочую базу для видеовхода")
                            geometry = ("x1", "x2", "y1", "y2")
                            changed = (body.threshold != previous["threshold"] or len(old) != len(clean) or any(
                                any(getattr(z, k) != new[k] for k in geometry) for z, new in zip(old, clean)))
                            for z in old:
                                z.name = f"Архив {z.id} — {z.name}"[:80]
                                z.active = not changed
                            session.flush()
                            if changed:
                                session.execute(update(ModelRun).values(active=False))
                                for pos, props in enumerate(clean):
                                    session.add(Zone(position=pos, **props))
                            else:
                                for z, props in zip(old, clean):
                                    z.name, z.capacity, z.color = props["name"], props["capacity"], props["color"]
                        session.merge(Setting(key=f"layout:{code}", value=data))
                    if active:
                        settings.confidence = body.threshold
                finally:
                    if previous["live"]:
                        manager.start()
            return layout(code)

    @app.post("/api/admin/preview", dependencies=[Depends(require_admin)])
    def api_preview(body: PreviewIn):
        try:
            if body.live:
                if body.code != working_code():
                    raise ValueError("Активна другая камера")
                frame = getattr(manager.collector, "latest_preview", None)
                if frame is None:
                    state = manager.info()["state"]
                    if state in ("starting", "running"):
                        return JSONResponse({"pending": True}, status_code=202, headers={"Cache-Control": "no-store"})
                    if state == "stopped":
                        raise ValueError("Показ остановлен в разделе «Сбор данных»")
                    raise ValueError("Нет кадра. Проверьте источник и наличие весов YOLO")
            else:
                frame = trials.video.preview(body.code, body.fraction, body.detect)
            return JSONResponse(frame, headers={"Cache-Control": "no-store"})
        except Exception as exc:
            raise HTTPException(422, friendly_error(exc)) from exc

    @app.get("/api/admin/trials", dependencies=[Depends(require_admin)])
    def api_trial_state(frame: bool = False):
        return JSONResponse(trials.info(frame), headers={"Cache-Control": "no-store"})

    @app.post("/api/admin/trials", dependencies=[Depends(require_admin)])
    def api_trial_start(body: TrialIn):
        with editor_lock:
            return start_trial(body)

    def start_trial(body: TrialIn):
        if body.code == "configured" and manager.info()["mode"] == "video":
            raise HTTPException(409, "Остановите показ рабочего источника перед отдельным тестом камеры")
        if body.zones is not None:
            zones = [ZoneRect(i, z.name, *zone_rect(z), z.capacity, z.color) for i, z in enumerate(body.zones)]
        else:
            with session_scope() as session:
                zones = [ZoneRect.from_row(z) for z in analytics.active_zones(session)]
            if body.code in trials.video.options:
                zones = [ZoneRect(i, **z) for i, z in enumerate(layout(body.code)["zones"])]
        try:
            threshold = layout(body.code)["threshold"] if body.code in trials.video.options else None
            return trials.start(body.code, body.minutes, body.seconds, zones, threshold)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409 if isinstance(exc, RuntimeError) else 422, str(exc)) from exc

    @app.post("/api/admin/trials/stop", dependencies=[Depends(require_admin)])
    def api_trial_stop():
        return trials.stop()

    @app.delete("/api/admin/trials", dependencies=[Depends(require_admin)])
    def api_trial_clear():
        try:
            return trials.clear()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.put("/api/admin/source", dependencies=[Depends(require_admin)])
    def api_source(body: SourceIn):
        try:
            with editor_lock:
                state = trials.info()
                if body.mode == "video" and state["running"] and state["code"] == "configured":
                    raise HTTPException(409, "Завершите проверку рабочего источника перед подключением")
                configured = manager.set_config(body.mode, body.url)
            # Пользовательский адрес может содержать пароль и в браузере не нужен.
            return {"mode": configured["mode"], "url": configured["url"] if configured["url"].isdecimal() else None}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/admin/sample.mp4", dependencies=[Depends(require_admin)])
    def api_sample():
        if not SAMPLE.is_file():
            raise HTTPException(404, "Тестовый ролик не найден")
        return FileResponse(SAMPLE, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.get("/api/admin/frame.jpg", dependencies=[Depends(require_admin)])
    def api_frame():
        collector = manager.collector
        jpeg = getattr(collector, "last_jpeg", None)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="Кадров пока нет")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def legacy_zone_edit(session):
        # Старое API подходит для подготовки пустой базы. Существующие ряды
        # версионируются через редактор схемы целиком.
        if (training["state"] == "running" or manager.collector is not None
                or trials.info()["running"] or session.scalar(select(Observation.id).limit(1))
                or session.scalar(select(Setting.key).where(Setting.key.like("layout:%")).limit(1))):
            raise HTTPException(409, "Используйте редактор схемы, чтобы сохранить историю старых границ")

    @app.post("/api/admin/zones", dependencies=[Depends(require_admin)])
    def api_zone_create(body: ZoneIn):
        with editor_lock, session_scope() as session:
            legacy_zone_edit(session)
            if session.scalar(select(Zone).where(Zone.name == body.name)) is not None:
                raise HTTPException(status_code=409, detail="Зона с таким названием уже есть")
            x1, y1, x2, y2 = zone_rect(body)
            position = len(session.scalars(select(Zone.id)).all())
            zone = Zone(name=body.name, capacity=body.capacity, color=body.color,
                        x1=x1, y1=y1, x2=x2, y2=y2, position=position)
            session.add(zone)
            session.flush()
            return zone_dict(zone)

    @app.put("/api/admin/zones/{zone_id}", dependencies=[Depends(require_admin)])
    def api_zone_update(zone_id: int, body: ZoneIn):
        with editor_lock, session_scope() as session:
            legacy_zone_edit(session)
            zone = session.get(Zone, zone_id)
            if zone is None:
                raise HTTPException(status_code=404, detail="Зона не найдена")
            clash = session.scalar(select(Zone).where(Zone.name == body.name, Zone.id != zone_id))
            if clash is not None:
                raise HTTPException(status_code=409, detail="Зона с таким названием уже есть")
            zone.name, zone.capacity, zone.color = body.name, body.capacity, body.color
            zone.x1, zone.y1, zone.x2, zone.y2 = zone_rect(body)
            return zone_dict(zone)

    @app.delete("/api/admin/zones/{zone_id}", dependencies=[Depends(require_admin)])
    def api_zone_delete(zone_id: int):
        """Зона скрывается, а не удаляется: накопленная по ней история остаётся в базе."""
        with editor_lock, session_scope() as session:
            legacy_zone_edit(session)
            zone = session.get(Zone, zone_id)
            if zone is None:
                raise HTTPException(status_code=404, detail="Зона не найдена")
            zone.active = False
            zone.name = f"{zone.name} (архив {zone.id})"[:80]
        return {"ok": True}

    @app.post("/api/admin/train", dependencies=[Depends(require_admin)])
    def api_train(body: TrainIn):
        if settings.workspace == "sample":
            raise HTTPException(422, "Короткий ролик не подходит для обучения. Выберите «Свой CSV»")
        with training_lock:
            if training["state"] == "running":
                raise HTTPException(status_code=409, detail="Обучение уже идёт")
            training.update({"state": "running", "message": "Сравниваю модели на истории",
                             "started": to_local(utcnow(), settings.timezone).strftime("%H:%M:%S"), "finished": None})

        def job() -> None:
            try:
                def progress(message):
                    training["message"] = message

                result = service.train(settings, include_neural=body.include_neural,
                                       only=service.QUICK_MODELS if body.quick and not body.compare else None,
                                       report=progress, compare=body.compare)
                service.refresh_forecasts(settings)
                training.update({"state": "done", "message": f"Выбрана по MAE на валидации: {service.model_titles()[result['best']]}"})
            except Exception as exc:
                log.exception("Обучение не удалось")
                training.update({"state": "error", "message": str(exc)})
            finally:
                training["finished"] = to_local(utcnow(), settings.timezone).strftime("%H:%M:%S")

        threading.Thread(target=job, daemon=True, name="training").start()
        return dict(training)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    return app
