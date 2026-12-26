from datetime import datetime, timezone
import threading
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from occupancy.api.app import create_app
from occupancy.config import Settings
from occupancy.db import session_scope
from occupancy.field.counters import Channel, bordeaux, orleans, stamp
from occupancy.field.frames import video_options
from occupancy.field.storage import MAX_ROWS, MemorySeries, Reading
from occupancy.field.worker import Trials, readings_for_points
from occupancy.models import Observation
from occupancy.vision.zones import ZoneRect


def reading(ts, value=0):
    return Reading("one", "зал", ts, value, 16, "operator_time")


def test_test_buffer_is_volatile_bounded_and_ignores_repeats(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = MemorySeries()
    assert s.add([reading(300)], 300) == 1
    assert s.add([reading(300), reading(290)], 360) == 0
    for i in range(301, 301 + MAX_ROWS):
        s.add([reading(i, 1)], i)
    values = s.summary()[0]["values"]
    assert len(s.rows) == MAX_ROWS == 720
    assert values[0] == [301, 1, "ok"] and len(values) == MAX_ROWS
    totals, = s.statistics()
    assert totals["min"] == 0 and totals["max"] == 1
    assert totals["n"] == s.total == MAX_ROWS + 1
    assert totals["mean"] == round(720 / 721, 4)
    assert s.skipped == 2
    with pytest.raises(ValueError):
        s.add([reading(1100, 5), reading(1200, -1)], 1200)
    assert s.statistics() == [totals]
    with pytest.raises(ValueError):
        s.add([reading(2000)], 1200)
    assert not list(tmp_path.iterdir())


def test_timestamps_binding_and_counter_checks():
    now = int(datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc).timestamp())
    ts = "2026-12-24T11:00:00+01:00"
    assert stamp(ts, now, 30) == now
    for bad in ("2026-12-24T09:59:00Z", "2026-12-24T10:00:00", "2026-12-24T12:00:00Z"):
        with pytest.raises(ValueError):
            stamp(bad, now, 30)
    row = dict(fmizonnum=14, datemiseajour=ts, fmicourante=10, fmizonmax=20, entree=20, sortie=10)
    assert bordeaux(now, lambda url: {"results": [row]})[0].quality == "ok"
    row["sortie"] = 11
    assert bordeaux(now, lambda url: {"results": [row]})[0].quality == "balance_mismatch"
    row["sortie"] = False
    with pytest.raises(ValueError):
        bordeaux(now, lambda url: {"results": [row]})
    meta = {"metas": {"default": {"data_processed": ts}}}
    facility = {"id_equipement": "8d3a4dc0-be96-4fb5-89b3-6a72242618a4",
                "frequentation_instantanee": 0, "frequentation_maximale": 160}
    value = orleans(now, lambda uri: [facility] if "exports" in uri else meta)[0]
    assert value.value == 0 and value.time_basis == "publication_time"
    facility["id_equipement"] = "another"
    with pytest.raises(ValueError):
        orleans(now, lambda uri: [facility] if "exports" in uri else meta)


def test_temporary_modes_never_use_private_camera():
    for workspace in ("sample", "demo"):
        assert "configured" not in video_options(Settings(workspace=workspace, video_url="0"))
    current = Trials(Settings(workspace="local", video_url="rtsp://user:secret@example.invalid/cam"))
    assert "configured" in current.video.options
    assert "secret" not in str(current.options())
    assert "secret" not in str(current.info())


def test_overlapping_zones_count_once():
    zones = [ZoneRect(1, "А", 0, 0, .75, 1), ZoneRect(2, "Б", .1, .2, .9, .8)]
    result = readings_for_points(zones, [dict(x=.5, y=.5), dict(x=.85, y=.5), dict(x=.95, y=.4)], 10, "clip")
    assert [r.value for r in result] == [1, 1]
    assert [r.value for r in readings_for_points(zones[::-1], [dict(x=.5, y=.5)], 10, "clip")] == [1, 0]


def test_stop_cancels_inflight_sample_and_cannot_start_twice():
    entered, release = threading.Event(), threading.Event()

    def fake(ts):
        entered.set()
        release.wait(5)
        return [reading(ts)]

    trials = Trials(Settings(), [Channel("local", "Тест", "", 50, fake, "")])
    assert not trials.info()["running"]
    with pytest.raises(ValueError):
        trials.start("local", 61, 4, [])
    trials.start("local", 1, 1, [])
    try:
        assert entered.wait(2)
        assert trials.info()["seconds"] == 50
        with pytest.raises(RuntimeError):
            trials.start("local", 2, 10, [])
        with pytest.raises(RuntimeError):
            trials.clear()
        trials.stop()
    finally:
        release.set()
        trials.close()
    assert not trials.info()["running"]
    assert not trials.info()["rows"]
    digest = trials.info()["report"]
    assert digest["end_reason"] == "stopped"
    assert digest["interrupted"] == 1 and digest["with_new_data"] == 0
    assert trials.clear()["state"] == "off"
    assert trials.info()["report"] is None
    with pytest.raises(ValueError, match="обновятся"):
        trials.start("local", 1, 1, [])


def test_admin_test_api_no_external_connections_or_db_rows(env, monkeypatch):
    app = create_app(env, background=False)
    called = []

    def receive(ts):
        called.append(ts)
        return [reading(ts, 7)]

    app.state.trials.counters = {"fake": Channel("fake", "Тест", "", 15, receive, "")}
    with TestClient(app) as client:
        endpoints = [("GET", "/api/admin/status"), ("GET", "/api/admin/trials"),
                     ("POST", "/api/admin/trials/stop"), ("DELETE", "/api/admin/trials"),
                     ("GET", "/api/admin/sample.mp4"), ("GET", "/api/admin/layout/sample"),
                     ("PUT", "/api/admin/layout/sample"), ("POST", "/api/admin/preview")]
        for method, path in endpoints:
            assert client.request(method, path).status_code == 401
        client.post("/admin/login", data={"password": "secret"})
        assert client.get("/admin/tests").status_code == 200
        assert client.get("/api/admin/status").json()["test"]["state"] == "off"
        assert not called
        for props in ({"code": "fake", "minutes": 0}, {"code": "fake", "seconds": 0},
                      {"code": "https://example.invalid/"}, {"code": "fake", "minutes": 61}):
            assert client.post("/api/admin/trials", json=props).status_code == 422
        assert not called
        assert client.post("/api/admin/trials", json={"code": "fake", "minutes": 1}).status_code == 200
        for _ in range(100):
            if app.state.trials.info()["rows"]:
                break
            time.sleep(.01)
        assert client.get("/api/admin/trials").json()["series"][0]["values"][0][1] == 7
        client.post("/api/admin/trials/stop")
        app.state.trials.close()
        report = client.get("/api/admin/trials").json()["report"]
        assert report["with_new_data"] == report["attempts"] == 1
        assert report["readings"] == 1 and report["statistics"][0]["mean"] == 7
        assert report["layout"] is None and "values" not in str(report)
        cleared = client.delete("/api/admin/trials").json()
        assert cleared["rows"] == 0 and cleared["report"] is None
        with session_scope() as session:
            assert session.scalar(select(func.count(Observation.id))) == 0
    assert len(called) == 1


def test_summary_deliberately_omits_camera_uri_and_images(monkeypatch):
    settings = Settings(workspace="local", video_url="rtsp://user:secret@example.invalid/cam")
    trials = Trials(settings)
    zone = ZoneRect(0, "Окно", 0., .25, .9, .85)

    def offline(video):
        raise ValueError("Не удалось подключиться")

    monkeypatch.setattr("occupancy.field.worker.open_video", offline)
    trials.start("configured", 1, 5, [zone], .27)
    try:
        for _ in range(100):
            if trials.info()["report"]["failed"]:
                break
            time.sleep(.01)
    finally:
        trials.close()
    report = trials.info()["report"]
    assert report["layout"]["threshold"] == .27
    assert report["layout"]["zones"][0]["y1"] == .25
    assert report["failed"] == 1 and report["statistics"] == []
    assert report["page"] == ""
    assert all(x not in str(report) for x in ("rtsp", "secret", "image", "frame", "example.invalid"))
    assert trials.clear()["report"] is None


def test_layout_consistency_and_isolation(env):
    env.workspace = "demo"
    with TestClient(create_app(env, background=False)) as client:
        client.post("/admin/login", data={"password": "secret"})
        live = client.get("/api/zones").json()
        url = "/api/admin/layout/sample"
        layout = client.get(url).json()
        assert not layout["active"]
        layout["threshold"] = .21
        layout["zones"][0].update(name="Справа", x1=.71, x2=.93)
        changed = client.put(url, json=layout).json()
        assert changed["revision"] == 1
        assert changed["threshold"] == .21
        assert client.put(url, json=layout).status_code == 409
        assert client.get("/api/zones").json() == live
        assert client.get("/api/admin/layout/intel-aisle").json()["revision"] == 0
        assert client.put(url, json={**changed, "zones": []}).status_code == 422
        assert client.put(url, json={**changed, "threshold": .99}).status_code == 422
        changed["zones"][0]["name"] = changed["zones"][1]["name"]
        assert client.put(url, json=changed).status_code == 422
        changed["zones"][0].update(name="Пусто", y1=.24, y2=.24)
        assert client.put(url, json=changed).status_code == 422


def test_geometry_change_starts_new_time_series(env):
    from occupancy.vision.collector import save_observations
    from occupancy.timeutil import utcnow

    app = create_app(env, background=False)
    with TestClient(app) as client:
        client.post("/admin/login", data={"password": "secret"})
        first = client.get("/api/zones").json()[0]
        save_observations([(utcnow(), first["id"], 3, 10)], "video")
        url = "/api/admin/layout/sample"
        layout = client.get(url).json()
        assert layout["active"]
        layout["zones"][0]["x1"] = .03
        assert client.put(url, json=layout).status_code == 200
        assert first["id"] not in [z["id"] for z in client.get("/api/zones").json()]
        assert client.get("/api/overview").json()["total"] is None
        with session_scope() as session:
            assert session.scalar(select(Observation.count)) == 3


def test_sdc_stream_has_a_bound_and_closes_after_one_frame(env, monkeypatch):
    import numpy as np
    from occupancy.field import frames
    from occupancy.field.worker import readings_for_points
    from occupancy.vision.zones import ZoneRect

    video = frames.VideoInput(env)
    room = video.options["mtu-sdc"]
    assert room.kind == "stream" and room.period == 60
    events = []
    class Stream:
        def release(self):
            events.append("closed")
    def open_camera(v):
        events.append("open")
        return Stream()
    now = [12345]
    monkeypatch.setattr(frames, "open_video", open_camera)
    monkeypatch.setattr(frames, "read_clip", lambda _: np.zeros((1, 1, 3), dtype=np.uint8))
    monkeypatch.setattr(frames.time, "time", lambda: now[0])
    first, ts = video.get_snapshot(room)
    now[0] += 30
    assert video.get_snapshot(room)[0] is first and events == ["open", "closed"]
    now[0] += 35
    with pytest.raises(ValueError, match="тот же кадр"):
        video.get_snapshot(room)
    assert events == ["open", "closed"] * 2
    rows = readings_for_points([ZoneRect(1, "Зал", 0., 0., 1., 1.)], [], ts, room.kind)
    assert rows[0].value == 0 and rows[0].time_basis == "reception_time"
    video.clear()
    assert video._snapshot is None
