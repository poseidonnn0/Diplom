import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from occupancy.api.app import create_app
from occupancy.forecast import service


@pytest.fixture()
def client(env):
    with TestClient(create_app(env, background=False)) as test_client:
        yield test_client


@pytest.fixture()
def admin(client):
    response = client.post("/admin/login", data={"password": "secret"}, follow_redirects=False)
    assert response.status_code == 303
    return client


@pytest.mark.parametrize("path", ["/", "/history", "/models", "/admin", "/admin/tests", "/guide"])
def test_pages_open(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert "Загруженность помещений" in response.text


def test_overview_without_data(client):
    data = client.get("/api/overview").json()
    assert [zone["name"] for zone in data["zones"]] == ["Первая зона", "Вторая зона", "Третья зона"]
    assert all(zone["count"] is None and zone["status"] == "unknown" for zone in data["zones"])
    assert data["total"] is None and data["capacity"] == 26 and data["model"] is None


def test_overview_timeline_and_week_with_data(client, zones, seeded):
    service.train(only=["weekly_profile"], include_neural=False)
    service.refresh_forecasts()
    overview = client.get("/api/overview").json()
    assert overview["model"]["title"] == "Типовой профиль недели"
    assert all(zone["count"] is not None for zone in overview["zones"])

    timeline = client.get(f"/api/zones/{zones[0].id}/timeline?back_hours=6").json()
    assert timeline["has_forecast"] and timeline["now_index"] == 24
    assert len(timeline["labels"]) == 24 + 96
    assert timeline["observed"][0] is not None and timeline["observed"][-1] is None
    assert timeline["forecast"][0] is None and timeline["forecast"][-1] is not None

    week = client.get(f"/api/zones/{zones[0].id}/week").json()
    assert len(week["cells"]) == 7 and len(week["cells"][0]) == 24
    assert client.get("/api/zones/999/timeline").status_code == 404


def test_history_and_export(client, seeded):
    history = client.get("/api/history").json()
    assert len(history["series"]) == 3 and history["step"] == 60
    assert len(history["labels"]) == len(history["series"][0]["values"]) == 7 * 24
    assert client.get("/api/history?start=2026-11-10&end=2026-11-01").status_code == 422

    csv = client.get("/api/export?format=csv&step=60")
    assert csv.status_code == 200 and "attachment" in csv.headers["content-disposition"]
    frame = pd.read_csv(io.BytesIO(csv.content))
    assert list(frame.columns) == ["Время", "Зона", "Людей", "Вместимость"] and len(frame) > 100

    xlsx = client.get("/api/export?format=xlsx&step=60")
    assert xlsx.status_code == 200
    assert len(pd.read_excel(io.BytesIO(xlsx.content))) == len(frame)
    assert client.get("/api/export?start=2020-01-01&end=2020-01-02").status_code == 404


def test_admin_api_requires_login(client):
    assert client.get("/api/admin/status").status_code == 401
    assert client.post("/api/admin/zones", json={"name": "Новая", "capacity": 5}).status_code == 401
    wrong = client.post("/admin/login", data={"password": "nope"})
    assert "Неверный пароль" in wrong.text
    assert client.get("/api/admin/status").status_code == 401


def test_zone_editing(admin):
    created = admin.post("/api/admin/zones", json={"name": "Переговорная", "capacity": 6,
                                                   "x1": 0.8, "y1": 0.9, "x2": 0.2, "y2": 0.1}).json()
    assert (created["x1"], created["y1"], created["x2"], created["y2"]) == (0.2, 0.1, 0.8, 0.9)
    assert admin.post("/api/admin/zones", json={"name": "Переговорная", "capacity": 6}).status_code == 409
    assert admin.post("/api/admin/zones", json={"name": "", "capacity": 0}).status_code == 422

    updated = admin.put(f"/api/admin/zones/{created['id']}", json={**created, "name": "Лаунж", "capacity": 12})
    assert updated.json()["name"] == "Лаунж" and updated.json()["capacity"] == 12

    assert admin.delete(f"/api/admin/zones/{created['id']}").json() == {"ok": True}
    assert "Лаунж" not in [zone["name"] for zone in admin.get("/api/zones").json()]


def test_source_settings(admin):
    status = admin.get("/api/admin/status").json()
    assert status["source"]["mode"] == "off" and status["source"]["state"] == "stopped"
    assert admin.put("/api/admin/source", json={"mode": "wrong"}).status_code == 422
    assert admin.put("/api/admin/source", json={"mode": "off", "url": "0"}).json() == {"mode": "off", "url": "0"}


def test_models_endpoint(client, seeded):
    empty = client.get("/api/models").json()
    assert empty["runs"] == [] and empty["data"]["rows"] > 0
    service.train(only=["seasonal_naive", "weekly_profile"], include_neural=False)
    runs = client.get("/api/models").json()["runs"]
    assert {run["name"] for run in runs} == {"seasonal_naive", "weekly_profile"}
    assert sum(run["active"] for run in runs) == 1



def test_demo_cannot_replace_video_and_public_errors_are_redacted(admin, zones, seeded):
    from occupancy.analytics import overview
    from occupancy.db import session_scope
    from occupancy.timeutil import utcnow
    from occupancy.config import get_settings

    conflict = admin.put("/api/admin/source", json={"mode": "video"})
    assert conflict.status_code == 422
    with session_scope() as session:
        payload = overview(session, get_settings(), {"error": "private-url"}, utcnow())
    assert "private-url" not in str(payload)



def test_archived_experiment_has_independent_selection_and_test(client):
    data = client.get("/static/gym.json").json()
    assert len(data["windows"]) == 8
    assert all(a["end"] < b["start"] for a, b in zip(data["windows"], data["windows"][1:]))
    for window in data["windows"]:
        assert window["start"] < window["selection_start"] < window["calibration_start"] < window["test_start"]
        scores = window["models"]
        assert {"lstm", "gru", "weekly_profile", "seasonal_naive", "gradient_boosting", "horizon_blend",
                "adaptive", "scaled_profile", "sarima", "tcn", "transformer", "calendar_boost",
                "context_boost"} == set(scores)
        assert len(window["actual"]) == 7 and all(len(r) == 96 for r in window["actual"])
        assert all(len(m["radii"]) == 96 and len(m["traces"]) == 7 for m in scores.values())
        assert window["selected"] == min(scores, key=lambda name: scores[name]["selection_mae"])
        assert len({m["pairs"] for m in scores.values()}) == 1
        assert all(0 <= m["coverage"] <= 1 for m in scores.values())


def test_launch_modes_are_isolated(monkeypatch, tmp_path):
    import uvicorn
    from occupancy import cli, config, db

    monkeypatch.chdir(tmp_path)
    # Команды выставляют переменные запуска. Исключаем влияние на остальные тесты.
    for key in ("WORKSPACE", "SOURCE", "RECORD_COUNTS", "VIDEO_LOOP", "ARTIFACTS_DIR", "WEIGHTS"):
        monkeypatch.setenv("OCC_" + key, "false" if key in {"RECORD_COUNTS", "VIDEO_LOOP"} else "")
    monkeypatch.setenv("OCC_VIDEO_URL", "0")
    monkeypatch.setenv("OCC_DATABASE_URL", "sqlite:///real.db")
    monkeypatch.setattr(cli, "cmd_train", lambda args: None)
    monkeypatch.setattr(cli, "cmd_demo_data", lambda args: None)
    launched = []

    def inspect(app, host, port, **kwargs):
        db.init_db()
        launched.append((host, port, config.get_settings().database_url, app.state.manager.config()))

    monkeypatch.setattr(uvicorn, "run", inspect)
    for mode in ("sample", "demo"):
        db.reset_engine()
        config.reset_settings()
        try:
            cli.main([mode])
        finally:
            db.reset_engine()
            config.reset_settings()
    assert launched[0] == ("127.0.0.1", 8001, "sqlite:///:memory:",
                           {"mode": "video", "url": "data/samples/test_video.mp4"})
    assert launched[1][0:3] == ("127.0.0.1", 8000, "sqlite:///:memory:")
    assert launched[1][3]["mode"] == "demo"
    assert not (tmp_path / "real.db").exists()
    assert not list(tmp_path.rglob("*.db*"))
