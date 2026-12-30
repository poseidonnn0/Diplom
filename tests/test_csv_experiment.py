from datetime import date

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from sqlalchemy import select, func

from occupancy.api.app import create_app
from occupancy.csv_experiment import build_series, calculate, inspect_csv, parse_rows
from occupancy.models import Observation, ModelRun
from occupancy.db import session_scope


def input_file(n=31):
    idx = pd.date_range("2025-01-04", periods=96*n, freq="15min")
    first = pd.DataFrame({"Время": idx, "Зона": "Зал", "Людей": idx.hour / 2, "Источник": "demo"})
    return pd.concat([first, first.assign(Зона="Секция", Людей=1)]).to_csv(
        sep=";", decimal=",", index=False).encode("utf-8-sig")


def test_inspect_and_select_zone_and_earlier_cutoff():
    raw = input_file(55)
    assert inspect_csv(raw, "UTC")["zones"] == ["Зал", "Секция"]
    frame, _, _ = parse_rows(raw, "Europe/Kaliningrad")
    data, block, shares, name, sources = build_series(frame, 1, date(2025, 2, 24))
    assert name == "Секция" and sources == {"demo"}
    assert len(data) == 96 * 49 and block == 96 * 7
    assert data.index[-1].date() == date(2025, 2, 24)
    assert (data.y == 1).all() and shares == [1]*4
    assert build_series(frame, 0, None)[0].y[-1] == 11.5


def test_explicit_time_offsets_respected():
    blob = b"ts,count\n2025-01-01T23:00:00Z,12\n2025-01-02T09:00:00+03:00,15"
    frame, tz, _ = parse_rows(blob, "Europe/Kaliningrad")
    assert tz == "Europe/Kaliningrad" and list(frame.time.dt.hour) == [1, 8]


@pytest.mark.parametrize("body", [
    b"", b"other,count\n2025,1", b"ts,count\n2025-01-01,-1", b"ts,count\nnot-a-date,12",
    b"ts,count\n2025-01-01,inf", b"ts,count\n2025-01-01,1\n2025-01-02T00:00:00Z,1",
    b'ts,count\n2025-01-01,"4', b'\xff\xff', b"ts,count\n2025-01-01,1,2"
])
def test_bad_data_is_not_silently_used(body):
    with pytest.raises(ValueError):
        inspect_csv(body, "UTC")


def test_too_short_gaps_missing_day_and_bad_zone():
    with pytest.raises(ValueError, match="28"):
        calculate(input_file(1), "UTC")
    with pytest.raises(ValueError, match="зону"):
        calculate(input_file(), "UTC", zone=7)
    with pytest.raises(ValueError, match="пропусков"):
        calculate(b"ts,count\n2024-01-01,1\n2024-02-14,2", "UTC")


def test_csv_run_in_memory_requires_login_and_leaves_db_untouched(env):
    path = "/api/admin/experiment/csv"
    history = input_file()
    with TestClient(create_app(env, background=False)) as client:
        headers = {"Content-Type": "text/csv"}
        assert client.post(path, headers=headers, content=history).status_code == 401
        assert client.post("/api/admin/experiment/check").status_code == 401
        client.post("/admin/login", data={"password": "secret"})
        assert client.post(path, json={"file": "X"}).status_code == 415
        assert client.post(path, headers=headers, content=b"X").status_code == 422
        result = client.post(path+"?inspect=false&quick=true&zone=0", headers=headers, content=history)
        assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
        r = result.json()
        assert r["zone"] == "Зал" and "имитация" in r["source"]
        assert r["time"][0] == "2025-02-04 00:00" and r["time"][-1] == "2025-02-04 23:45"
        assert len(r["time"]) == len(r["forecast"]) == 96
        assert len(r["models"]) == 4 and r["selected"] == min(r["models"], key=lambda k: r["models"][k]["selection_mae"])
        assert all(0 <= a <= b <= c for a,b,c in zip(r["lo"],r["forecast"],r["hi"]))
    with session_scope() as db:
        assert db.scalar(select(func.count(Observation.id))) == db.scalar(select(func.count(ModelRun.id))) == 0
    assert not env.artifacts_dir.exists()


def test_read_only_visit_check(env):
    with TestClient(create_app(env, background=False)) as c:
        r = c.get("/api/experiment/visits?model=adaptive&minutes=60&start=8&end=22")
        assert len(r.json()["days"]) == 40
        assert c.get("/api/experiment/visits?start=23&end=10").status_code == 422
        assert c.get("/api/experiment/visits?period=90").status_code == 422
