"""Регрессии сравнения моделей, пропусков, времени и разделения разметки."""
from __future__ import annotations

import io
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from occupancy import robust_check as replay
from occupancy import transfer_source as src
from occupancy.api.app import create_app
from occupancy.forecast.comparison import comparison_models
from occupancy.forecast.dataset import make_data
from occupancy.forecast.recent import NAMES, RecentChoice, choose
from occupancy.forecast.robust import RobustLevel, fit_response, levels
from occupancy.forecast import service


@pytest.fixture(scope="module")
def data():
    return json.loads(replay.REPORT.read_text("utf8"))


def test_robust_slope_finds_l1_minimum():
    x = np.array([1., 2., -3., 0., -1., -1., 2., 4., 3., .1, np.nan])
    y = np.array([.5, 1., -2., 4., -.5, 0., 3., 0., 6., .3, 32.])
    slope, count = fit_response(x, y)
    assert count == 10 and 0 <= slope <= 1
    loss = lambda a: np.nanmean(np.abs(y-a*x))
    assert loss(slope) <= min(loss(a) for a in np.linspace(0, 1, 101)) + 1.e-12
    assert fit_response(x[:9], y[:9]) == (0., 9)
    assert fit_response(np.zeros(12), np.ones(12)) == (0., 12)
    assert fit_response(np.ones(10), np.full(10, 5.)) == (1., 10)
    assert fit_response(np.ones(10), -np.ones(10)) == (0., 10)


def test_daily_profile_requires_distinct_dates():
    y = np.array([0., 0., 0., 5., 6., 7., 8., 9.])
    days = np.array([0, 1, 2, 0, 0, 0, 1, 2])
    slot = np.array([9, 9, 9, 1, 2, 3, 2, 2])
    typical = levels(y, slot, days, 10, True)
    assert typical[2] == 8 and typical[9] == 0 and typical[5] == np.median(y)
    with pytest.raises(ValueError):
        RobustLevel().fit_plain([np.nan])


@pytest.mark.parametrize("factory", [RobustLevel, RecentChoice])
def test_calendar_invariant_to_future_fill_and_batch_size(factory):
    idx = pd.date_range("2021-08-02", periods=12*96, freq="15min", tz="Asia/Singapore")
    y = (np.arange(len(idx)) % 96 // 7).astype(float)
    df = make_data(pd.Series(y, index=idx), 15)
    df.observed = np.arange(len(y)) % 7 != 1
    df.observed[6*96:8*96] = False
    stop = 8*96
    model = factory().fit(df.head(stop))
    t = 10*96
    original = model.predict(df, t, 96)
    assert np.allclose(model.predict_many(df, [t+32, t, t-13], 96)[1], original)
    df.y[t+1:] = 5000
    df.y[~df.observed] = 9000
    df.observed[t+1:] = False
    replica = factory().fit(df.head(stop))
    assert np.allclose(original, replica.predict(df, t, 96))
    assert np.allclose(original, pickle.loads(pickle.dumps(model)).predict(df, t, 96))
    assert np.allclose(original, model.predict(df.head(t+1), t, 96))
    assert np.isfinite(original).all() and np.min(original) >= 0
    assert np.allclose(model.weights, replica.weights)
    assert (model.support == replica.support).all()
    assert model.center.shape == (96,) and model.support[95] < stop-96
    with pytest.raises(ValueError):
        model.predict(df, t, 97)


def test_adaptation_waits_for_five_completed_pairs_per_lead():
    values = np.ones(20)
    issues = np.arange(20)
    experts = np.tile([1., 1., 0., 3., 5.], (20, 1))
    pred, selected = choose(experts, issues, issues, values, lead=4, window=20)
    assert np.all(selected[:8] == NAMES.index("v2"))
    assert np.all(pred[:8] == 3) and np.all(pred[8:] == 1)
    assert np.all(selected[8:] == NAMES.index("last"))
    values[0] = np.nan
    assert choose(experts, issues, issues, values, lead=4, window=20)[1][8] == NAMES.index("v2")


def test_seconds_adaptation_ignores_future_and_unavailable():
    signal = np.arange(110) % 18 + 4.
    model = RecentChoice(16).fit_plain(signal[:55])
    a, methods = model.replay_plain(signal, np.arange(55, 110), details=True)
    assert np.allclose(a, model.predict_plain(signal[55:]))
    for t in (55, 77, 86, 109):
        alt = signal.copy()
        alt[t+1:] = 999.
        b, selected = model.replay_plain(alt, [t], details=True)
        assert np.allclose(a[t-55], b[0])
        assert np.array_equal(methods[t-55], selected[0])
        assert np.all(selected != NAMES.index("scaled"))


def test_disconnected_blocks_are_not_joined():
    origins = np.arange(12)
    observed = np.array([True]*5+[False]*3+[True]*4)
    pos, t = replay.pairs(origins, observed, 3)
    assert pos.tolist() == [0, 1, 8] and t.tolist() == [3, 4, 11]
    q, n = replay.calibrate(np.ones((12, 3)), np.ones(12), origins, observed)
    assert n.tolist() == [7, 5, 3] and np.isnan(q[-1])
    assert not np.isnan(q[:2]).any()


def test_no_future_labels_in_threshold_or_forecasts(data):
    source = data["station_input"]
    original = replay.station(source)
    modified = {**source, "truth": source["truth"][:77]+[25]*33}
    changed = replay.station(modified)
    assert changed["detector"] == original["detector"]
    for h, r in original["horizons"].items():
        other = changed["horizons"][h]
        for k in set(r["columns"])-{"labels"}:
            i = r["columns"].index(k)+3
            assert [pt[i] for pt in r["points"]] == [pt[i] for pt in other["points"]]
            assert r["scores"][k]["radius"] == other["scores"][k]["radius"]
        assert r["choices"] == other["choices"]
    for a,b in zip(original["visits"]["cases"], changed["visits"]["cases"]):
        assert a["choices"]["v3"] == b["choices"]["v3"]
    with pytest.raises(ValueError):
        replay.station({**source, "video_sha256": "a"})


def test_all_rooms_use_common_samples_and_intervals(data):
    for key, n in [("office", 72), ("library", 616), ("room1", 308), ("room2", 308),
                   ("station", 29), ("station1280", 29)]:
        r = data[key]
        assert r["horizons"]["4"]["n"] == n
        for h, score in r["horizons"].items():
            assert sum(score["choice_count"].values()) == score["n"]
            assert len(score["choices"]) == len(score["points"])
            assert sum(d["n"] for d in score["by_day"]) == score["n"]
            assert all(s["n"] == score["n"] for s in score["scores"].values())
            assert set(score["columns"]) == set(score["scores"])
            for method, m in score["scores"].items():
                weighted = sum(d["n"]*d["mae"][method] for d in score["by_day"])/score["n"]
                assert m["mae"] == pytest.approx(weighted, abs=1.e-7)
                assert m["rmse"] >= m["mae"] - 1.e-7
                if score["calibration"] >= 5:
                    assert m["width"] >= 0 and 0 <= m["coverage"] <= 1
                else:
                    assert m["coverage"] is None and m["radius"] is None
        for row in r["visits"]["cases"]:
            assert all(0 <= i <= 12 for i in row["choices"].values())
            assert row["peaks"]["best"] == min(row["peaks"].values())
    office = data["office"]["horizons"]["4"]
    assert office["choice_count"]["median"] == 72
    assert office["scores"]["v3"]["mae"] == pytest.approx(.4898, abs=.0001)
    assert office["scores"]["v3"]["mae"] == office["scores"]["median"]["mae"]
    assert sum(g["excess"] for g in data["office"]["diagnosis"]["groups"]) == pytest.approx(
        (office["scores"]["adaptive"]["mae"]-office["scores"]["average"]["mae"])*72)
    assert data["room1"]["horizons"]["4"]["active"] == 20
    assert data["library"]["horizons"]["4"]["scores"]["last"]["mae"] < .7
    assert data["room2"]["horizons"]["4"]["scores"]["v3"]["mae"] > 4.8
    assert data["station"]["series"][0][0] == data["station1280"]["series"][0][0]
    assert data["station1280"]["measurement"]["tuned"]["mae"] < 14


def test_transfer_bounded_before_write(monkeypatch):
    class Response:
        status_code = 200
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
        def raise_for_status(self):
            pass
        def iter_content(self, size):
            yield b"1234"
            yield b"5"
            pytest.fail("Должно сработать ограничение")
    monkeypatch.setattr(src.requests, "get", lambda *a, **k: Response())
    with pytest.raises(ValueError, match="ограничению"):
        src.fetch(src.VIDEO, 4, "0")
    with pytest.raises(ValueError):
        src.read_library(io.StringIO("timestamp,occupant_count\n2021-11-01 10:00 +08:00,3\n"))


def test_comparison_routes_guest_and_admin(env, monkeypatch):
    monkeypatch.setattr(replay, "verify", lambda: {"rooms": {"office": True, "room1": None}, "seconds": .5})
    app = create_app(env, background=False)
    with TestClient(app) as client:
        page = client.get("/comparison")
        assert "Сравнение моделей" in page.text and 'id="cx-check"' not in page.text
        assert 'href="/comparison"' in client.get("/").text
        assert "Только результат" in page.text
        assert client.get("/api/experiment/comparison").json()["version"] == 2
        path = "/api/admin/experiment/comparison"
        assert client.post(path).status_code == 401
        client.post("/admin/login", data={"password": "secret"})
        assert 'id="cx-check"' in client.get("/comparison").text
        assert client.post(path).json()["rooms"]["room1"] is None


def test_compare_registry_trains_without_changing_old_modes(env, seeded):
    names = set(comparison_models())
    assert names == {"average", "median", "last", "adaptive", "robust_level", "recent_choice"}
    assert not set(service.QUICK_MODELS) & names
    result = service.train(env, include_neural=False, only=["recent_choice"], compare=True)
    assert result["best"] == "recent_choice"
    assert service.refresh_forecasts(env, now=seeded) == env.horizon_steps*len(result["zones"])


def test_comparison_csv_fits_six_models_in_memory(env):
    dates = pd.date_range("2021-09-07", periods=31*96, freq="15min")
    blob = pd.DataFrame({"ts": dates, "count": (dates.hour % 3)**2}).to_csv(index=False).encode()
    with TestClient(create_app(env, background=False)) as c:
        c.post("/admin/login", data={"password": "secret"})
        response = c.post("/api/admin/experiment/csv?inspect=false&compare=true",
                          headers={"Content-Type": "text/csv"}, content=blob)
        assert response.status_code == 200
        r = response.json()
        assert set(r["models"]) == set(comparison_models())
        assert r["selected"] == min(r["models"], key=lambda k: r["models"][k]["selection_mae"])
        assert len(r["forecast"]) == 96
        assert not env.artifacts_dir.exists()


def test_future_class_slices_recombine(data):
    for obj in ("office", "library", "room1", "room2", "station", "station1280"):
        for series in ("horizons", "all_hours"):
            for row in data[obj].get(series, {}).values():
                n, active = row["n"], row["active"]
                for s in row["scores"].values():
                    check = (s["empty"] or 0)*(n-active) + (s["occupied"] or 0)*active
                    assert check/n == pytest.approx(s["mae"], abs=1.e-7)
                    assert (s["empty"] is None) == (n == active)
                    assert (s["occupied"] is None) == (active == 0)


def test_station_preview_bounded_and_missing_ranges():
    from occupancy.station_preview import INDEX, SEGMENTS, SIZE, PartialVideo, blocks

    for span in SEGMENTS.values():
        assert sum(b-a for a,b,_ in (*INDEX, span)) < 2670000
    with PartialVideo({0:b"header", SIZE-3:b"eof"}) as f:
        assert f.read(4) == b"head"
        assert f.seek(15) == 15 and not f.read(1)
        assert f.seek(-3, 2) == SIZE-3 and f.read() == b"eof"
        assert not f.read(54)
        assert f.seek(-1) == -1
    with pytest.raises(ValueError):
        blocks(None, 78)


def test_station_preview_aborts_if_range_ignored_or_modified():
    from occupancy.station_preview import blocks

    class Fake:
        status_code = 200
        headers = {"Content-Range": "bytes 0-524287/76066403"}
        raw = io.BytesIO(b"X"*524400)
        def get(self, url, **options):
            assert url == src.VIDEO and not options["allow_redirects"] and options["stream"]
            return self
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return None
    session = Fake()
    with pytest.raises(ValueError, match="фрагментов"):
        blocks(session, 77)
    assert session.raw.tell() == 0
    session.status_code = 206
    with pytest.raises(ValueError, match="отличается"):
        blocks(session, 77)
    assert session.raw.tell() == 524289


def test_station_preview_only_requested_by_admin(env, monkeypatch):
    from occupancy import station_preview
    calls = []
    def inspect(second, size):
        calls.append((second, size))
        return {"match": True}
    monkeypatch.setattr(station_preview, "inspect", inspect)
    path = "/api/admin/experiment/station/frames"
    with TestClient(create_app(env, background=False)) as client:
        req = dict(second=77, size=1280)
        assert client.post(path, json=req).status_code == 401
        assert 'data-value="sample"' not in client.get("/comparison").text
        client.post("/admin/login", data={"password": "secret"})
        assert 'data-value="sample"' in client.get("/comparison").text
        assert client.post(path, json={**req, "size": 9000}).status_code == 422
        assert client.post(path, json={**req, "second": 90}).status_code == 422
        assert not calls
        response = client.post(path, json=req)
        assert response.status_code == 200 and "no-store" in response.headers["cache-control"]
        assert calls == [(77, 1280)]


def test_cached_detail_integrity_and_minimal_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "DAYS", tmp_path / "days.json.gz")
    details = {"horizons":{"4":{"points":[["2021-12-15", 60, 2.]], "choices":["last"]}}}
    public = {"room1":{"horizons":{"4":{"example_only":True,"points":[]}},
                       "details_sha256": replay.digest(details)}}
    monkeypatch.setattr(replay, "read", lambda path: json.loads(json.dumps(public)))
    assert replay.display_report() == public
    replay.write_days({"room1":details})
    loaded = replay.display_report()["room1"]["horizons"]["4"]
    assert not loaded["example_only"] and loaded["points"][0][2] == 2
    replay.write_days({"room1":{"bad":"version"}})
    assert replay.display_report() == public
    replay.DAYS.write_bytes(b"not gzip")
    assert replay.display_report() == public


def test_reference_examples_include_first_and_peak(data):
    for room in replay.ROOMS:
        for selected in ("horizons", "all_hours"):
            for row in data[room][selected].values():
                expected = {row["by_day"][0]["date"], row["peak_day"]}
                assert {p[0] for p in row["points"]} == expected
                assert max(row["points"], key=lambda p:p[2])[0] == row["peak_day"]
                assert row["example_only"] == (len(row["points"]) < row["n"])
    assert max(p[2] for p in data["room2"]["horizons"]["4"]["points"]) == 22
