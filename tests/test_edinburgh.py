"""Офис 1. Проверки без камеры, загрузки видео и внешних сервисов."""
from copy import deepcopy
import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from occupancy import edinburgh_check as check
from occupancy import edinburgh_source as src
from occupancy.edinburgh_page import export_html


@pytest.fixture()
def experiment():
    return json.loads(check.REPORT.read_text("utf-8"))


def test_reject_full_video_before_reading_body():
    session = MagicMock()
    archive = src.Archive(session)
    with pytest.raises(ValueError, match="целого видео"):
        archive.read("AVI/day_1.avi")
    with pytest.raises(ValueError, match="лимит"):
        archive.read("AVI/day_1.avi", [(0, src.MAX_CHUNK)])
    session.get.assert_not_called()
    reply = session.get.return_value.__enter__.return_value
    reply.status_code = 200
    with pytest.raises(ValueError, match="206"):
        archive.read("AVI/day_1.avi", [(0, 511)])
    reply.iter_content.assert_not_called()
    kwargs = session.get.call_args.kwargs
    assert kwargs["headers"]["Range"] == "bytes=0-511"
    assert kwargs["stream"] and not kwargs["allow_redirects"]
    assert archive.used == 0


def test_byte_ranges_and_video_identity():
    assert src.split_ranges(b"ab", "", "bytes 1-2/9", [(1, 2)], 9) == ([b"ab"], 9)
    headers = 'multipart/byteranges; boundary="ed"'
    response = (b"--ed\r\nContent-Range: bytes 5-7/9\r\n\r\nefg\r\n"
                b"--ed\r\nContent-Range: bytes 1-2/9\r\n\r\nab\r\n--ed--\r\n")
    assert src.split_ranges(response, headers, "", [(1, 2), (5, 7)], 9) == ([b"ab", b"efg"], 9)
    for bad in (response.replace(b"/9", b"/18", 1), response.replace(b"efg", b"x"),
                response.replace(b"1-2", b"5-7"), response.split(b"ab")[0]):
        with pytest.raises(ValueError):
            src.split_ranges(bad, headers, "", [(1, 2), (5, 7)], 9)
    with pytest.raises(ValueError):
        src.split_ranges(b"a", "", "bytes 1-2/9", [(1, 2)], 9)


def test_sampling_uses_original_clock_only():
    name = "inspacecam163_2016_02_18_09_15_01.jpg"
    assert src.frame_second(name, src.DATES[0]) == 9*3600+901
    with pytest.raises(ValueError):
        src.frame_second(name, src.DATES[1])
    secs = np.array([80, 100, 270, 450, 630, 809, 990, 1170, 1350, 1530, 1721])
    picked = [(slot, ids.tolist()) for slot, ids in src.sample_slots(secs)]
    assert picked == [(0, [0, 2, 3, 4, 5])]  # 11 секунд от последней цели, вторая четверть пропущена
    with pytest.raises(ValueError):
        list(src.sample_slots(np.array([80, 80])))


def test_count_all_rectangles_ignore_behavior():
    labels = np.zeros((4, 5))
    labels[:, 4] = 3
    assert src.label_count(labels) == 0
    labels[0, 2:4] = 1
    labels[3, :4] = [10, 22, 30, 40]
    assert src.label_count(labels) == 2
    labels[1, 2] = 5
    assert src.label_count(labels) == -1
    labels[1, 2] = np.nan
    assert src.label_count(labels) == -1


def test_skip_day_when_archive_index_differs():
    archive = MagicMock()
    archive.metadata.side_effect = [([1], "names"), ([1], "boxes")]
    archive.video_index.return_value = ([1, 2], 10000, "index")
    result = src.measure_day(archive, 3, None)
    assert result["skip"] == "index_mismatch" and "slots" not in result
    archive.read.assert_not_called()
    with pytest.raises(ValueError, match="офис 1"):
        src.measure_day(archive, 13, None)


def test_preserve_dates_and_exclusion(experiment):
    source = experiment["source"]
    days = check.validate(source)
    assert tuple(days) == check.TRAIN + check.CALIBRATE + check.CONTROL
    assert sum(d["sampled"] for d in days.values()) == 1285
    data = check.time_frame(days, check.DEFAULT)
    assert data.index.is_unique and len(data) == 257
    assert not (data.index.day == 22).any()
    assert data.n.min() >= 630 and data.n.sum() == 205946
    assert not data.isna().any().any()
    assert experiment["report"]["slots"]["control_labels"] == 67597
    assert data.loc[data.day.isin(check.TRAIN), "default"].mean() == pytest.approx(623/585)
    source["days"][2]["slots"] = []
    with pytest.raises(ValueError, match="исключён"):
        check.validate(source)


def test_threshold_only_sees_early_dates(experiment):
    days = check.validate(experiment["source"])
    assert check.select_threshold(days) == check.DEFAULT
    for day in check.CALIBRATE + check.CONTROL:
        days[day]["error_sums"] = None
    assert check.select_threshold(days) == check.DEFAULT
    for day in check.TRAIN:
        days[day]["error_sums"][0] = [0, 0, 0, days[day]["matched"]]
    assert check.select_threshold(days) == 0


def test_forecast_and_visit_only_use_available_measurements(experiment):
    df = check.time_frame(check.validate(experiment["source"]), check.DEFAULT)
    stamp = pd.Timestamp("2016-03-03 11:45")  # последнее окно, закрывшееся к 12:00
    changed = df.copy()
    changed.loc[changed.index > stamp, "default"] += 10
    changed.loc[changed.day.isin(check.CONTROL), "truth"] += 20

    def snapshot(data):
        index, aligned, origins, cal, test, forecasts = check.replay_models(data, "default")
        assert not np.any(cal & test)
        assert test[origins].sum() == 84
        assert not (index[origins].hour < 9).any()
        assert np.isnan(aligned.at[pd.Timestamp("2016-03-03 04:00"), "truth"])
        counts = forecasts["adaptive"]
        q, n = check.radii_for(counts, aligned.truth.to_numpy(), cal, origins)
        assert n[3] == 48 and q[3] >= 0
        issue = np.flatnonzero(index[origins] == stamp).item()
        return forecasts, q, issue, check.choose_visit(counts[issue], q)

    initial, q, pos, chosen = snapshot(df)
    altered, new_q, next_pos, new_chosen = snapshot(changed)
    np.testing.assert_allclose(q, new_q, equal_nan=True)
    assert pos == next_pos and chosen == new_chosen
    for key in check.METHODS:
        np.testing.assert_allclose(initial[key][:pos+1], altered[key][:pos+1], atol=1e-7)
    assert not np.allclose(initial["last"][pos+1:], altered["last"][pos+1:])


def test_single_channel_validation_metrics(experiment):
    df = check.time_frame(check.validate(experiment["source"]), check.DEFAULT)
    baseline = df.loc[df.day.isin(check.TRAIN), "default"].mean()
    control = df[df.day.isin(check.CONTROL)]
    for key, model in experiment["report"]["channels"]["default"]["models"].items():
        for horizon, expected_n in zip(check.HORIZONS, [81, 72, 48, 36, 40]):
            ref = model[str(horizon)]
            assert ref["n"] == len(ref["points"]) == expected_n
            values = []
            for day, slot, prediction in ref["points"]:
                stamp = pd.Timestamp(src.DATES[day-1]) + pd.Timedelta(minutes=slot*15)
                origin = stamp - pd.Timedelta(minutes=15*horizon)
                assert origin in control.index and stamp in control.index
                if key == "last":
                    assert prediction == pytest.approx(control.at[origin, "default"])
                elif key == "average":
                    assert prediction == pytest.approx(baseline)
                values.append([control.at[stamp, "truth"], prediction])
            actual = check.metrics(*np.array(values).T, radius=ref["radius"])
            for field in ("mae", "rmse", "bias", "coverage", "width"):
                assert actual[field] == pytest.approx(ref[field], abs=2e-7)


def test_published_visits_reconstruct_all_competing_hours(experiment):
    model = experiment["report"]["channels"]["default"]
    assert [row["day"] for row in model["visits"]] == list(check.CONTROL)
    for visit in model["visits"]:
        facts = visit["facts"]
        expected = np.array(visit["expected"])
        radii = np.array(visit["upper"])-expected
        assert len(facts) == len(expected) == 16
        assert check.choose_visit(expected, radii) == visit["choice"]
        peaks = [max(facts[i:i+4]) for i in range(13)]
        assert visit["peaks"] == pytest.approx(peaks)
        assert visit["actual"] == pytest.approx(peaks[visit["choice"]])
        assert visit["first"] == peaks[0] and visit["last"] == peaks[-1]
        assert visit["best"] == min(peaks) == peaks[visit["oracle"]]
        radii[-1] = np.nan
        assert check.choose_visit(expected, radii) is None


def test_calibration_excludes_cross_period_pairs():
    matrix = np.zeros((6, 96), dtype=float)
    facts = np.array([1., 1., 1., 1., 1., 1., 10000., 10000.])
    radii, n = check.radii_for(matrix, facts, np.arange(8) < 6, np.arange(6))
    assert n[0] == 5 and radii[0] == 1
    assert n[1] == 4 and np.isnan(radii[1:]).all()
    assert check.metrics(facts, facts*np.nan)["mae"] is None


def test_recompute_offline(monkeypatch, experiment):
    def no_video(*args, **kwargs):
        pytest.fail("Попытка обращения к архиву или детектору при локальном пересчёте")

    monkeypatch.setattr(src, "PersonDetector", no_video)
    monkeypatch.setattr(src.requests.Session, "get", no_video)
    actual = check.build(experiment["source"])
    assert actual["input_sha256"] == experiment["input_sha256"]
    result = actual["report"]["channels"]["default"]["models"]["adaptive"]["4"]
    assert result["n"] == 72
    assert 0 <= result["coverage"] <= 1 and result["mae"] > 0
    monkeypatch.setattr(check, "build", lambda source: actual)
    assert check.verify(actual)["match"]
    changed = deepcopy(actual)
    changed["report"]["measurement"]["default"]["n"] += 1
    assert not check.verify(changed)["match"]
    changed = deepcopy(actual)
    changed["input_sha256"] = "invalid"
    assert not check.verify(changed)["match"]


def test_standalone_matches_web_and_source(tmp_path, experiment):
    path = tmp_path / "office.html"
    export_html(experiment, path)
    page = path.read_text("utf8")
    assert page == (check.ROOT / "docs/office.html").read_text("utf8")
    assert '<script src=' not in page and '<link rel="stylesheet"' not in page
    assert src.CREDIT in page and src.LICENSE in page
    experiment["source"]["credit"] = "</script><script>alert(1)</script>"
    export_html(experiment, path)
    assert path.read_text("utf8").count("</script>") == 2


def test_admin_recalculation_is_local_and_locked(env, monkeypatch):
    from occupancy.api.app import create_app

    with TestClient(create_app(env, background=False)) as client:
        url = "/api/admin/experiment/office"
        assert client.post(url).status_code == 401
        assert 'data-value="room"' in client.get("/models").text
        assert client.get("/static/edinburgh.json").json()["report"]["slots"]["control"] == 84
        client.post("/admin/login", data={"password": "secret"})

        def check_busy():
            assert client.post(url).status_code == 409
            raise ValueError("Неполный ряд")

        monkeypatch.setattr(check, "verify", check_busy)
        assert client.post(url).status_code == 422
        monkeypatch.setattr(check, "verify", lambda: {"match": True})
        assert client.post(url).json() == {"match": True}


def test_native_office_page_and_read_only_results(env):
    from occupancy.api.app import create_app

    with TestClient(create_app(env, background=False)) as client:
        home = client.get("/").text
        assert 'href="/office"' in home and 'id="snapshot-open"' in home
        page = client.get("/office?step=forecast&day=2016-03-03&at=17%3A15&show=wide")
        assert page.status_code == 200
        for marker in ('id="ed-chain"', 'id="ed-stage"', 'id="ed-shot"', 'id="snapshot-open"',
                       '/static/js/office-proof.js', '/static/js/office-screen.js'):
            assert marker in page.text
        assert 'id="snapshot-open"' not in client.get("/admin").text
        report = client.get("/api/experiment/office")
        assert report.status_code == 200
        assert report.json() == json.loads(check.REPORT.read_text("utf8"))


def test_office_cli_is_local_and_source_disabled(monkeypatch):
    from occupancy import cli

    called = []
    monkeypatch.setattr(cli, "prepare_demo", lambda *, source: called.append(source))
    monkeypatch.setattr(cli, "cmd_serve", lambda args: called.append((args.host, args.port, args.source)))
    command = cli.build_parser().parse_args(["office", "--open"])
    command.func(command)
    assert command.open_browser and called == ["off", ("127.0.0.1", 8003, "off")]


def test_optional_video_requires_admin_and_one_published_interval(env, monkeypatch):
    from occupancy.api.app import create_app
    from occupancy import edinburgh_preview as preview

    with TestClient(create_app(env, background=False)) as client:
        url = "/api/admin/experiment/office/frames"
        params = {"day": 12, "slot": 59}
        assert client.post(url, json=params).status_code == 401
        client.post("/admin/login", data={"password": "secret"})
        monkeypatch.setattr(preview, "PersonDetector", lambda *a, **k: pytest.fail("Неожиданный запуск детектора"))
        for day, slot in ((0, 0), (9, 40), (12, 0), (10, 96), (13, 60)):
            assert client.post(url, json={"day": day, "slot": slot}).status_code == 422

        def sample(day, slot):
            assert (day, slot) == (12, 59)
            return {"frames": [1, 2, 3, 4, 5]}

        monkeypatch.setattr(preview, "inspect_slot", sample)
        response = client.post(url, json=params)
        assert response.status_code == 200
        assert "no-store" in response.headers["cache-control"]
        assert response.json()["frames"] == [1, 2, 3, 4, 5]


def test_frame_drilldown_matches_exact_timestamp_and_grid(monkeypatch):
    from occupancy import edinburgh_preview as preview
    from occupancy.vision.zones import Detection

    day, slot = 12, 59
    names = [np.array(f"inspacecam163_2016_03_04_14_{m}_{s}.jpg") for m, s in
             ((46, 30), (49, 30), (52, 30), (55, 30), (58, 29))]
    labels = [np.array([[100, 50, 100, 100, 0]]) for _ in names]
    archive = MagicMock()
    archive.metadata.side_effect = [(names, "names"), (labels, "labels")]
    addresses = [(k*20, k*20+11) for k in range(5)]
    archive.video_index.return_value = (addresses, 1000, "index")
    archive.read.return_value = ([b"00dc1234jpeg"]*5, 1000)
    archive.used = 60
    record = dict(day=day, indexed=5, video_bytes=1000, names_sha256="n", labels_sha256="l", index_sha256="index")
    monkeypatch.setattr(preview, "detect_frame", lambda raw, detector: [Detection(5, 8, 30, 50, .51)])
    target = [slot, 810, 810, 5, [5 if t <= .51 else 0 for t in src.GRID]]
    result = preview.inspect_sample(archive, record, target, None)
    archive.read.assert_called_once_with("AVI/day_12.avi", addresses, 1000)
    assert result["match"] and result["frames"][-1]["time"] == "14:58:29"
    assert len(result["frames"]) == 5 and result["frames"][0]["reference"] == 1
    assert result["frames"][0]["counts"][check.DEFAULT] == 1


def test_video_limits_before_network_and_mat_parsing(monkeypatch):
    session = MagicMock()
    archive = src.Archive(session, transfer_limit=1000, attempts=1)
    with pytest.raises(ValueError, match="Лимит трафика"):
        archive.read("AVI/day_12.avi", [(0, 512)])
    session.get.assert_not_called()
    monkeypatch.setattr(archive, "read", lambda _: b"Incorrect file")
    with pytest.raises(ValueError, match="Метаданные"):
        archive.metadata("GT/day12.mat", "labels", "bad")


def test_stop_only_owned_loopback_office_server(env):
    from occupancy.api.app import create_app

    app = create_app(env, background=False)
    finish = MagicMock()
    url = "/api/admin/experiment/office/finish"
    header = {"X-Prostor-Action": "finish-office"}
    with TestClient(app, client=("127.0.0.1", 35678)) as client:
        assert client.post(url, headers=header).status_code == 401
        client.post("/admin/login", data={"password": "secret"})
        assert 'id="office-stop"' not in client.get("/office").text
        assert client.post(url, headers=header).status_code == 404
        app.state.finish_show = finish
        assert 'id="office-stop"' in client.get("/office").text
        assert client.post(url).status_code == 403
        finish.assert_not_called()
        assert client.post(url, headers=header).json() == {"ok": True}
        finish.assert_called_once()
    with TestClient(app, client=("192.0.2.10", 34567)) as client:
        client.post("/admin/login", data={"password": "secret"})
        assert client.post(url, headers=header).status_code == 403
        finish.assert_called_once()
