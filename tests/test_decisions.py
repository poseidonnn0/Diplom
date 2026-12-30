from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import select

from occupancy.db import session_scope
from occupancy.decisions import audit, candidates_for_visit, peak_for_zone, peaks, visit
from occupancy.forecast import service
from occupancy.models import Forecast, ModelRun, Observation
from occupancy.store import insert_observations
from occupancy.vision.collector import DemoCollector, save_observations


T = datetime(2026, 6, 2, 6, 0)  # 08:00 по Калининграду
STEP = timedelta(minutes=15)
HOURS = {"start": 8, "end": 22}


def forecast_row(i, peak=3, upper=4.25):
    return SimpleNamespace(ts=T + i * STEP, yhat=peak, hi=upper, created_at=T - STEP)


def test_visit_checks_every_step_and_capacity(env, zones):
    zone = zones[0]
    zone.capacity = 8
    block = [forecast_row(i) for i in range(4)]
    def get():
        return candidates_for_visit(block, zone, T, env, HOURS, 3, 60)
    assert get()[0]["robust"] and get()[0]["seats"] == 3
    block[2].hi = 5.001
    assert get()[0]["seats"] == 2 and not get()[0]["robust"]
    block[2].yhat = 5.0001
    assert get() == []
    block[2] = forecast_row(3)
    assert get() == []  # повтор и пропуск между крайними точками


def test_high_load_only_joins_consecutive_intervals_in_hours(env, zones):
    z = zones[0]
    z.capacity = 10
    rows = [forecast_row(i, value, 14 if i == 5 else value + 1)
            for i, value in [(-1, 20), (0, 8), (1, 9), (2, 10), (4, 9), (5, 7), (56, 18)]]

    def summary(threshold=90, upper=False):
        return peak_for_zone(rows, z, T - STEP, env, HOURS, threshold, upper)

    report = summary()
    assert report["begin"] == "08:30" and report["ratio"] == 1
    assert report["minutes"] == 30 and report["total_minutes"] == 45
    assert report["accounted_minutes"] == 75
    assert report["from_time"] == "02.06 08:15" and report["to_time"] == "02.06 08:45"
    assert summary(100)["minutes"] == 15
    upper = summary(90, True)
    assert upper["minutes"] == 30 and upper["ratio"] == 1.4 and upper["begin"] == "09:15"
    rows[-3].created_at -= STEP
    assert summary(90, True)["minutes"] == 15
    z.capacity = 20
    quiet = summary()
    assert quiet["minutes"] == 0 and quiet["from_time"] is None
    assert not peak_for_zone(rows, z, T + 6 * STEP, env, HOURS, 90, True)


def test_visit_obeys_schedule_and_visit_constraints(env, zones):
    rows = [forecast_row(i) for i in range(-2, 64)]
    results = candidates_for_visit(rows, zones[0], T - 3 * STEP, env, HOURS, 1, 60)
    assert results[0]["begin"] == "08:00" and results[-1]["finish"] == "22:00"
    results = candidates_for_visit(rows, zones[0], T + STEP, env, HOURS, 1, 16,
                                   earliest=8 * 60 + 30, latest=9 * 60)
    assert len(results) == 1
    assert (results[0]["begin"], results[0]["finish"]) == ("08:30", "09:00")
    assert not candidates_for_visit(rows, zones[0], T + 64 * STEP, env, HOURS, 1, 15)


def test_visit_requires_current_active_forecast_and_avoids_overlap(env, zones):
    zone_id = zones[0].id
    with session_scope() as db:
        model = ModelRun(created_at=T, batch="test", name="test", title="test",
                         freq_minutes=15, horizon_steps=96, active=True)
        db.add(model)
        db.flush()
        db.add(Observation(zone_id=zone_id, ts=T, count=1))
        for k in range(12):
            db.add(Forecast(zone_id=zone_id, run_id=model.id, created_at=T, ts=T + STEP * k,
                            horizon=k + 1, yhat=2, lo=0, hi=2.1 if k >= 8 else 4.1))
        db.flush()
        def plans(now, preference="quiet", live=None):
            return visit(db, env, live or {}, now, group=2, minutes=60,
                         preference=preference, zone_id=zone_id)["choices"]
        assert [x["begin"] for x in plans(T)] == ["10:00", "08:00", "09:00"]
        assert plans(T, "soon")[0]["begin"] == "08:00"
        assert [row["id"] for row in peaks(db, env, {}, T)["zones"]] == [zone_id]
        assert peaks(db, env, {"state": "stopped"}, T)["zones"] == []
        assert not plans(T + timedelta(minutes=16))
        later = T + timedelta(minutes=31)
        assert not plans(later, live={"state": "running", "last_update": later, "counts": {zone_id: 1}})
        model.active = False
        db.flush()
        assert not plans(T)


def test_audit_skips_late_issues_gaps_revisions_and_unfinished_target(env, zones):
    zone = zones[0]
    with session_scope() as db:
        def issue(target, delay, estimate):
            db.add(Forecast(ts=T + STEP * target, zone_id=zone.id, created_at=T + STEP * target + timedelta(minutes=delay),
                            horizon=4, yhat=estimate, lo=0, hi=4))
        issue(0, -45, 3)
        issue(0, -40, 7)
        issue(1, 1, 1)
        issue(2, -45, 2)
        issue(3, -45, 3)
        for i, count in ((0, 3), (5, 5), (15, 1), (45, 3)):
            db.add(Observation(ts=T + timedelta(minutes=i), count=count, zone_id=zone.id))
        db.flush()
        result = audit(db, zone, env, T + timedelta(minutes=56), 4, days=1)
        assert len(result["rows"]) == 1 and result["missing"] == 1
        assert result["mae"] == result["rmse"] == 1
        assert result["rows"][0]["error"] == -1
        assert result["coverage"] == 1
        empty = audit(db, zone, env, T + timedelta(minutes=56), 12, days=1)
        assert empty["mae"] is empty["coverage"] is None


def test_recording_default_retention_and_protection(env, zones):
    assert not DemoCollector(env)._record
    zone = zones[0].id
    save_observations([(T - timedelta(days=9), zone, 2, 1)], "video")
    save_observations([(T, zone, 4, 1)], "video", days=7)
    with pytest.raises(ValueError):
        save_observations([(T, zone, 0, 1)], "demo")
    with session_scope() as db:
        assert db.scalars(select(Observation.count)).all() == [4]


def test_import_uses_end_of_archive_and_never_forecasts_today(env, zones):
    index = pd.date_range("2016-01-01", periods=18 * 96, freq="15min")
    frame = pd.DataFrame({"ts": index, "zone_id": zones[0].id, "count": index.hour})
    insert_observations(frame, "import")
    result = service.train(only=["weekly_profile"], include_neural=False)
    assert result["best"] == "weekly_profile"
    assert service.refresh_forecasts() == 0
