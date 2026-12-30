"""Инварианты воспроизводимых экспериментов без сетевых запросов."""
from dataclasses import replace
import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest

from occupancy.forecast.adaptive import AdaptiveBlend, ScaledProfile, combine_history, recent_weights
from occupancy.forecast.advanced import ContextBoost, Sarima, TemporalConv, PatchTransformer
from occupancy.office_check import band_metrics, by_schedule, office_series, starts
from occupancy.replay import GYM, known_snapshot, verify
from occupancy.visit_check import REPORT, assess, select_start


def test_weights_ignore_missing_and_not_yet_matured_facts(demo_data):
    # На шаге 20 у выпусков 12 и 16 известны только цели <= 20.
    data = demo_data.head(32)
    data = replace(data, y=np.zeros(32), observed=np.ones(32, dtype=bool))
    grid = np.array([12, 16, 20, 24])
    predictions = np.zeros((4, 12, 2))
    predictions[:, :, 1] = 10
    def run(d):
        return combine_history(d, np.array([20]), 12, grid, grid, predictions)
    estimate, log = run(data)
    assert 0 <= estimate[0, 0] < .01
    for w in log[0].values():
        assert sum(w) == pytest.approx(1)
    data.y[21:] = 1000
    assert np.allclose(run(data)[0], estimate)
    data.observed[13:] = False
    assert np.allclose(run(data)[0], 5)
    errors = np.array([[0., 2.], [2., 0.]])
    assert recent_weights(errors, np.array([0, 2]))[0] > .5


@pytest.mark.parametrize("model", [Sarima, ScaledProfile, AdaptiveBlend])
def test_predict_independent_of_future_and_batch(model, demo_data):
    data = demo_data
    origin = len(data) - 200
    fitted = model().fit(data.head(origin - 240))
    expected = fitted.predict_many(data, np.array([origin, origin + 120]), 96)[0]
    assert expected.shape == (96,) and (expected >= 0).all()
    # В коротком запросе в принципе нет будущих наблюдений.
    assert np.allclose(expected, fitted.predict(data.head(origin + 1), origin, 96), atol=1e-6)


def test_temperature_uses_only_last_available_reading(demo_data):
    data = replace(demo_data, calendar=np.zeros((len(demo_data), 3)),
                   temperature=np.arange(len(demo_data), dtype=float))
    model = ContextBoost(max_iter=2).fit(data.head(900))
    origin = 999
    steps = np.array([1, 2, 96])
    old = model._features(data, np.array([origin]), steps)
    data.temperature[origin+1:] = -999
    new = model._features(data, np.array([origin]), steps)
    assert np.allclose(old, new, equal_nan=True)
    assert np.all(new[:, -1] == origin)


@pytest.mark.parametrize("network", [TemporalConv, PatchTransformer])
def test_neural_models_restore_forecasts_without_future_counts(network, demo_data):
    pytest.importorskip("torch")
    model = network(hidden=8, epochs=1, horizon=12).fit(demo_data.head(550))
    expected = model.predict(demo_data, 650, 12)
    buf = BytesIO()
    joblib.dump(model, buf)
    buf.seek(0)
    saved = joblib.load(buf)
    prediction = saved.predict(demo_data.head(651), 650, 12)
    assert np.allclose(prediction, expected, atol=1e-5)
    assert (prediction >= 0).all()


def test_archive_reports_and_ablation_agree():
    gym, ablation = [json.loads(p.read_text(encoding="utf8")) for p in (REPORT, REPORT.with_name("ablation.json"))]
    assert gym["csv_sha256"] == ablation["csv_sha256"]
    assert len(gym["windows"]) == len(ablation["windows"]) == 8
    for w, row in zip(gym["windows"], ablation["windows"]):
        assert w["test_start"] == row["test_start"]
        assert w["models"]["adaptive"]["mae"] == pytest.approx(row["metrics"]["adaptive"]["mae"])
        assert sum(y is not None for day in w["actual"] for y in day) == w["test_observed_steps"]
        assert len(row["issues"]) == 7
        for weights in row["issues"]:
            assert len(weights) == 3
            assert all(sum(group) == pytest.approx(1) and min(group) >= 0 for group in weights.values())


def test_replay_rejects_wrong_dataset_and_unverified_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "foreign"
    path.write_bytes(b"not a model")
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Unverified deserialization"))
    assert known_snapshot(path, "test", "test") is None
    with pytest.raises(ValueError, match="CSV"):
        verify(path=path)


@pytest.mark.skipif(not GYM.exists(), reason="Исходный CSV в репозиторий не входит")
def test_retrain_reference_from_local_csv():
    replay = verify(refit=True)
    assert replay["match"] and replay["pairs"] > 0 and replay["refit"]


def test_missing_office_measurements_are_not_zero():
    ts = pd.date_range("2023-07-03", periods=9, freq="5min", tz="Europe/Copenhagen")
    series = pd.Series([1, 2, 3, np.nan, 0, np.nan, 0, 0, np.nan], index=ts)
    data = office_series(series, "2023-07-03")
    facts = data.facts(np.arange(3))
    assert facts[0] == 2 and np.isnan(facts[1]) and facts[2] == 0
    with pytest.raises(ValueError, match="переход"):
        office_series(series, "2023-10-02")


def test_office_bands_fall_back_without_ten_matching_measurements():
    day = np.arange(22)[:, None] < 10
    errors = np.where(day, 4., 1.)
    target = np.array([[False], [True]])
    bounds, specific = by_schedule(errors, day, np.array([.6]), target)
    assert specific.all() and np.allclose(bounds[:, 0], [1, 4])
    errors[0] = np.nan
    bounds, specific = by_schedule(errors, day, np.array([.6]), target)
    assert np.allclose(bounds[:, 0], [1, .6]) and np.array_equal(specific[:, 0], [True, False])
    score = band_metrics(np.array([1, 4, 0]), np.array([1, 1, 1]), np.array([2, 2, 2]))
    assert score["coverage"] == pytest.approx(1/3) and score["interval_score"] == pytest.approx(11)


def test_office_report_contains_all_eligible_start_dates_and_unique_tests():
    result = json.loads(REPORT.with_name("offices.json").read_text(encoding="utf8"))
    keys = {(r["room"], r["start"]) for r in result["periods"]}
    assert len(keys) == len(result["periods"])
    assert keys == {(k, date) for k in "ABCDEF" for date in starts()}
    for row in result["periods"]:
        if row.get("skipped"):
            assert "models" not in row
            continue
        assert min(row["shares"]) >= result["min_share"]
        for part in ("all", "day"):
            metrics = [m[part] for m in row["models"].values()]
            assert len({m["pairs"] for m in metrics}) == 1
            assert all(0 <= m["by_schedule"]["coverage"] <= 1 for m in metrics)


def test_visit_tries_whole_window_and_breaks_ties_by_earliest():
    assert select_start([0, 7, 3, 2, 2], [0]*5, 2, 0, 5) == 3
    assert select_start([1, 1, 2], [2, 4, 0], 1, 0, 3) == 2
    assert select_start([1, 1, 2], [2, 4, 0], 1, 0, 3, False) == 0
    assert select_start([9, 4, 5, 4], [0]*4, 1, 1, 4) == 1


def test_decision_check_same_eligible_days_and_no_peeking():
    report = json.loads(REPORT.read_text(encoding="utf8"))
    result = assess(report)
    assert len(result["days"]) == 40 and len(result["excluded"]) == 16
    assert result["stats"]["oracle"]["mean_excess"] == 0
    for d in result["days"]:
        assert all(m["excess"] >= 0 for m in d["values"].values())
    for w in report["windows"]:
        w["actual"] = [[None if y is None else 100 - y for y in day] for day in w["actual"]]
    again = assess(report)
    assert [d["values"]["chosen"]["step"] for d in again["days"]] == [
        d["values"]["chosen"]["step"] for d in result["days"]]
    with pytest.raises(ValueError):
        assess(report, minutes=17)
    with pytest.raises(ValueError):
        assess(report, period=-1)
