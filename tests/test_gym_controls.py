"""Тесты дополнительной проверки трёх версий прогноза на Campus Gym."""
from dataclasses import replace
import json

import numpy as np
import pytest

from occupancy.gym_controls import Constant, LEADS, METHODS, STATIC, calculate
from occupancy.replay import GYM


def test_last_uses_measurements_only_and_constants_stay_frozen(demo_data):
    data = replace(demo_data.head(6), y=np.array([3., 9., 250., 1., 20., 120.]),
                   observed=np.array([1, 1, 0, 1, 1, 1], dtype=bool))
    for name, expected in [("last", [9., 1., 20.]), ("average", [6., 6., 6.]),
                           ("median", [6., 6., 6.])]:
        model = Constant(name).fit(data.head(3))
        actual = model.predict_many(data, np.array([2, 3, 4]), 2)
        np.testing.assert_allclose(actual, np.repeat(np.array(expected)[:, None], 2, axis=1))
    data.observed[:3] = False
    with pytest.raises(ValueError, match="нет измерений"):
        Constant("median").fit(data.head(3))
    with pytest.raises(ValueError, match="момент выпуска"):
        Constant("last").fit(data).predict_many(data, np.array([0]), 1)


def test_controls_match_original_weeks_pairs_and_reversal():
    gym, extra = [json.loads((STATIC / f).read_text(encoding="utf-8"))
                  for f in ("gym.json", "gym-controls.json")]
    assert gym["csv_sha256"] == extra["csv_sha256"]
    assert len(gym["windows"]) == len(extra["windows"]) == 8
    comparisons = []
    for w, other in zip(gym["windows"], extra["windows"]):
        assert (w["test_start"], w["end"]) == (other["test_start"], other["end"])
        models = other["models"]
        assert set(models) == set(METHODS)
        v1 = w["models"]["adaptive"]
        for m in models.values():
            assert m["pairs"] == v1["pairs"]
            assert set(m["at"]) == set(map(str, LEADS))
            for h, row in m["at"].items():
                assert row["pairs"] == v1["at"][h]["pairs"]
                assert 0 <= row["coverage"] <= 1
                assert row["rmse"] >= row["mae"] >= 0
        assert v1["mae"] < models["average"]["mae"]
        comparisons.append([models["last"]["at"][h]["mae"] - v1["at"][h]["mae"]
                            for h in ("1", "4")])
    early, later = np.mean(comparisons, axis=0)
    assert early < 0 < later
    assert sum(w["models"]["average"]["pairs"] for w in extra["windows"]) == 96534


def test_controls_reject_changed_input(tmp_path):
    path = tmp_path / "different.csv"
    path.write_text("date,number_people\n", encoding="utf-8")
    with pytest.raises(ValueError, match="исходный CSV"):
        calculate(path, STATIC / "gym.json")


@pytest.mark.skipif(not GYM.exists(), reason="Для повтора нужен исходный CSV Campus Gym")
def test_reproduce_all_controls():
    fresh = calculate(GYM, STATIC / "gym.json")
    saved = json.loads((STATIC / "gym-controls.json").read_text(encoding="utf-8"))
    for w, old in zip(fresh["windows"], saved["windows"]):
        for name in METHODS:
            a, b = w["models"][name], old["models"][name]
            for key in ("mae", "bias", "rmse", "coverage", "interval_width"):
                assert a[key] == pytest.approx(b[key], abs=1e-8)
            for h, row in a["at"].items():
                assert row == pytest.approx(b["at"][h], abs=1e-8)
