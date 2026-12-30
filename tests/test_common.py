"""Splitting, scoring and blending on synthetic data."""

import numpy as np
import pandas as pd
import pytest

import blend2
from common import TARGETS, decompose, repeated_group_folds, score


@pytest.fixture
def groups():
    rng = np.random.RandomState(0)
    return np.repeat([f"s{i:02d}" for i in range(20)], rng.randint(4, 30, 20))


def test_folds_keep_every_site_on_one_side(groups):
    repeats = repeated_group_folds(groups, 5, 3)
    assert len(repeats) == 3
    for folds in repeats:
        assert len(folds) == 5
        for fit, val in folds:
            assert not set(groups[fit]) & set(groups[val])
        assert sorted(np.concatenate([v for _, v in folds])) == list(range(len(groups)))


def test_folds_are_deterministic_and_differ_between_repeats(groups):
    a, b = repeated_group_folds(groups, 5, 2), repeated_group_folds(groups, 5, 2)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a[0], b[0]))
    assert any(not np.array_equal(x[1], y[1]) for x, y in zip(a[0], a[1]))


def test_score_ignores_blank_targets():
    truth = pd.DataFrame({t: [1.0, np.nan, -1.0] for t in TARGETS})
    pred = {t: np.array([0.0, 100.0, 0.0]) for t in TARGETS}
    assert score(truth, pred)["mean"] == pytest.approx(1.0)


def test_decompose_splits_the_squared_error():
    groups = np.array(["a", "a", "b", "b"])
    truth = pd.DataFrame({t: [1.0, 3.0, -1.0, 1.0] for t in TARGETS})
    parts = decompose(truth, {t: np.zeros(4) for t in TARGETS}, groups)
    assert parts.loc["t_co", "between"] == pytest.approx(2.0)
    assert parts.loc["t_co", "within"] == pytest.approx(1.0)


def test_nested_blend_finds_the_useful_component(groups, monkeypatch):
    rng = np.random.RandomState(1)
    y = rng.normal(size=len(groups))
    y[:5] = np.nan
    parts = {"g:good": np.nan_to_num(y) + rng.normal(scale=0.1, size=len(y)), "g:noise": rng.normal(size=len(y))}
    monkeypatch.setattr(blend2, "comp", lambda t, c: parts[c])
    frame = pd.DataFrame({"site_key": groups, "t_co": y})
    rmse, weights = blend2.nested(frame, "t_co", ["g:good", "g:noise"], reps=2)
    assert rmse < 0.2
    assert weights["g:good"] > 0.9 > weights["g:noise"]
