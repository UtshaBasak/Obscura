"""Published numbers: the README must match the result files, and no data may be tracked."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import traffic_clones

import oracle
import results
from common import TARGETS

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_readme_table_matches_the_result_files():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    body = results.table(load("cv_results.json"), load("leaderboard.json"), load("oracle.json"))
    assert results.render(text, body) == text


def test_mean_score_is_the_mean_of_the_targets():
    for run in load("cv_results.json").values():
        assert run["mcrmse"] == pytest.approx(np.mean([run["rmse"][t] for t in TARGETS]), abs=1e-4)


def test_blend_configs_cover_every_target():
    for path in (ROOT / "config").glob("*.json"):
        assert list(json.loads(path.read_text(encoding="utf-8"))) == TARGETS


def test_render_needs_one_block():
    with pytest.raises(ValueError):
        results.render("no markers", "x")


def test_no_competition_data_is_tracked():
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    banned = (".csv", ".tif", ".tiff", ".npy", ".pkl", ".ipynb", ".pt", ".pth")
    assert [n for n in names if n.endswith(banned) or n.startswith(("images/", "work/", "submissions/"))] == []


def test_variance_split():
    y = np.array([0.0, 0.0, 2.0, 2.0, np.nan])
    share, std = oracle.variance_split(y, np.array(["a", "a", "b", "b", "b"]))
    assert share == pytest.approx(1.0)
    assert std == pytest.approx(0.0)


def test_clone_record_keeps_old_days():
    day = {"timestamp": "2026-01-02T00:00:00Z", "count": 3, "uniques": 2}
    record = traffic_clones.merge({"days": {"2026-01-01": {"count": 5, "uniques": 1}}}, {"clones": [day]})
    assert record["total"] == 8
    assert traffic_clones.badge(1234)["message"] == "1,234"
