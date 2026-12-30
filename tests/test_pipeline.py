"""The pipeline from images to a submission file, on a tiny made-up competition folder."""

import io
import json

import numpy as np
import pandas as pd
import pytest
import tifffile
import traffic_clones

import blend2
import common
import emb_eval
import extract
import final2
import flare
import gbm2
import greedy
import oracle
import report_figs
import results
from common import TARGETS

SITES, PER_SITE, TEST_ROWS, SIZE = 15, 6, 8, 192
MODULES = (blend2, common, emb_eval, extract, final2, flare, gbm2, oracle, report_figs, results)


class InlinePool:
    """Stands in for multiprocessing.Pool, so that the patched folders are seen by the workers."""

    def __init__(self, _):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def imap(self, func, items, chunksize=1):
        return map(func, items)

    def map(self, func, items, chunksize=1):
        return [func(i) for i in items]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Synthetic tables and chips, with the image features already extracted."""
    root = tmp_path_factory.mktemp("competition")
    for name in ("images", "work", "results", "config", "docs/images"):
        (root / name).mkdir(parents=True)
    patch = pytest.MonkeyPatch()
    for module in MODULES:
        patch.setattr(module, "ROOT", str(root), raising=False)
        patch.setattr(module, "WORK", str(root / "work"), raising=False)
    patch.setattr(extract, "IMG", str(root / "images"))
    patch.setattr(report_figs, "OUT", str(root / "docs" / "images"))
    for module in (extract, flare):
        patch.setattr(module, "Pool", InlinePool)
    patch.setattr("sys.argv", ["extract.py"])

    rng = np.random.RandomState(0)
    n = SITES * PER_SITE + TEST_ROWS
    columns = common.table_features(pd.DataFrame(columns=[*TABLE]))
    frame = pd.DataFrame(rng.uniform(0.1, 1, (n, len(columns))), columns=columns)
    frame.insert(0, "sample_id", [f"row{i:03d}" for i in range(n)])
    for sample in frame.sample_id:
        chip = rng.randint(500, 4000, (SIZE, SIZE, 14)).astype(np.uint16)
        chip[..., 12], chip[..., 13] = 5, 0
        tifffile.imwrite(root / "images" / f"{sample}.tif", chip)
    train, test = frame[:-TEST_ROWS].copy(), frame[-TEST_ROWS:]
    train.insert(1, "site_key", np.repeat([f"site{i}" for i in range(SITES)], PER_SITE))
    for target in TARGETS:
        train[target] = 3 * train.humidity + rng.normal(scale=0.1, size=len(train))
    train.loc[train.index[::9], "t_ch4"] = np.nan
    train.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    # the submission order differs from the test file on purpose
    test[["sample_id"]][::-1].assign(**dict.fromkeys(TARGETS, 0.0)).to_csv(root / "sample_submission.csv", index=False)
    extract.main()
    flare.main()
    np.save(root / "work" / "emb2_toy.npy", rng.normal(size=(n, 12)))
    yield root
    patch.undo()


TABLE = (
    "month_sin month_cos temperature humidity wind_speed wind_direction precipitation solar_rad elevation slope "
    "s2_cloud_frac ndvi evi savi ndre ndwi mndwi awei nmdi nbri nbr2 bsi bi swir_ratio ndii hsfi ohi b11_mean b12_mean"
).split()


@pytest.fixture(scope="module")
def components(folder):
    """Out-of-fold and test predictions of one good and one embedding model per target."""
    for target in TARGETS:
        gbm2.run(target, "table", "ridge1", 1)
        np.save(folder / "work" / f"test2_{target}_table_ridge1.npy", final2.fit_gbm(target, "table", "ridge1"))
        emb_eval.run(target, "toy", "ridge30", 1)
        emb_eval.fit_test(target, "toy", "ridge30")
    return {t: ["g:table_ridge1", "g:emb-toy-ridge30"] for t in TARGETS}


def test_features_are_extracted_for_every_row(folder):
    train, test = common.load()
    assert (len(train), len(test)) == (SITES * PER_SITE, TEST_ROWS)
    assert train[["B4_mean", "fa_frac"]].notna().all().all()


def test_submission_is_complete_and_in_the_right_order(folder, components):
    out = folder / "sub.csv"
    final2.blend(str(out), components)
    sub = pd.read_csv(out)
    assert list(sub.sample_id) == list(final2.sample_submission().sample_id)
    truth = pd.read_csv(folder / "test.csv").set_index("sample_id").humidity * 3
    assert np.corrcoef(sub.t_co, truth.loc[sub.sample_id])[0, 1] > 0.95


def test_selection_ignores_a_useless_component(folder, components):
    train, _ = common.load()
    chosen, rmse = greedy.greedy(train, "t_co", ["g:table_ridge1"], ["g:emb-toy-ridge30"])
    assert chosen == ["g:table_ridge1"]
    assert rmse < 0.3


def test_embedding_components_can_join_the_table_features(folder):
    emb_eval.run("t_aai", "toy", "pca4_table_ridge1", 1)
    line = json.loads((folder / "work" / "cv_log_emb.jsonl").read_text().splitlines()[-1])
    assert line["rmse"] < 0.3


@pytest.mark.parametrize("name", ["all", "hot", "hot_tab", "hot_lc", "tab_nx"])
def test_feature_sets_have_no_duplicates(folder, name):
    train, test = (gbm2.add_derived(d) for d in common.load())
    feats = gbm2.featset(name, train, test)
    assert feats and len(feats) == len(set(feats))
    assert not {"site_key", "sample_id", *TARGETS} & set(feats)


def test_result_files_figures_and_readme(folder, components):
    for version in results.VERSIONS:
        (folder / "config" / f"blend_{version}.json").write_text(json.dumps(components))
    results.write_cv()
    oracle.main()
    board = {
        "public": dict.fromkeys(("predict_zero", *results.VERSIONS), 1.0),
        "official_starter": {"rmse": dict.fromkeys(TARGETS, 0.9), "mcrmse": 0.9},
    }
    (folder / "results" / "leaderboard.json").write_text(json.dumps(board))
    (folder / "README.md").write_text(f"# x\n\n{results.START}\n{results.END}\n")
    results.write_readme()
    assert "| Blend v5 |" in (folder / "README.md").read_text()
    report_figs.fig1()
    report_figs.fig2()
    assert (folder / "docs" / "images" / "fig2_floor.png").stat().st_size > 1000


def test_clone_counter_writes_record_and_badge(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    body = {"clones": [{"timestamp": "2026-01-01T00:00:00Z", "count": 4, "uniques": 1}]}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(body)))
    assert traffic_clones.main() == 0
    assert json.loads((tmp_path / "data" / "clones-badge.json").read_text())["message"] == "4"
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    assert traffic_clones.main() == 1
