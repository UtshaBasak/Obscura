"""Chip features on synthetic 14-band chips."""

import numpy as np
import pytest
import tifffile

import extract
import flare
from gbm2 import Imputed, make_model

SIZE = 384


@pytest.fixture
def chip():
    rng = np.random.RandomState(0)
    a = rng.randint(800, 2500, (SIZE, SIZE, 14)).astype(np.uint16)
    a[..., 12] = 5  # scene class: not vegetated
    a[..., 13] = 0  # cloud probability
    return a


def add_flare(chip):
    chip = chip.copy()
    chip[100:104, 200:204, 11] = 12000  # B12 far above B11 and B8A
    return chip


def test_summary_features_are_finite(chip):
    out = extract.features(chip)
    assert len(out) > 200
    assert all(np.isfinite(v) for v in out.values())
    assert out["f_clear"] == pytest.approx(1.0)


def test_cloudy_chip_still_gives_numbers(chip):
    chip[..., 12], chip[..., 13] = 9, 100
    out = extract.features(chip)
    assert out["f_clear"] == 0
    assert np.isfinite(out["B4_mean"])


def test_downsample_keeps_shape_and_hot_pixels(chip):
    small = extract.downsample(add_flare(chip))
    assert small.shape == (16, extract.S, extract.S)
    assert small[15].max() == pytest.approx(1.2, abs=0.01)


def test_flare_detector_counts_one_hot_spot(chip, tmp_path, monkeypatch):
    (tmp_path / "images").mkdir()
    chip[..., 11] = chip[..., 10] // 2
    tifffile.imwrite(tmp_path / "images" / "cold.tif", chip)
    tifffile.imwrite(tmp_path / "images" / "hot.tif", add_flare(chip))
    monkeypatch.setattr(flare, "ROOT", str(tmp_path))
    cold, hot = flare.feats("cold"), flare.feats("hot")
    assert cold["fc_ncomp"] == 0
    assert hot["fc_ncomp"] == 1
    assert hot["fc_maxcomp"] == 16


@pytest.mark.parametrize("preset", ["base", "xgb", "ridge30", "logridge300", "etr"])
def test_models_accept_missing_values(preset):
    rng = np.random.RandomState(0)
    x = rng.normal(size=(400, 4)).astype(np.float32)
    y = x[:, 0] * 2
    x[::7, 1] = np.nan
    model = make_model(preset)
    pred = model.fit(x, y).predict(x)
    assert np.isfinite(pred).all()
    assert np.corrcoef(pred, y)[0, 1] > 0.5


def test_imputed_clips_outliers():
    x = np.linspace(0, 1, 200).reshape(-1, 1)
    model = Imputed(make_model("ridge1").model).fit(x, x[:, 0])
    assert model.predict(np.array([[1e6]]))[0] < 1.1


def test_unknown_preset_is_an_error():
    with pytest.raises(ValueError):
        make_model("nope")
