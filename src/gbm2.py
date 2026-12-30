"""Per-target experiments: one target, one feature set, one parameter set, repeated site-grouped CV.

Usage: python -P src/gbm2.py <target> <featset> [param-preset] [repeats]
Writes work/oof2_<target>_<featset>_<preset>.npy and appends to work/cv_log2.jsonl.
No test-row grouping is used anywhere.
"""

import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, chip_features, load, repeated_group_folds, table_features  # noqa: E402

HOT_PREFIX = (
    "hot12",
    "tai_",
    "b12_top",
    "r1211_top",
    "B12_max",
    "B11_max",
    "B12_p99",
    "B11_p99",
    "ctr_tai",
    "sat_any",
    "fa_",
    "fb_",
    "fc_",
    "sat_",
    "hot_excess",
    "b12_frac",
    "fx_",
)
CLOUD = ["s2_cloud_frac", "f_nodata", "f_clear", "f_cp_mean", "f_cp_p90"] + [f"f_scl{k}" for k in range(12)]
WEATHER = [
    "month_sin",
    "month_cos",
    "temperature",
    "humidity",
    "wind_speed",
    "wind_direction",
    "precipitation",
    "solar_rad",
]

PRESETS = {
    "base": {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 150,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 10.0,
    },
    "small": {
        "n_estimators": 400,
        "learning_rate": 0.02,
        "num_leaves": 4,
        "max_depth": 2,
        "min_child_samples": 200,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 20.0,
    },
    "big": {
        "n_estimators": 500,
        "learning_rate": 0.02,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 80,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.4,
        "reg_lambda": 10.0,
    },
    "et": {
        "n_estimators": 600,
        "learning_rate": 0.02,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 150,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.3,
        "reg_lambda": 10.0,
        "extra_trees": True,
    },
}


def featset(name, tr, te):
    tf, cf = table_features(te), chip_features(te)
    hot = [c for c in cf if c.startswith(HOT_PREFIX)]
    no2x = [c for c in te.columns if c.startswith("nx_")]
    sets = {
        "all": tf + cf,
        "hot": hot + CLOUD,
        "hot_tab": hot + CLOUD + tf,
        "hot_lc": hot + CLOUD + [c for c in cf if c.startswith(("lc_", "i_ndvi", "i_ndbi", "tex_"))],
        "table": tf,
        "all_nx": tf + cf + no2x,
        "tab_nx": tf + no2x + [c for c in cf if c.startswith(("tex_", "lc_", "i_ndbi"))],
    }
    return [c for c in dict.fromkeys(sets[name]) if c in tr.columns]


def add_derived(df):
    """Row-level derived features (no grouping across rows)."""
    ws = df.wind_speed.clip(lower=0.5)
    df["nx_inv_ws"] = 1.0 / ws
    df["nx_built_over_ws"] = df.get("lc_built", 0) / ws
    df["nx_tex_over_ws"] = df.get("tex_B8_mean", 0) / ws
    df["nx_ndbi_over_ws"] = (df.get("i_ndbi_p75", 0) + 1) / ws
    df["nx_hot_over_ws"] = df.get("fb_frac", 0) / ws
    df["nx_wind_u"] = ws * np.sin(np.deg2rad(df.wind_direction))
    df["nx_wind_v"] = ws * np.cos(np.deg2rad(df.wind_direction))
    df["nx_solar_x_ws"] = df.solar_rad / ws
    df["nx_temp_x_hum"] = df.temperature * df.humidity / 100
    # flare features made independent of pixel size: hot area relative to the industrial / bare footprint
    built = df.lc_built.clip(lower=0.01)
    nonveg = (1 - df.lc_veg - df.lc_water).clip(lower=0.05)
    for k in ("fa", "fb", "fc", "sat"):
        df[f"fx_{k}_per_built"] = df[f"{k}_frac"] / built
        df[f"fx_{k}_per_nonveg"] = df[f"{k}_frac"] / nonveg
        df[f"fx_{k}_comp_share"] = df[f"{k}_maxcomp"] / (df[f"{k}_frac"] * 384 * 384 + 1)
    df["fx_b12_contrast"] = df.B12_max / df.B12_p50.clip(lower=0.01)
    df["fx_b12_p999_contrast"] = df.B12_p999 / df.B12_p50.clip(lower=0.01)
    df["fx_excess_rel"] = df.hot_excess_top10 / df.B12_p50.clip(lower=0.01)
    df["fx_hot_any"] = (df.fa_ncomp > 0).astype(float) + (df.fc_ncomp > 0) + (df.sat_ncomp > 0)
    return df


class Imputed:
    """Median-impute + standardize wrapper for models that cannot take NaN."""

    def __init__(self, model, log=False):
        self.model, self.log = model, log

    def _t(self, X):
        return np.sign(X) * np.log1p(np.abs(X) * 100) if self.log else X

    def fit(self, X, y):
        X = self._t(X)
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isnan(X), self.med, X)
        self.lo, self.hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0)
        X = np.clip(X, self.lo, self.hi)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.model.fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X):
        X = self._t(X)
        X = np.clip(np.where(np.isnan(X), self.med, X), self.lo, self.hi)
        return self.model.predict((X - self.mu) / self.sd)


def make_model(preset, seed=0):
    if preset in PRESETS:
        return lgb.LGBMRegressor(**dict(PRESETS[preset], verbose=-1, n_jobs=8, random_state=seed))
    if preset == "cat":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=600,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=20,
            rsm=0.3,
            min_data_in_leaf=100,
            verbose=0,
            random_seed=seed,
            thread_count=8,
        )
    if preset == "xgb":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=100,
            subsample=0.7,
            colsample_bytree=0.4,
            reg_lambda=20,
            n_jobs=8,
            random_state=seed,
        )
    if preset == "xgb2":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=600,
            learning_rate=0.02,
            max_depth=4,
            min_child_weight=50,
            subsample=0.7,
            colsample_bytree=0.3,
            reg_lambda=20,
            n_jobs=8,
            random_state=seed,
        )
    if preset == "xgb1":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=800,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=100,
            subsample=0.7,
            colsample_bytree=0.4,
            reg_lambda=20,
            n_jobs=8,
            random_state=seed,
        )
    if preset == "etr":
        from sklearn.ensemble import ExtraTreesRegressor

        return Imputed(ExtraTreesRegressor(400, min_samples_leaf=60, max_features=0.3, n_jobs=8, random_state=seed))
    if preset.startswith("logridge"):
        from sklearn.linear_model import Ridge

        alpha = float(preset[8:]) if len(preset) > 8 else 300.0
        return Imputed(Ridge(alpha=alpha), log=True)
    if preset.startswith("ridge"):
        from sklearn.linear_model import Ridge

        alpha = float(preset[5:]) if len(preset) > 5 else 300.0
        return Imputed(Ridge(alpha=alpha))
    if preset.startswith("huberlin"):
        from sklearn.linear_model import HuberRegressor

        return Imputed(HuberRegressor(alpha=float(preset[8:] or 10), epsilon=1.5, max_iter=500))
    raise ValueError(preset)


def run(target, fs, preset, reps):
    tr, te = load()
    tr, te = add_derived(tr), add_derived(te)
    feats = featset(fs, tr, te)
    y = tr[target].to_numpy()
    X = tr[feats].to_numpy(np.float32)
    groups = tr.site_key.to_numpy()
    _scores, oofs = [], []
    for folds in repeated_group_folds(groups, 5, reps):
        oof = np.full(len(tr), np.nan)
        for fi, vi in folds:
            k = fi[~np.isnan(y[fi])]
            oof[vi] = make_model(preset).fit(X[k], y[k]).predict(X[vi])
        oofs.append(oof)
    oof = np.mean(oofs, 0)
    k = ~np.isnan(y)
    grid = np.round(np.arange(0, 1.51, 0.05), 2)
    errs = [np.sqrt(np.mean((y[k] - a * oof[k]) ** 2)) for a in grid]
    a = float(grid[int(np.argmin(errs))])
    per_rep = [float(np.sqrt(np.mean((y[k] - a * o[k]) ** 2))) for o in oofs]
    line = {
        "target": target,
        "feats": fs,
        "preset": preset,
        "n_feats": len(feats),
        "shrink": a,
        "rmse": round(float(min(errs)), 4),
        "rmse_raw": round(float(errs[list(grid).index(1.0)]), 4),
        "per_rep": [round(v, 4) for v in per_rep],
    }
    print(json.dumps(line), flush=True)
    with open(os.path.join(WORK, "cv_log2.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")
    np.save(os.path.join(WORK, f"oof2_{target}_{fs}_{preset}.npy"), oof)
    return line


if __name__ == "__main__":
    t, fs = sys.argv[1], sys.argv[2]
    preset = sys.argv[3] if len(sys.argv) > 3 else "base"
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    t0 = time.time()
    run(t, fs, preset, reps)
    print(f"{time.time() - t0:.0f}s")
