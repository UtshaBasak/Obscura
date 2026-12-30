"""How low could the error go? An oracle split of every target into site mean and within-site part.

1. Within-site: subtract each site's TRUE mean from target and features (no real model knows it) and
   measure what a boosted model explains of the rest on held-out sites.
2. Floor: the RMSE left if every site mean were known and the rest were predicted that well.

Usage: python -P src/oracle.py   -> results/oracle.json (summary numbers only)
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, TARGETS, chip_features, load, repeated_group_folds, table_features  # noqa: E402
from gbm2 import make_model  # noqa: E402


def variance_split(y, groups):
    """(share of variance between sites, within-site standard deviation) of the measured rows."""
    d = pd.DataFrame({"y": y, "g": groups}).dropna(subset=["y"])
    within = (d.y - d.groupby("g").y.transform("mean")).var()
    return float(1 - within / d.y.var()), float(np.sqrt(within))


def within_r2(X, y, groups, make):
    """R2 on held-out sites for the deviation of ``y`` from its true site mean."""
    m = ~np.isnan(y)
    yd = y - pd.Series(y).groupby(groups).transform("mean").to_numpy()
    p = np.zeros(len(y))
    for fi, vi in repeated_group_folds(groups, 5, 1)[0]:
        k = fi[m[fi]]
        p[vi] = make().fit(X[k], yd[k]).predict(X[vi])
    return float(1 - np.mean((yd[m] - p[m]) ** 2) / np.mean(yd[m] ** 2))


def main():
    tr, te = load()
    feats = table_features(te) + chip_features(te)
    groups = tr.site_key.to_numpy()
    dev = tr[feats] - tr[feats].groupby(groups).transform("mean")
    X = np.hstack([dev.to_numpy(np.float32), tr[feats].to_numpy(np.float32)])
    out = {}
    for t in TARGETS:
        y = tr[t].to_numpy()
        between, within_std = variance_split(y, groups)
        r2 = within_r2(X, y, groups, lambda: make_model("base"))
        out[t] = {
            "between_site_share": round(between, 3),
            "within_site_std": round(within_std, 3),
            "within_site_r2": round(r2, 3),
            "floor": round(within_std * float(np.sqrt(1 - max(r2, 0))), 3),
        }
        print(t, out[t], flush=True)
    out["mean_floor"] = round(float(np.mean([out[t]["floor"] for t in TARGETS])), 3)
    with open(os.path.join(ROOT, "results", "oracle.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
