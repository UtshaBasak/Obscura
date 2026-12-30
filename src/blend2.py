"""Per-target blend of OOF components with blend weights validated by nested site-grouped CV.
Components: 'g:<feats>_<preset>' = work/oof2_<target>_<feats>_<preset>.npy ; 'm:<name>' = row i of work/oof_<name>.npy
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TARGETS, WORK, load, repeated_group_folds


def comp(t, c):
    kind, name = c.split(":")
    if kind == "g":
        return np.load(os.path.join(WORK, f"oof2_{t}_{name}.npy"))
    return np.load(os.path.join(WORK, f"oof_{name}.npy"))[TARGETS.index(t)]


def nested(tr, t, comps, reps=5):
    y = tr[t].to_numpy()
    X = np.stack([comp(t, c) for c in comps], 1)
    out = []
    for folds in repeated_group_folds(tr.site_key.to_numpy(), 5, reps, seed=100):
        p = np.zeros(len(y))
        for fi, vi in folds:
            k = fi[~np.isnan(y[fi])]
            w, _ = nnls(X[k], y[k])
            p[vi] = X[vi] @ w
        k = ~np.isnan(y)
        out.append(np.sqrt(np.mean((y[k] - p[k]) ** 2)))
    k = ~np.isnan(y)
    w, _ = nnls(X[k], y[k])
    return float(np.mean(out)), dict(zip(comps, np.round(w, 3).tolist()))


if __name__ == "__main__":
    tr, _ = load()
    spec = json.loads(sys.argv[1])
    tot = []
    for t in TARGETS:
        s, w = nested(tr, t, spec[t])
        tot.append(s)
        print(t, round(s, 4), w)
    print("mean", round(float(np.mean(tot)), 4))
