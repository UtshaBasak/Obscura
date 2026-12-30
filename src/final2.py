"""Final per-target models: fit on all training rows, predict test, blend with nnls weights from OOF.

Usage:
  python -P src/final2.py gbm <target> <feats> <preset>   -> work/test2_<target>_<feats>_<preset>.npy
  python -P src/final2.py mlp2|mlp3|mlp4                    -> work/test_<name>.npy
  python -P src/final2.py blend <out.csv> '<json spec>'      (same spec format as blend2.py)
No test-row grouping is used.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, TARGETS, WORK, load  # noqa: E402
from gbm2 import add_derived, featset, make_model  # noqa: E402


def sample_submission():
    return pd.read_csv(os.path.join(ROOT, "sample_submission.csv"), dtype={"sample_id": str})


def data():
    tr, te = load()
    tr, te = add_derived(tr), add_derived(te)
    te = te.set_index("sample_id").loc[sample_submission().sample_id].reset_index()
    return tr, te


def fit_gbm(t, fs, preset):
    tr, te = data()
    feats = featset(fs, tr, te)
    y = tr[t].to_numpy()
    k = ~np.isnan(y)
    X, Xt = tr[feats].to_numpy(np.float32)[k], te[feats].to_numpy(np.float32)
    seeds = 1 if preset.startswith(("ridge", "huberlin")) else 5
    preds = [make_model(preset, seed=s).fit(X, y[k]).predict(Xt) for s in range(seeds)]
    return np.mean(preds, 0)


def fit_mlp2(epochs=30):
    from cnn import prep_tab, train_predict

    tr, te = data()
    feats = [c for c in te.columns if c != "sample_id"]
    Xt_tr, Xt_te = prep_tab(tr, te, feats)
    Y = tr[TARGETS].to_numpy(np.float32)
    return np.mean([train_predict(None, Xt_tr, Y, None, Xt_te, epochs, False, seed=s) for s in range(5)], 0).T


def comp_oof(t, c):
    kind, name = c.split(":")
    if kind == "g":
        return np.load(os.path.join(WORK, f"oof2_{t}_{name}.npy"))
    return np.load(os.path.join(WORK, f"oof_{name}.npy"))[TARGETS.index(t)]


def comp_test(t, c):
    kind, name = c.split(":")
    if kind == "g":
        return np.load(os.path.join(WORK, f"test2_{t}_{name}.npy"))
    return np.load(os.path.join(WORK, f"test_{name}.npy"))[TARGETS.index(t)]


def blend(out, spec):
    tr, _ = data()
    ref = sample_submission()
    sub = ref.copy()
    for t in TARGETS:
        y = tr[t].to_numpy()
        k = ~np.isnan(y)
        X = np.stack([comp_oof(t, c) for c in spec[t]], 1)
        w, _ = nnls(X[k], y[k])
        sub[t] = np.round(np.stack([comp_test(t, c) for c in spec[t]], 1) @ w, 5)
        print(t, dict(zip(spec[t], np.round(w, 3).tolist())))
    assert np.isfinite(sub[TARGETS].to_numpy()).all() and len(sub) == len(ref)
    assert (sub.sample_id == ref.sample_id).all()
    sub.to_csv(out, index=False)
    print(sub[TARGETS].describe().loc[["mean", "std", "min", "max"]].round(3))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gbm":
        t, fs, p = sys.argv[2:5]
        P = fit_gbm(t, fs, p)
        np.save(os.path.join(WORK, f"test2_{t}_{fs}_{p}.npy"), P)
        print(t, fs, p, round(float(P.mean()), 3), round(float(P.std()), 3))
    elif cmd.startswith("mlp"):
        P = fit_mlp2({"mlp2": 30, "mlp3": 50, "mlp4": 80}[cmd])
        np.save(os.path.join(WORK, f"test_{cmd}.npy"), P)
        print(cmd, P.mean(1).round(3))
    elif cmd == "blend":
        blend(sys.argv[2], json.loads(sys.argv[3]))
