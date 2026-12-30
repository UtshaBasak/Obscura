"""Evaluate frozen-encoder embeddings for one target under repeated site-grouped CV.

Usage: python -P src/emb_eval.py <target> <encoder> <mode>
  mode ridge<alpha>   : ridge on the standardised embedding alone
  mode pca<k>_<feats>_<preset> : tree/ridge model on <feats> (gbm2 feature set) + first k PCA components
Writes work/oof2_<target>_emb-<encoder>-<mode>.npy (usable in blend2.py as g:emb-<encoder>-<mode>).
PCA/standardisation are fitted on train+test features without answers (allowed: rule 2.11.c).
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, load, repeated_group_folds  # noqa: E402
from gbm2 import add_derived, featset, make_model  # noqa: E402


def embedding_frame(enc, k=None):
    ids = pd.read_csv(os.path.join(WORK, "ids.csv"), dtype=str).sample_id.tolist()
    E = np.load(os.path.join(WORK, f"emb2_{enc}.npy"))
    E = (E - E.mean(0)) / (E.std(0) + 1e-6)
    if k:
        E = PCA(k, random_state=0).fit_transform(E)
    cols = [f"e{i}" for i in range(E.shape[1])]
    df = pd.DataFrame(E, columns=cols)
    df["sample_id"] = ids
    return df, cols


def data(enc, k=None):
    tr, te = load()
    tr, te = add_derived(tr), add_derived(te)
    ef, cols = embedding_frame(enc, k)
    return tr.merge(ef, on="sample_id", how="left"), te.merge(ef, on="sample_id", how="left"), cols


def run(target, enc, mode, reps=3):
    if mode.startswith("ridge"):
        tr, te, cols = data(enc)
        feats, preset = cols, mode
    else:
        k, rest = mode[3:].split("_", 1)
        fs, preset = rest.rsplit("_", 1)
        tr, te, cols = data(enc, int(k))
        feats = featset(fs, tr, te) + cols
    y = tr[target].to_numpy()
    X = tr[feats].to_numpy(np.float32)
    oofs = []
    for folds in repeated_group_folds(tr.site_key.to_numpy(), 5, reps):
        o = np.full(len(tr), np.nan)
        for fi, vi in folds:
            kk = fi[~np.isnan(y[fi])]
            o[vi] = make_model(preset).fit(X[kk], y[kk]).predict(X[vi])
        oofs.append(o)
    oof = np.mean(oofs, 0)
    m = ~np.isnan(y)
    grid = np.round(np.arange(0, 1.51, 0.05), 2)
    errs = [np.sqrt(np.mean((y[m] - a * oof[m]) ** 2)) for a in grid]
    line = {
        "target": target,
        "enc": enc,
        "mode": mode,
        "rmse": round(float(min(errs)), 4),
        "shrink": float(grid[int(np.argmin(errs))]),
        "per_rep": [round(float(np.sqrt(np.mean((y[m] - o[m]) ** 2))), 4) for o in oofs],
    }
    print(json.dumps(line), flush=True)
    with open(os.path.join(WORK, "cv_log_emb.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")
    np.save(os.path.join(WORK, f"oof2_{target}_emb-{enc}-{mode}.npy"), oof)


def fit_test(target, enc, mode):
    """Fit on all training rows (5 seeds for tree models) and save test predictions in sample_submission order."""
    from common import ROOT

    sub = pd.read_csv(os.path.join(ROOT, "sample_submission.csv"), dtype={"sample_id": str})
    if mode.startswith("ridge"):
        tr, te, cols = data(enc)
        feats, preset = cols, mode
    else:
        k, rest = mode[3:].split("_", 1)
        fs, preset = rest.rsplit("_", 1)
        tr, te, cols = data(enc, int(k))
        feats = featset(fs, tr, te) + cols
    te = te.set_index("sample_id").loc[sub.sample_id].reset_index()
    y = tr[target].to_numpy()
    kk = ~np.isnan(y)
    X, Xt = tr[feats].to_numpy(np.float32)[kk], te[feats].to_numpy(np.float32)
    seeds = 1 if preset.startswith("ridge") else 5
    P = np.mean([make_model(preset, seed=s).fit(X, y[kk]).predict(Xt) for s in range(seeds)], 0)
    assert np.isfinite(P).all() and len(P) == len(sub)
    np.save(os.path.join(WORK, f"test2_{target}_emb-{enc}-{mode}.npy"), P)
    print("fit", target, enc, mode, round(float(P.mean()), 3), round(float(P.std()), 3))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_test(*sys.argv[2:5])
    else:
        run(*sys.argv[1:4])
