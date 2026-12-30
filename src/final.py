"""Fit the image CNN (component ``cnn18``) on all training rows and predict the test rows.

Usage: python -P src/final.py fit cnn18   -> work/test_cnn18.npy (5 targets x test rows)
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, TARGETS, WORK, load  # noqa: E402

EPOCHS, SEEDS = 12, 3
FLARE_PREFIX = ("fa_", "fb_", "fc_", "sat_", "hot_excess", "b12_frac")


def fit_cnn():
    from cnn import prep_tab, train_predict

    sub = pd.read_csv(os.path.join(ROOT, "sample_submission.csv"), dtype={"sample_id": str})
    tr, te = load()
    te = te.set_index("sample_id").loc[sub.sample_id].reset_index()
    # the out-of-fold run of this component predates the flare features: keep the same inputs
    feats = [c for c in te.columns if c != "sample_id" and not c.startswith(FLARE_PREFIX)]
    Xt_tr, Xt_te = prep_tab(tr, te, feats)
    ids = pd.read_csv(os.path.join(WORK, "ids.csv"), dtype=str).sample_id.tolist()
    pos = {s: i for i, s in enumerate(ids)}
    A = np.load(os.path.join(WORK, "chips96.npy"), mmap_mode="r")
    Xi_tr = np.asarray(A[[pos[s] for s in tr.sample_id]])
    Xi_te = np.asarray(A[[pos[s] for s in te.sample_id]])
    Y = tr[TARGETS].to_numpy(np.float32)
    preds = [train_predict(Xi_tr, Xt_tr, Y, Xi_te, Xt_te, EPOCHS, True, seed=s) for s in range(SEEDS)]
    return np.mean(preds, 0).T


if __name__ == "__main__":
    if sys.argv[1:] != ["fit", "cnn18"]:
        sys.exit(__doc__)
    P = fit_cnn()
    np.save(os.path.join(WORK, "test_cnn18.npy"), P)
    print("cnn18", P.shape, P.mean(1).round(3))
