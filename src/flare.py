"""Extra hot-spot (gas flare / furnace) features at full resolution. Writes work/flare_feats.pkl."""

import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")


def feats(sid):
    a = tifffile.imread(os.path.join(ROOT, "images", f"{sid}.tif")).astype(np.float32)
    b8a, b11, b12 = a[..., 8] * 1e-4, a[..., 10] * 1e-4, a[..., 11] * 1e-4
    scl = a[..., 12]
    has = a[..., 3] > 0
    n = max(has.sum(), 1)
    out = {"sample_id": sid}
    defs = {
        "fa": has & (b12 > 0.4) & (b12 > b11) & (b12 > 1.5 * b8a),
        "fb": has & (b12 > 0.25) & (b12 > 1.1 * b11) & (b11 > b8a),
        "fc": has & (b12 > 0.8) & (b12 >= b11),
        "sat": has & (scl == 1),
    }
    for k, m in defs.items():
        lab, nc = ndimage.label(m, structure=np.ones((3, 3)))
        out[f"{k}_frac"] = m.sum() / n
        out[f"{k}_ncomp"] = nc
        out[f"{k}_energy"] = float(np.clip(b12[m] - b11[m], 0, None).sum())
        if nc:
            sizes = ndimage.sum(m, lab, range(1, nc + 1))
            out[f"{k}_maxcomp"] = float(sizes.max())
            out[f"{k}_maxcomp_rel"] = float(sizes.max() / n * 1e4)
            # spread: distance of hot components from centre of the frame
            cy, cx = np.array(ndimage.center_of_mass(m, lab, range(1, nc + 1))).T
            h, w = m.shape
            out[f"{k}_dist_ctr"] = float(np.min(np.hypot(cy - h / 2, cx - w / 2)) / h)
        else:
            out[f"{k}_maxcomp"] = 0.0
            out[f"{k}_maxcomp_rel"] = 0.0
            out[f"{k}_dist_ctr"] = 1.0
    # strongest local hot excess
    ex = np.where(has, b12 - np.maximum(b11, b8a), -1)
    out["hot_excess_max"] = float(ex.max())
    out["hot_excess_top10"] = float(np.sort(ex.ravel())[-10:].mean())
    out["b12_frac_gt1"] = float((has & (b12 > 1.0)).sum() / n)
    return out


def main():
    ids = pd.read_csv(os.path.join(WORK, "ids.csv"), dtype=str).sample_id.tolist()
    t0 = time.time()
    with Pool(6) as p:
        rows = p.map(feats, ids, chunksize=16)
    pd.DataFrame(rows).to_pickle(os.path.join(WORK, "flare_feats.pkl"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
