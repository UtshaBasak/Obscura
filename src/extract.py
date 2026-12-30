"""Read every chip once: rich summary features + downsampled tensors for a CNN.

Outputs (in work/):
  chip_feats.pkl  one row per sample_id, ~250 hand-made chip features
  chips96.npy         float16 (N, C, 96, 96) downsampled chips, order = ids.csv
  ids.csv             sample_id order of chips96.npy
"""

import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "images")
WORK = os.path.join(ROOT, "work")
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "SCL", "CLDPRB"]
BI = {b: i for i, b in enumerate(BANDS)}
CLOUD = (3, 8, 9, 10)
S = 96  # CNN resolution


def pct(v, qs):
    return np.percentile(v, qs) if v.size else np.zeros(len(qs))


def blob_stats(mask):
    """Number of 8x8 cells containing hot pixels and the largest cell count (cheap blob proxy)."""
    h, w = mask.shape
    cells = mask[: h // 8 * 8, : w // 8 * 8].reshape(h // 8, 8, w // 8, 8).sum(axis=(1, 3))
    return float((cells > 0).sum()), float(cells.max())


def features(chip):
    r = {b: chip[..., BI[b]].astype(np.float32) * 1e-4 for b in BANDS[:12]}
    scl = chip[..., BI["SCL"]].astype(np.int32)
    cp = chip[..., BI["CLDPRB"]].astype(np.float32)
    has = chip[..., BI["B4"]] > 0
    clear = has & ~np.isin(scl, CLOUD) & (cp < 40)
    mask = clear if clear.sum() >= 500 else has
    if mask.sum() < 10:
        mask = np.ones_like(has)
    out = {
        "f_nodata": 1 - has.mean(),
        "f_clear": clear.mean(),
        "f_cp_mean": cp[has].mean() if has.any() else 0,
        "f_cp_p90": pct(cp[has], [90])[0] if has.any() else 0,
    }
    for k in range(12):
        out[f"f_scl{k}"] = float((scl == k).mean())
    # per-band stats over valid pixels
    for b in BANDS[:12]:
        v = r[b][mask]
        p = pct(v, [5, 25, 50, 75, 95, 99, 99.9])
        out.update(
            {
                f"{b}_mean": v.mean(),
                f"{b}_std": v.std(),
                f"{b}_p5": p[0],
                f"{b}_p25": p[1],
                f"{b}_p50": p[2],
                f"{b}_p75": p[3],
                f"{b}_p95": p[4],
                f"{b}_p99": p[5],
                f"{b}_p999": p[6],
                f"{b}_max": v.max(),
            }
        )
    eps = 1e-6
    idx = {
        "ndvi": (r["B8"] - r["B4"]) / (r["B8"] + r["B4"] + eps),
        "ndwi": (r["B3"] - r["B8"]) / (r["B3"] + r["B8"] + eps),
        "mndwi": (r["B3"] - r["B11"]) / (r["B3"] + r["B11"] + eps),
        "ndbi": (r["B11"] - r["B8"]) / (r["B11"] + r["B8"] + eps),
        "nbr": (r["B8"] - r["B12"]) / (r["B8"] + r["B12"] + eps),
        "nbr2": (r["B11"] - r["B12"]) / (r["B11"] + r["B12"] + eps),
        "tai": (r["B12"] - r["B11"]) / (r["B8A"] + eps),
        "r1211": r["B12"] / (r["B11"] + eps),
        "bsi": ((r["B11"] + r["B4"]) - (r["B8"] + r["B2"])) / ((r["B11"] + r["B4"]) + (r["B8"] + r["B2"]) + eps),
        "bright": (r["B2"] + r["B3"] + r["B4"]) / 3,
    }
    for name, a in idx.items():
        v = a[mask]
        p = pct(v, [5, 25, 50, 75, 95, 99])
        out.update(
            {
                f"i_{name}_mean": v.mean(),
                f"i_{name}_std": v.std(),
                f"i_{name}_p5": p[0],
                f"i_{name}_p25": p[1],
                f"i_{name}_p50": p[2],
                f"i_{name}_p75": p[3],
                f"i_{name}_p95": p[4],
                f"i_{name}_p99": p[5],
            }
        )
    # land-cover fractions on valid pixels
    nd = idx["ndvi"][mask]
    out.update(
        {
            "lc_veg": (nd > 0.4).mean(),
            "lc_sparse": ((nd > 0.15) & (nd <= 0.4)).mean(),
            "lc_bare": (nd <= 0.15).mean(),
            "lc_water": (idx["mndwi"][mask] > 0.2).mean(),
            "lc_built": ((idx["ndbi"][mask] > 0) & (nd < 0.2)).mean(),
        }
    )
    # hot / flare pixels (use all data pixels: flares can be flagged as cloud/saturated)
    b12, _b11, _b8a = r["B12"], r["B11"], r["B8A"]
    tai = idx["tai"]
    for thr in (0.3, 0.5, 0.8, 1.2):
        hm = has & (b12 > thr)
        out[f"hot12_{thr}"] = hm.mean()
    for thr in (0.15, 0.3, 0.5):
        hm = has & (tai > thr) & (b12 > 0.15)
        out[f"tai_{thr}"] = hm.mean()
        n, mx = blob_stats(hm)
        out[f"tai_{thr}_cells"], out[f"tai_{thr}_cellmax"] = n, mx
    out["sat_any"] = float((scl == 1).sum())
    out["b12_top20"] = np.sort(b12[has])[-20:].mean() if has.sum() > 20 else 0
    out["tai_top20"] = np.sort(tai[has])[-20:].mean() if has.sum() > 20 else 0
    out["r1211_top20"] = np.sort(idx["r1211"][has & (b12 > 0.1)])[-20:].mean() if (has & (b12 > 0.1)).sum() > 20 else 0
    # texture
    for b in ("B4", "B8", "B11", "B12"):
        a = r[b]
        gy, gx = np.abs(np.diff(a, axis=0))[:, :-1], np.abs(np.diff(a, axis=1))[:-1, :]
        g = (gx + gy)[mask[:-1, :-1]]
        out[f"tex_{b}_mean"], out[f"tex_{b}_p95"] = g.mean() if g.size else 0, pct(g, [95])[0] if g.size else 0
    # centre (facility) vs whole
    h, w = has.shape
    c = (slice(h // 3, 2 * h // 3), slice(w // 3, 2 * w // 3))
    cm = mask[c]
    for b in ("B4", "B8", "B11", "B12"):
        v = r[b][c][cm]
        out[f"ctr_{b}_mean"] = v.mean() if v.size else np.nan
        out[f"ctr_{b}_diff"] = out[f"ctr_{b}_mean"] - out[f"{b}_mean"]
    out["ctr_ndvi"] = idx["ndvi"][c][cm].mean() if cm.any() else np.nan
    out["ctr_tai_p99"] = pct(tai[c][has[c]], [99])[0] if has[c].any() else 0
    return out


def downsample(chip):
    """(14, S, S) area-mean + (2, S, S) max-pool of B11/B12 to keep hot spots."""
    a = chip.astype(np.float32)
    k = a.shape[0] // S
    a = a[: S * k, : S * k].reshape(S, k, S, k, a.shape[-1])
    mean = a.mean(axis=(1, 3))
    mx = a[..., [BI["B11"], BI["B12"]]].max(axis=(1, 3))
    # SCL: keep fraction of cloud classes instead of averaging labels
    sclblk = a[..., BI["SCL"]]
    cloudfrac = np.isin(sclblk, CLOUD).mean(axis=(1, 3))
    mean[..., BI["SCL"]] = cloudfrac
    out = np.concatenate([mean, mx], axis=-1).transpose(2, 0, 1)
    out[:12] *= 1e-4
    out[14:16] *= 1e-4
    out[13] *= 0.01
    return out.astype(np.float16)


def work(sid):
    chip = tifffile.imread(os.path.join(IMG, f"{sid}.tif"))
    f = features(chip)
    f["sample_id"] = sid
    return f, downsample(chip)


def main():
    os.makedirs(WORK, exist_ok=True)
    dt = {"sample_id": str}
    tr = pd.read_csv(os.path.join(ROOT, "train.csv"), dtype=dt)
    te = pd.read_csv(os.path.join(ROOT, "test.csv"), dtype=dt)
    ids = list(tr.sample_id) + list(te.sample_id)
    if len(sys.argv) > 1:
        ids = ids[: int(sys.argv[1])]
    arr = np.lib.format.open_memmap(
        os.path.join(WORK, "chips96.npy"), mode="w+", dtype=np.float16, shape=(len(ids), 16, S, S)
    )
    rows = []
    t0 = time.time()
    with Pool(10) as pool:
        for i, (f, d) in enumerate(pool.imap(work, ids, chunksize=8)):
            rows.append(f)
            arr[i] = d
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    arr.flush()
    pd.DataFrame(rows).to_pickle(os.path.join(WORK, "chip_feats.pkl"))
    pd.Series(ids, name="sample_id").to_csv(os.path.join(WORK, "ids.csv"), index=False)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
