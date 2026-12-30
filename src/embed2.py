"""Frozen embeddings from several public pretrained Sentinel-2 encoders (torchgeo weights).

Each encoder gets the band order and normalisation listed in its torchgeo weights metadata. The whole chip is
resized to the encoder's input size (no crop). Absent B10 (cirrus, not in L2A) is fed as zeros.
Usage: python -P src/embed2.py <name> [<name> ...]   -> work/emb2_<name>.npy  (order = work/ids.csv)
All weights are free, public, and were pretrained on Sentinel-2 imagery unrelated to the competition.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
L2A = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]  # chip bands 0..11
ALL13 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
SOFTCON_MEAN = [1612.9, 1397.6, 1322.3, 1373.1, 1561.0, 2108.4, 2390.7, 2318.7, 2581.0, 837.7, 22.0, 2195.2, 1537.4]
SOFTCON_STD = [791.0, 854.3, 878.7, 1144.9, 1127.5, 1164.2, 1276.0, 1249.5, 1345.9, 577.5, 47.5, 1340.0, 1142.9]


def spec(name):
    """(builder, band list, (mean, std) in DN units, input size)."""
    from torchgeo.models import ResNet50_Weights as R
    from torchgeo.models import ViTSmall16_Weights as V
    from torchgeo.models import resnet50, vit_small_patch16_224

    tenk = ([0.0] * 13, [10000.0] * 13)
    table = {
        "r50_dino": (lambda: resnet50(weights=R.SENTINEL2_ALL_DINO), ALL13, tenk, 224),
        "r50_decur": (lambda: resnet50(weights=R.SENTINEL2_ALL_DECUR), ALL13, tenk, 224),
        "r50_softcon": (lambda: resnet50(weights=R.SENTINEL2_ALL_SOFTCON), ALL13, (SOFTCON_MEAN, SOFTCON_STD), 224),
        "r50_closp": (lambda: resnet50(weights=R.SENTINEL2_ALL_CLOSP), ALL13, tenk, 224),
        "r50_seco": (lambda: resnet50(weights=R.SENTINEL2_ALL_SECO_ECO), L2A, ([0.0] * 12, [10000.0] * 12), 224),
        "r50_satlas": (
            lambda: resnet50(weights=R.SENTINEL2_SI_MS_SATLAS),
            ["B4", "B3", "B2", "B5", "B6", "B7", "B8", "B11", "B12"],
            # RGB as ESA true-colour image (0-2000 DN -> 0-255, then /255 per the weights);
            # other bands DN/8160; all clipped to [0, 1] as in Satlas preprocessing
            ([0.0] * 9, [2000.0] * 3 + [8160.0] * 6),
            256,
        ),
        "vits_dino": (lambda: vit_small_patch16_224(weights=V.SENTINEL2_ALL_DINO), ALL13, tenk, 224),
        "vits_mae": (lambda: vit_small_patch16_224(weights=V.SENTINEL2_ALL_MAE), ALL13, tenk, 224),
    }
    return table[name]


class Chips(Dataset):
    def __init__(self, ids, bands, mean, std, size):
        self.ids, self.size = ids, size
        self.bands = bands
        self.clip01 = len(bands) == 9
        self.mean = np.array(mean, np.float32)[:, None, None]
        self.std = np.array(std, np.float32)[:, None, None]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        a = tifffile.imread(os.path.join(ROOT, "images", f"{self.ids[i]}.tif"))[..., :12].astype(np.float32)
        a = a.transpose(2, 0, 1)
        planes = [np.zeros_like(a[0]) if b == "B10" else a[L2A.index(b)] for b in self.bands]
        x = np.stack(planes)
        x = (np.minimum(x, 15000.0) - self.mean) / self.std
        if self.clip01:
            x = np.clip(x, 0.0, 1.0)
        t = torch.from_numpy(x)
        return torch.nn.functional.interpolate(
            t[None], size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False
        )[0]


def run(name):
    build, bands, (mean, std), size = spec(name)
    model = build()
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(0)
    model = model.cuda().eval()
    ids = pd.read_csv(os.path.join(WORK, "ids.csv"), dtype=str).sample_id.tolist()
    dl = DataLoader(Chips(ids, bands, mean, std, size), batch_size=32, num_workers=6)
    out = []
    t0 = time.time()
    with torch.no_grad():
        for x in dl:
            x = x.cuda()
            f = (model(x) + model(torch.flip(x, dims=[3]))) / 2
            out.append(f.float().cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    np.save(os.path.join(WORK, f"emb2_{name}.npy"), E)
    print(name, E.shape, f"{time.time() - t0:.0f}s", "nan" if np.isnan(E).any() else "ok", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
