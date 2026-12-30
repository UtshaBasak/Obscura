"""Multi-task CNN: pretrained SSL4EO-S12 ResNet18 on the chip + MLP on table/chip features.

Masked MSE over the five targets (blank targets skipped). Site-grouped CV.
Usage: python -P src/cnn.py [tag] [epochs] [repeats]
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TARGETS, WORK, decompose, load, repeated_group_folds, score  # noqa: E402

DEV = "cuda"


def build_backbone():
    from torchgeo.models import ResNet18_Weights, resnet18

    m = resnet18(weights=ResNet18_Weights.SENTINEL2_ALL_MOCO)
    m.fc = nn.Identity()
    return m


class Net(nn.Module):
    def __init__(self, n_tab, img=True):
        super().__init__()
        self.img = img
        self.backbone = build_backbone() if img else None
        d_img = 512 if img else 0
        self.tab = nn.Sequential(nn.Linear(n_tab, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 128), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(d_img + 128, 128), nn.GELU(), nn.Linear(128, 5))

    def forward(self, x, t):
        h = [self.tab(t)]
        if self.img:
            h.insert(0, self.backbone(x))
        return self.head(torch.cat(h, 1))


def to_13(x):
    """(B,16,H,W) cached chip -> 13 SSL4EO bands with zero B10, upsampled to 192."""
    b = x[:, :12]
    b = torch.cat([b[:, :10], torch.zeros_like(b[:, :1]), b[:, 10:12]], 1)
    b = torch.clamp(b, 0, 1.5)
    return F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)


def augment(x):
    if np.random.rand() < 0.5:
        x = torch.flip(x, [3])
    if np.random.rand() < 0.5:
        x = torch.flip(x, [2])
    k = np.random.randint(4)
    return torch.rot90(x, k, [2, 3])


def masked_mse(p, y, w):
    m = ~torch.isnan(y)
    d = torch.where(m, p - torch.nan_to_num(y), torch.zeros_like(p))
    return ((d**2) * w).sum() / (m.float() * w).sum().clamp(min=1)


def train_predict(Xi_f, Xt_f, Y_f, Xi_p, Xt_p, epochs, img, seed=0, lr=3e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(Xt_f.shape[1], img).to(DEV)
    bb = [p for n, p in net.named_parameters() if n.startswith("backbone")]
    other = [p for n, p in net.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": bb, "lr": lr * 0.3}, {"params": other, "lr": lr}], weight_decay=0.05)
    n = len(Y_f)
    bs = 64
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr * 0.3, lr], total_steps=steps, pct_start=0.15)
    w = torch.ones(5, device=DEV)
    Yt = torch.tensor(Y_f, dtype=torch.float32)
    Tt = torch.tensor(Xt_f, dtype=torch.float32)
    for _ep in range(epochs):
        net.train()
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            t = Tt[idx].to(DEV)
            t = t + 0.05 * torch.randn_like(t)
            y = Yt[idx].to(DEV)
            x = augment(to_13(torch.from_numpy(Xi_f[idx].astype(np.float32)).to(DEV))) if img else None
            p = net(x, t)
            loss = masked_mse(p.float(), y, w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    out = []
    Tp = torch.tensor(Xt_p, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(Xt_p), 128):
            t = Tp[i : i + 128].to(DEV)
            if img:
                x = to_13(torch.from_numpy(Xi_p[i : i + 128].astype(np.float32)).to(DEV))
                p = (
                    sum(
                        net(torch.rot90(torch.flip(x, [3]) if f else x, k, [2, 3]), t) for k in range(4) for f in (0, 1)
                    )
                    / 8
                )
            else:
                p = net(None, t)
            out.append(p.float().cpu().numpy())
    return np.concatenate(out)


def prep_tab(tr, te, feats):
    X = pd.concat([tr[feats], te[feats]]).astype(float)
    X = X.fillna(X.median())
    # rank-gauss-ish robust scaling fitted on train+test features (no targets)
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    X = X.clip(lo, hi, axis=1)
    X = (X - X.mean()) / (X.std() + 1e-6)
    return X.iloc[: len(tr)].to_numpy(np.float32), X.iloc[len(tr) :].to_numpy(np.float32)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "cnn"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    img = not tag.startswith("mlp")
    tr, te = load()
    from gbm2 import add_derived

    tr, te = add_derived(tr), add_derived(te)
    feats = [c for c in te.columns if c != "sample_id"]
    if tag in ("cnn18", "mlp"):
        # these runs predate src/flare.py and the derived features; keep them reproducible
        feats = [
            c for c in feats if not c.startswith(("fa_", "fb_", "fc_", "sat_", "hot_excess", "b12_frac", "nx_", "fx_"))
        ]
    Xt_tr, Xt_te = prep_tab(tr, te, feats)
    ids = pd.read_csv(os.path.join(WORK, "ids.csv"), dtype=str).sample_id.tolist()
    pos = {s: i for i, s in enumerate(ids)}
    A = np.load(os.path.join(WORK, "chips96.npy"))
    Xi_tr = A[[pos[s] for s in tr.sample_id]]
    Y = tr[TARGETS].to_numpy(np.float32)
    folds_list = repeated_group_folds(tr.site_key.to_numpy(), 5, reps)
    oof = np.zeros((len(tr), 5))
    t0 = time.time()
    for r, folds in enumerate(folds_list):
        for f, (fi, vi) in enumerate(folds):
            oof[vi] += train_predict(Xi_tr[fi], Xt_tr[fi], Y[fi], Xi_tr[vi], Xt_tr[vi], epochs, img, seed=r) / reps
            print(f"rep {r} fold {f} {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(WORK, f"oof_{tag}.npy"), oof.T)
    P = {t: oof[:, i] for i, t in enumerate(TARGETS)}
    s = score(tr[TARGETS], P)
    sh = {}
    for i, t in enumerate(TARGETS):
        k = ~np.isnan(Y[:, i])
        grid = np.arange(0, 1.51, 0.05)
        sh[t] = float(grid[np.argmin([np.sqrt(np.mean((Y[k, i] - a * oof[k, i]) ** 2)) for a in grid])])
    s2 = score(tr[TARGETS], {t: sh[t] * P[t] for t in TARGETS})
    dec = decompose(tr[TARGETS], {t: sh[t] * P[t] for t in TARGETS}, tr.site_key.to_numpy())
    line = {
        "name": tag,
        "epochs": epochs,
        "raw": {k: round(v, 4) for k, v in s.items()},
        "shrunk": {k: round(v, 4) for k, v in s2.items()},
        "shrink": sh,
        "between_mse": dec.between.round(3).to_dict(),
        "within_mse": dec.within.round(3).to_dict(),
    }
    print(json.dumps(line))
    with open(os.path.join(WORK, "cv_log.jsonl"), "a") as fh:
        fh.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
