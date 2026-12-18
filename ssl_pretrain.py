"""
ssl_pretrain.py - self-supervised pretraining on Asia waveforms (labels are NOT used).

Method: contrastive learning (SimCLR). Two randomly augmented views of the same trace should give similar
features, views of different traces different features (NT-Xent loss, temperature 0.1).
Augmentations: random 80 s crop (time shift 0-10 s), polarity flip, Gaussian noise, random time mask (0-8 s).
Data: Asia train years only (2019-2021); validation (2022) and test (2023) are never seen during pretraining.
Encoder: the same SeisCNN as in train_cnn.py, so it can be fine-tuned with  python train_cnn.py ft_SSL

Every --probe-every epochs: linear probe = logistic regression on frozen features (10k train traces) -> val AUC.
At the end: linear probe on all train traces -> metrics on val/test (exp name "ssl_linear_probe").

  python ssl_pretrain.py              # full run (about 1 h on the Spark)
  python ssl_pretrain.py --quick      # tiny test
Outputs: results/ssl/{encoder.pt, history.csv, metrics.csv, by_distance.csv, DONE}
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import sd_common as C
from train_cnn import EVAL_START, L, MAX_SHIFT, SeisCNN, amp, crop


def augment(Xd, idx, dev):
    n = len(idx)
    starts = torch.randint(0, MAX_SHIFT + 1, (n,), device=dev)
    x = crop(Xd, idx, starts)
    x = x * torch.where(torch.rand(n, 1, 1, device=dev) < 0.5, -1.0, 1.0)
    x = x + torch.randn_like(x) * (torch.rand(n, 1, 1, device=dev) * 0.05)
    # time mask: zero a random segment of 0-8 s on all components, for half of the traces
    mlen = (torch.rand(n, device=dev) * 400).long() * (torch.rand(n, device=dev) < 0.5)
    mstart = (torch.rand(n, device=dev) * (L - mlen)).long()
    t = torch.arange(L, device=dev)[None]
    mask = (t >= mstart[:, None]) & (t < (mstart + mlen)[:, None])
    return x.masked_fill(mask[:, None, :], 0.0)


def nt_xent(z1, z2, temp):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / temp
    n = z1.shape[0]
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


@torch.no_grad()
def embed(model, Xd, idx_np, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(idx_np), bs):
        idx = torch.as_tensor(idx_np[i:i + bs], device=dev)
        starts = torch.full((len(idx),), EVAL_START, device=dev, dtype=torch.long)
        with amp(dev):
            f = model.features(crop(Xd, idx, starts))
        out.append(f.float().cpu().numpy())
    return np.concatenate(out)


def probe(model, Xd, y, tr, va, dev):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(embed(model, Xd, tr, dev), y[tr])
    return clf, clf.predict_proba(embed(model, Xd, va, dev))[:, 1]


def main():
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.quick:
        C.RESULTS = os.path.join(C.HERE, "results_quick")
        a.epochs, a.batch, a.probe_every = 2, 64, 1
    out = os.path.join(C.RESULTS, "ssl")
    if os.path.exists(os.path.join(out, "DONE")) and not a.force:
        C.log("ssl: already done, skipping")
        return
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    meta, X = C.load_asia(limit_per_year=300 if a.quick else 0)
    C.log("preprocessing Asia ...")
    C.preprocess(X)
    Xd = torch.from_numpy(X).to(dev)
    del X
    y = meta.label.values.astype(int)
    tr = np.where(meta.split == "train")[0]
    va = np.where(meta.split == "val")[0]
    te = np.where(meta.split == "test")[0]
    tr_probe = rng.choice(tr, size=min(10000, len(tr)), replace=False)
    C.log(f"SSL on {len(tr)} Asia train traces (2019-2021), labels not used")

    model = SeisCNN().to(dev)
    proj = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 128)).to(dev)
    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    steps = len(tr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(a.epochs * steps, 1),
                                                pct_start=0.05)
    hist = []
    for ep in range(1, a.epochs + 1):
        model.train()
        proj.train()
        perm = rng.permutation(tr)
        t0, tot, n = time.time(), torch.zeros((), device=dev), 0
        for i in range(0, steps * a.batch, a.batch):          # drop the last incomplete batch
            idx = torch.as_tensor(perm[i:i + a.batch], device=dev)
            with amp(dev):
                z1 = proj(model.features(augment(Xd, idx, dev)))
                z2 = proj(model.features(augment(Xd, idx, dev)))
            loss = nt_xent(z1.float(), z2.float(), a.temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(idx)
            n += len(idx)
        h = {"epoch": ep, "loss": float(tot) / max(n, 1), "sec": time.time() - t0, "probe_val_auc": np.nan}
        if ep % a.probe_every == 0 or ep == a.epochs:
            _, pv = probe(model, Xd, y, tr_probe, va, dev)
            h["probe_val_auc"] = roc_auc_score(y[va], pv)
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "probe_val_auc": h["probe_val_auc"],
                        "input_len": L, "eval_start": EVAL_START, "method": "SimCLR on Asia 2019-2021"},
                       os.path.join(out, "encoder.pt"))
        hist.append(h)
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        C.log(f"  epoch {ep:3d}/{a.epochs}  loss {h['loss']:.4f}  ({h['sec']:.0f} s)"
              + (f"  linear-probe val AUC {h['probe_val_auc']:.4f}" if not math.isnan(h["probe_val_auc"]) else ""))

    C.log("final linear probe on all train traces ...")
    clf, pv = probe(model, Xd, y, tr, va, dev)
    pt = clf.predict_proba(embed(model, Xd, te, dev))[:, 1]
    thr = C.best_threshold(y[va], pv)
    rows = C.evaluate(meta.iloc[va], pv, thr, "ssl_linear_probe", "asia_val") + \
        C.evaluate(meta.iloc[te], pt, thr, "ssl_linear_probe", "asia_test")
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pd.DataFrame(C.by_distance(meta.iloc[te], pt, thr, "ssl_linear_probe", "asia_test")) \
        .to_csv(os.path.join(out, "by_distance.csv"), index=False)
    print(met[met.subset == "all"][["data", "level", "auc", "bal_acc", "f1_expl"]].round(4).to_string(index=False))
    open(os.path.join(out, "DONE"), "w").close()
    C.log(f"ssl finished -> {out}")


if __name__ == "__main__":
    main()
