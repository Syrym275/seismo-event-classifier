"""
adapt_region.py - how many labeled events does the model need to adapt to a region it has never seen?

For each region: take the network trained WITHOUT it (scratch_no-<region>, spec_scratch_no-<region>) and
  zero    test it as it is (zero-shot)
  adapt   fine-tune it on N labeled events of the region (years 2019-2021), then test
  local   train a new network from random weights on the same N events, then test (what if we had no other regions?)
Test = the region's 2023 events. The number of training steps is fixed in advance and the last version is kept, so no
extra labeled data of the region is needed for early stopping. N counts events; classes keep their natural share.

  python adapt_region.py                      # waveform CNN, 3 seeds
  python adapt_region.py --arch spec          # spectrogram CNN (needs spec_scratch_no-<region>)
Safe to re-run: finished runs are skipped. Results: results/adapt/<name>.csv.gz (predictions), results/adapt/summary.csv
"""
import argparse
import glob
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import sd_common as C
from spec_model import SpecCNN
from train_cnn import MAX_SHIFT, REGIONS, SeisCNN, amp, crop, predict

BATCH = 64


def train(model, Xd, y, idx, lr, dev, seed):
    """Fixed schedule: at least 300 steps, at least 8 passes, at most 60 passes."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    per = max(1, math.ceil(len(idx) / BATCH))
    epochs = int(np.clip(math.ceil(300 / per), 8, 60))
    yd = torch.as_tensor(y, dtype=torch.float32, device=dev)
    pos = float(np.clip(y[idx].mean(), 1e-3, 1 - 1e-3))
    w = torch.tensor(min((1 - pos) / pos, 20.0), device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per, pct_start=0.1)
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(idx)
        for i in range(0, len(perm), BATCH):
            b = torch.as_tensor(perm[i:i + BATCH], device=dev)
            if len(b) < 4:
                continue
            x = crop(Xd, b, torch.randint(0, MAX_SHIFT + 1, (len(b),), device=dev))
            x = x * torch.where(torch.rand(len(b), 1, 1, device=dev) < 0.5, -1.0, 1.0)
            with amp(dev):
                z = model(x)
            loss = F.binary_cross_entropy_with_logits(z.float(), yd[b], pos_weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return epochs * per


def scores(q):
    ev = q.groupby("event_id").agg(label=("label", "first"), month=("month", "first"), p=("p", "mean"))
    k = ~ev.month.isin([1, 12])
    return roc_auc_score(ev.label, ev.p), roc_auc_score(ev.label[k], ev.p[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="wave", choices=("wave", "spec"))
    ap.add_argument("--regions", default="kz,kg,xj,tj")
    ap.add_argument("--events", default="100,300,1000,0", help="0 = all training events of the region")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--results", default=C.RESULTS)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(a.results, "adapt")
    os.makedirs(out, exist_ok=True)
    cls, base = (SeisCNN, "scratch") if a.arch == "wave" else (SpecCNN, "spec_scratch")

    meta, X = C.load_asia()
    C.log("preprocessing ...")
    Xd = torch.from_numpy(C.preprocess(X)).to(dev)
    y = meta.label.values.astype(int)
    meta["month"] = (pd.to_datetime(meta.source_origin_time, utc=True, format="ISO8601") + pd.Timedelta(hours=6)).dt.month
    for seed in (int(s) for s in a.seeds.split(",")):
        for r in a.regions.split(","):
            src = os.path.join(a.results, f"{base}_no-{r}" + (f"_s{seed}" if seed else ""), "model_best.pt")
            if not os.path.exists(os.path.join(os.path.dirname(src), "DONE")):        # never use a half-trained network
                C.log(f"{src} is not finished yet, skipping")
                continue
            weights = torch.load(src, map_location=dev, weights_only=False)["state_dict"]
            here = meta.source_region.isin(REGIONS[r]).values
            tr = np.where((meta.split == "train").values & here)[0]
            te = np.where((meta.split == "test").values & here)[0]
            total = meta.event_id.iloc[tr].nunique()
            jobs = [("zero", 0)] + [(m, n) for n in map(int, a.events.split(",")) for m in ("adapt", "local")]
            for mode, n in jobs:
                name = f"{a.arch}_{r}_{mode}_{n if n or mode == 'zero' else 'all'}_s{seed}"
                f = os.path.join(out, name + ".csv.gz")
                if os.path.exists(f):
                    continue
                t0, torch_seed = time.time(), seed
                torch.manual_seed(torch_seed)
                model = cls().to(dev)
                if mode != "local":
                    model.load_state_dict(weights)
                idx, steps = tr[:0], 0
                if mode != "zero":
                    idx = C.subsample_events(meta, tr, n / total if n else 1.0, seed) if n < total else tr
                    steps = train(model, Xd, y, idx, 3e-4 if mode == "adapt" else 1e-3, dev, seed)
                q = meta.iloc[te][["event_id", "label", "month"]].assign(p=predict(model, Xd, te, dev))
                q.to_csv(f + ".tmp", index=False, compression="gzip")
                os.replace(f + ".tmp", f)
                s = scores(q)
                sub = meta.iloc[idx].drop_duplicates("event_id")
                row = pd.DataFrame([{"arch": a.arch, "region": r, "mode": mode, "n": len(sub), "n_expl": int(sub.label.sum()),
                                     "wanted": n if n or mode == "zero" else "all", "seed": seed, "steps": steps,
                                     "auc_catalog": s[0], "auc_months": s[1]}])
                row.to_csv(f.replace(".csv.gz", ".row.csv"), index=False)
                C.log(f"{name:28s} events {len(sub):5d} (explosions {int(sub.label.sum()):4d})  AUC {s[0]:.3f}  "
                      f"without 2 months {s[1]:.3f}  ({time.time() - t0:.0f} s)")
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, "*.row.csv"))])
    d.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(d.groupby(["arch", "region", "mode", "wanted"]).auc_months.agg(["mean", "std", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
