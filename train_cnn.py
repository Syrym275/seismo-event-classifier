"""
train_cnn.py - CNN experiments on waveforms.

Experiments (names = result folders in results/):
  scratch      train on Asia only (train 2019-2021, validate 2022, test 2023)
  pre_<S>      pretrain on PNW candidate set S (A, B, C, D, E), then evaluate it zero-shot on Asia
  ft_<S>       fine-tune pre_<S> on Asia (same split as scratch)

  python train_cnn.py all                      # scratch, then pre_C ft_C, pre_A ft_A, ... (finished ones are skipped)
  python train_cnn.py scratch pre_C ft_C       # only these
  python train_cnn.py all --quick              # tiny test run, results in results_quick/
  python train_cnn.py all --seeds 1,2          # repeat everything with other random seeds
  python train_cnn.py scratch ft_C ft_SSL --fracs 0.05,0.1,0.25,0.5 --seeds 0,1,2   # learning curves
  ft_SSL       fine-tune the self-supervised encoder from ssl_pretrain.py (results/ssl/encoder.pt)

Other ways to fine-tune (add the name after the set): ft_C_lowlr, ft_C_freeze, ft_C_head, ft_C_layerwise
  lowlr      all layers, 10x smaller learning rate (3e-5)
  freeze     stem and first 3 blocks stay as pretrained, the rest is trained
  head       only the last layer is trained
  layerwise  every layer is trained, each earlier layer with half the learning rate of the next one
  scratch_lowlr   scratch with the fine-tuning learning rate (3e-4), so scratch also gets a second setting

Second model type (2D CNN on spectrograms, spec_model.py): spec_scratch, spec_pre_C, spec_ft_C

Other network types (more_models.py): gru_scratch (CNN + RNN), trf_scratch (CNN + transformer), hyb_scratch (CNN + 36 features)
Ablation: --ablate noaug (no time shift and flip), nofilter (no 1-20 Hz filter), zonly (vertical direction only),
  noweight (no class weights). Result folders get _abl-<name>.

Unseen regions (REGIONS below):
  python train_cnn.py scratch --holdout kz,kg,xj,tj             # train and validate WITHOUT the region, test on it
  python train_cnn.py scratch --holdout kz,kg,xj,tj --control   # same training size, but the region is included
The control drops as many random events per class as the holdout does. Holdout minus control is therefore the effect
of never having seen the region, not of having less data. Both are tested on the region's 2023 events.

Result folder names: <exp>[_no-<region> or _ctl-<region>][_eqkeep<k>][_f<fraction>][_s<seed>]
(seed 0 and fraction 1 have no suffix).
ft_<S> with seed k starts from pre_<S>_s<k> (pretraining with the same seed).
Each experiment folder: model_best.pt, history.csv, metrics.csv, by_distance.csv, predictions_test.csv, config.json

Input: 80 s window (random shift during training, P 10 s after the start at evaluation), 3 components ZNE,
bandpass 1-20 Hz, each trace divided by its max amplitude. Only the waveform goes in: no depth, time, location.
"""
import argparse
import contextlib
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import sd_common as C
from spec_model import SpecCNN

L = 4000                      # 80 s input window
MAX_SHIFT = C.NSAMP - L       # random start 0..500 samples during training
EVAL_START = MAX_SHIFT // 2   # P at 10 s in the evaluation window

REGIONS = {                   # groups of Flinn-Engdahl regions (column source_region)
    "kz": ["EASTERN KAZAKHSTAN", "CENTRAL KAZAKHSTAN", "WESTERN KAZAKHSTAN"],
    "kg": ["KYRGYZSTAN", "LAKE ISSYK-KUL REGION", "KYRGYZSTAN-XINJIANG BORDER REG."],
    "xj": ["NORTHERN XINJIANG, CHINA", "KAZAKHSTAN-XINJIANG BORDER REG."],
    "tj": ["TAJIKISTAN"],
}
FT_MODES = ("lowlr", "freeze", "head", "layerwise")


# --------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, k=7):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        y = F.gelu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.pool(F.gelu(y + self.skip(x)))


class SeisCNN(nn.Module):
    """1D residual CNN, about 1.3 M parameters. Output: one logit (explosion)."""

    def __init__(self, chans=(32, 64, 96, 128, 192, 256), drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(3, chans[0], 11, stride=2, padding=5, bias=False),
                                  nn.BatchNorm1d(chans[0]), nn.GELU())
        blocks, cin = [], chans[0]
        for c in chans:
            blocks.append(Block(cin, c))
            cin = c
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * cin, 1))

    def features(self, x):
        x = self.blocks(self.stem(x))
        return torch.cat([x.mean(-1), x.amax(-1)], 1)          # 512 values

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


from more_models import build as _build                                   # noqa: E402

ARCHS = {"spec_": SpecCNN, **_build(SeisCNN)}
ABLATIONS = ("noaug", "nofilter", "zonly", "noweight")


# --------------------------------------------------------------------------- training
def run_model(model, x, idx):
    return model(x, idx) if getattr(model, "uses_index", False) else model(x)


def amp(dev):
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def crop(Xd, idx, starts):
    xb = Xd[idx]
    gi = (starts[:, None] + torch.arange(L, device=Xd.device)[None]).unsqueeze(1).expand(-1, 3, -1)
    return xb.gather(2, gi)


@torch.no_grad()
def predict(model, Xd, idx_np, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(idx_np), bs):
        idx = torch.as_tensor(idx_np[i:i + bs], device=dev)
        starts = torch.full((len(idx),), EVAL_START, device=dev, dtype=torch.long)
        with amp(dev):
            logit = run_model(model, crop(Xd, idx, starts), idx)
        out.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def finetune_setup(model, mode, lr):
    """-> (optimizer parameter groups, their max learning rates, frozen modules) for a fine-tuning mode."""
    layers = [model.stem, *model.blocks, model.head]
    if mode == "lowlr":
        return [{"params": list(model.parameters())}], [lr / 10], []
    if mode == "layerwise":
        n = len(layers)
        return [{"params": list(m.parameters())} for m in layers], [lr * 0.5 ** (n - 1 - i) for i in range(n)], []
    n_frozen = {"freeze": 4, "head": len(layers) - 1}[mode]            # freeze = stem + 3 blocks
    for m in layers[:n_frozen]:
        m.requires_grad_(False)
    params = [p for m in layers[n_frozen:] for p in m.parameters()]
    return [{"params": params}], [1e-3 if mode == "head" else lr], layers[:n_frozen]


def fit(model, Xd, y, tr_idx, va_idx, dev, out, a, lr, epochs, patience, seed, setup=None):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    yd = torch.as_tensor(y, dtype=torch.float32, device=dev)
    pos = y[tr_idx].mean()
    pos_weight = torch.tensor((1 - pos) / pos, device=dev)        # balanced loss
    ablate = getattr(a, "ablate", "")
    if ablate == "noweight":
        pos_weight = torch.ones_like(pos_weight)
    groups, max_lr, frozen = setup if setup else (model.parameters(), lr, [])
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-2)
    steps = math.ceil(len(tr_idx) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=epochs * steps, pct_start=0.1)
    best_auc, best_ep, hist = -1.0, 0, []
    ckpt = os.path.join(out, "model_best.pt")
    for ep in range(1, epochs + 1):
        model.train()
        for m in frozen:
            m.eval()                                              # frozen layers keep their pretrained BatchNorm
        perm = rng.permutation(tr_idx)
        t0, tot, n = time.time(), torch.zeros((), device=dev), 0
        for i in range(0, len(perm), a.batch):
            idx = torch.as_tensor(perm[i:i + a.batch], device=dev)
            if len(idx) < 2:
                continue
            starts = torch.randint(0, MAX_SHIFT + 1, (len(idx),), device=dev)
            if ablate == "noaug":
                starts = torch.full_like(starts, EVAL_START)
            xb = crop(Xd, idx, starts)
            flip = torch.where(torch.rand(len(idx), 1, 1, device=dev) < 0.5, -1.0, 1.0)      # polarity flip
            xb = xb if ablate == "noaug" else xb * flip
            with amp(dev):
                logit = run_model(model, xb, idx)
            loss = F.binary_cross_entropy_with_logits(logit.float(), yd[idx], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(idx)
            n += len(idx)
        pv = predict(model, Xd, va_idx, dev)
        auc = roc_auc_score(y[va_idx], pv)
        h = {"epoch": ep, "train_loss": float(tot) / max(n, 1), "val_auc": auc,
             "lr": max(sched.get_last_lr()), "sec": time.time() - t0}
        hist.append(h)
        pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
        mark = ""
        if auc > best_auc:
            best_auc, best_ep, mark = auc, ep, "  * best"
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_auc": auc,
                        "input_len": L, "eval_start": EVAL_START,
                        "preprocess": "bandpass 1-20 Hz (butter 4, zero-phase), divide by max |amp| over ZNE",
                        "components": "ZNE", "fs": C.FS}, ckpt)
        C.log(f"  epoch {ep:3d}/{epochs}  loss {h['train_loss']:.4f}  val AUC {auc:.4f}  "
              f"({h['sec']:.0f} s){mark}")
        if ep - best_ep >= patience:
            C.log(f"  early stop: no val improvement for {patience} epochs")
            break
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["state_dict"])
    C.log(f"  best epoch {best_ep}, val AUC {best_auc:.4f}")
    return model


def eval_asia(model, Xd, meta, dev, exp, out, rows, dist_rows):
    va = np.where(meta.split == "val")[0]
    te = np.where(meta.split == "test")[0]
    pv, pt = predict(model, Xd, va, dev), predict(model, Xd, te, dev)
    thr = C.best_threshold(meta.label.values[va], pv)
    rows += C.evaluate(meta.iloc[va], pv, thr, exp, "asia_val")
    rows += C.evaluate(meta.iloc[te], pt, thr, exp, "asia_test")
    dist_rows += C.by_distance(meta.iloc[te], pt, thr, exp, "asia_test")
    C.save_predictions(meta.iloc[te], pt, os.path.join(out, "predictions_test.csv"))
    C.save_predictions(meta.iloc[va], pv, os.path.join(out, "predictions_val.csv"))


def eval_region(model, Xd, meta, in_region, va_idx, dev, exp, out, rows, dist_rows):
    """Test 2023 inside the held-out region ("region_test") and outside it ("other_test")."""
    pv = predict(model, Xd, va_idx, dev)
    thr = C.best_threshold(meta.label.values[va_idx], pv)
    rows += C.evaluate(meta.iloc[va_idx], pv, thr, exp, "other_val")
    C.save_predictions(meta.iloc[va_idx], pv, os.path.join(out, "predictions_val.csv"))
    is_test = (meta.split == "test").values
    for sel, data_name in ((is_test & in_region, "region_test"), (is_test & ~in_region, "other_test")):
        te = np.where(sel)[0]
        pt = predict(model, Xd, te, dev)
        rows += C.evaluate(meta.iloc[te], pt, thr, exp, data_name)
        if data_name == "region_test":
            dist_rows += C.by_distance(meta.iloc[te], pt, thr, exp, data_name)
            C.save_predictions(meta.iloc[te], pt, os.path.join(out, "predictions_test.csv"))


def holdout_split(meta, tr, va, region, control, seed):
    """Training and validation indices for an unseen-region run (or its same-size control)."""
    in_region = meta.source_region.isin(REGIONS[region]).values
    va_out = va[~in_region[va]]                        # validation never contains the region, in both cases
    if not control:
        return tr[~in_region[tr]], va_out, in_region
    rng = np.random.default_rng(2000 + seed)
    ev = meta.iloc[tr].assign(in_region=in_region[tr]).drop_duplicates("event_id")
    drop = set()
    for lab in (0, 1):
        e = ev[ev.label == lab]
        drop |= set(rng.choice(e.event_id.values, size=int(e.in_region.sum()), replace=False))
    return tr[~meta.event_id.iloc[tr].isin(drop).values], va_out, in_region


def finish(out, exp, rows, dist_rows, cfg):
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)
    if dist_rows:
        pd.DataFrame(dist_rows).to_csv(os.path.join(out, "by_distance.csv"), index=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    show = met[met.subset == "all"][["data", "level", "auc", "bal_acc", "f1_expl"]].round(4)
    print(show.to_string(index=False), flush=True)
    open(os.path.join(out, "DONE"), "w").close()
    C.log(f"{exp} finished -> {out}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", default=["all"])
    ap.add_argument("--quick", action="store_true", help="tiny run to test the code (results_quick/)")
    ap.add_argument("--epochs", type=int, default=40, help="max epochs for scratch and pretraining")
    ap.add_argument("--ft-epochs", type=int, default=30, help="max epochs for fine-tuning")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ft-lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--eq-keep", type=float, default=1.0,
                    help="fraction of Asia train earthquake events to keep (undersampling); default all")
    ap.add_argument("--seeds", default="0", help="comma list of random seeds, e.g. 0,1,2")
    ap.add_argument("--fracs", default="1",
                    help="comma list of fractions of Asia train events to use (learning curves), e.g. 0.05,0.1")
    ap.add_argument("--holdout", default="", help="comma list of regions to hold out: " + ",".join(REGIONS))
    ap.add_argument("--control", action="store_true", help="with --holdout: same-size control that includes the region")
    ap.add_argument("--ablate", default="", choices=("",) + ABLATIONS, help="leave out one training choice")
    ap.add_argument("--force", action="store_true", help="re-run experiments that are already DONE")
    a = ap.parse_args()

    exps = a.exps
    if exps == ["all"]:
        exps = ["scratch"] + [f"{k}_{s}" for s in C.PNW_SETS for k in ("pre", "ft")]
    seeds = [int(x) for x in a.seeds.split(",")]
    fracs = [float(x) for x in a.fracs.split(",")]
    regions = a.holdout.split(",") if a.holdout else [None]
    if not set(regions) <= {None, *REGIONS}:
        ap.error(f"--holdout must be from {','.join(REGIONS)}")
    if a.control and not a.holdout:
        ap.error("--control needs --holdout")
    if a.holdout and any("pre_" in e for e in exps):
        ap.error("pretraining does not use Asia labels: run it without --holdout")
    if a.quick:
        C.RESULTS = os.path.join(C.HERE, "results_quick")
        a.epochs, a.ft_epochs, a.batch = 2, 2, 64

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    C.log(f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""),
          f"| experiments: {' '.join(exps)} | seeds {seeds} | fractions {fracs}")

    # Asia: loaded once, kept on the GPU
    meta_a, Xa = C.load_asia(limit_per_year=300 if a.quick else 0)
    state = {"meta_p": None, "Xp_d": None, "table": None}
    if any(e.startswith("hyb_") for e in exps):
        from baseline_classic import features
        C.log("computing the 36 physics features ...")
        state["table"] = torch.tensor(features(meta_a, Xa).values, dtype=torch.float32, device=dev)
    C.log("preprocessing Asia ...")
    if a.ablate == "nofilter":
        Xa -= Xa.mean(-1, keepdims=True)
        Xa /= np.maximum(np.abs(Xa).max((1, 2), keepdims=True), 1e-9)
    else:
        C.preprocess(Xa)
    if a.ablate == "zonly":
        Xa[:, 1:] = 0
    Xa_d = torch.from_numpy(Xa).to(dev)
    del Xa
    y_a = meta_a.label.values.astype(int)
    va_a = np.where(meta_a.split == "val")[0]

    for seed in seeds:
        for frac in fracs:
            keep = C.undersample_eq(meta_a, a.eq_keep, seed)
            tr_a = np.where((meta_a.split == "train").values & keep)[0]
            n_full = len(tr_a)
            tr_a = C.subsample_events(meta_a, tr_a, frac, seed)
            for region in regions:
                tr, va, in_region, share = tr_a, va_a, None, frac
                if region:
                    # epochs depend on the holdout's size, so the control gets exactly the same schedule
                    share = len(holdout_split(meta_a, tr_a, va_a, region, False, seed)[0]) / n_full
                    tr, va, in_region = holdout_split(meta_a, tr_a, va_a, region, a.control, seed)
                # fewer training examples -> more (shorter) epochs, so the number of updates stays reasonable
                scale = 1.0 / math.sqrt(share)
                ep_s, ep_ft, pat = (round(a.epochs * scale), round(a.ft_epochs * scale), round(a.patience * scale))
                for exp in exps:
                    run_one(exp, seed, frac, a, dev, meta_a, Xa_d, y_a, tr, va, state, ep_s, ep_ft, pat,
                            region, in_region)
    C.summarize()


def run_name(exp, seed, frac, eq_keep, region=None, control=False, ablate=""):
    n = exp + (f"_abl-{ablate}" if ablate else "")
    if "pre_" not in exp:                             # pretraining does not use Asia labels
        if region:
            n += f"_{'ctl' if control else 'no'}-{region}"
        if eq_keep < 1:
            n += f"_eqkeep{eq_keep:g}"
        if frac < 1:
            n += f"_f{frac:g}"
    if seed != 0:
        n += f"_s{seed}"
    return n


def run_one(exp, seed, frac, a, dev, meta_a, Xa_d, y_a, tr_a, va_a, state, ep_s, ep_ft, pat,
            region=None, in_region=None):
    name = run_name(exp, seed, frac, a.eq_keep, region, a.control, a.ablate)
    out = os.path.join(C.RESULTS, name)
    if os.path.exists(os.path.join(out, "DONE")) and not a.force:
        C.log(f"{name}: already done, skipping")
        return
    C.log(f"===== {name}  (Asia train {len(tr_a)} traces, expl {y_a[tr_a].sum()})")
    torch.manual_seed(seed)
    rows, dist_rows = [], []
    full_exp, arch, prefix = exp, SeisCNN, ""
    for k, cls in ARCHS.items():
        if exp.startswith(k):
            exp, arch, prefix = exp[len(k):], cls, k
            break

    def test(model, label):
        if region:
            eval_region(model, Xa_d, meta_a, in_region, va_a, dev, label, out, rows, dist_rows)
        else:
            eval_asia(model, Xa_d, meta_a, dev, label, out, rows, dist_rows)

    cfg = vars(a).copy()
    cfg.update(experiment=name, seed=seed, frac=frac, asia_train_traces=len(tr_a), asia_val_traces=len(va_a),
               arch=arch.__name__, region=region)

    if exp in ("scratch", "scratch_lowlr"):
        os.makedirs(out, exist_ok=True)
        model = arch().to(dev)
        if state["table"] is not None and hasattr(model, "set_table"):
            model.set_table(state["table"], tr_a)
        C.log(f"  parameters: {sum(p.numel() for p in model.parameters()):,}")
        model = fit(model, Xa_d, y_a, tr_a, va_a, dev, out, a,
                    a.ft_lr if exp.endswith("lowlr") else a.lr, ep_s, pat, seed)
        test(model, name)

    elif exp.startswith("pre_"):
        s = exp.split("_")[1]
        os.makedirs(out, exist_ok=True)
        if state["meta_p"] is None:
            meta_p, Xp = C.load_pnw(limit=1500 if a.quick else 0, seed=0)
            C.log("preprocessing PNW ...")
            C.preprocess(Xp)
            state["meta_p"], state["Xp_d"] = meta_p, torch.from_numpy(Xp).to(dev)
            del Xp
        meta_p, Xp_d = state["meta_p"], state["Xp_d"]
        in_set = meta_p[f"set_{s}"].values.astype(bool)
        tr_p = np.where(in_set & (meta_p.split == "train").values)[0]
        va_p = np.where(in_set & (meta_p.split == "val").values)[0]
        y_p = meta_p.label.values.astype(int)
        C.log(f"  PNW set {s}: train {len(tr_p)} (expl {y_p[tr_p].sum()}), val {len(va_p)}")
        cfg.update(pnw_set=s, pnw_train=len(tr_p), pnw_val=len(va_p))
        model = arch().to(dev)
        model = fit(model, Xp_d, y_p, tr_p, va_p, dev, out, a, a.lr, a.epochs, a.patience, seed)
        pv = predict(model, Xp_d, va_p, dev)
        thr = C.best_threshold(y_p[va_p], pv)
        rows += [r for r in C.evaluate(meta_p.iloc[va_p], pv, thr, name, "pnw_val") if r["subset"] == "all"]
        zs = name.replace(full_exp, full_exp + "_zeroshot") if seed else name + "_zeroshot"
        eval_asia(model, Xa_d, meta_a, dev, zs, out, rows, dist_rows)

    elif exp.startswith("ft_"):
        s, mode = (exp.split("_") + [None])[1:3]
        if mode not in (None, *FT_MODES):
            C.log(f"unknown fine-tuning mode {mode}")
            return
        if s == "SSL":
            src = os.path.join(C.RESULTS, "ssl", "encoder.pt")
        else:
            src = os.path.join(C.RESULTS, f"{prefix}pre_{s}" + (f"_s{seed}" if seed else ""), "model_best.pt")
        if not os.path.exists(src):
            C.log(f"  {src} not found: run the pretraining first. Skipping {name}.")
            return
        os.makedirs(out, exist_ok=True)
        model = arch().to(dev)
        model.load_state_dict(torch.load(src, map_location=dev, weights_only=False)["state_dict"])
        if s == "SSL":
            model.head[1].reset_parameters()              # SSL encoder has no trained classifier
        cfg.update(init_from=src, ft_mode=mode or "all layers")
        setup = finetune_setup(model, mode, a.ft_lr) if mode else None
        model = fit(model, Xa_d, y_a, tr_a, va_a, dev, out, a, a.ft_lr, ep_ft, pat, seed, setup)
        test(model, name)
    else:
        C.log(f"unknown experiment {exp}")
        return

    finish(out, name, rows, dist_rows, cfg)
    if dev.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
