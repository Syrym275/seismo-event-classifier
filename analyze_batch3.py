"""
analyze_batch3.py - tables for the third batch (run_batch3.sh). Test = 2023, event-level ROC-AUC unless stated.
  python analyze_batch3.py [results_dir]          default: results_spark
Writes <results_dir>/analysis/7_unseen_region.csv, 8_finetune_modes.csv, 9_spectrogram.csv

95% intervals: the probabilities are averaged over seeds, then events are resampled 1000 times (paired bootstrap).
An interval that contains 0 means: no clear difference.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import sd_common as C
from train_cnn import REGIONS

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(C.HERE, "results_spark")
OUT = os.path.join(R, "analysis")
os.makedirs(OUT, exist_ok=True)
SEEDS = (0, 1, 2)


def folder(name, seed):
    return os.path.join(R, name + (f"_s{seed}" if seed else ""))


def seeds_done(name):
    return [s for s in SEEDS if os.path.exists(os.path.join(folder(name, s), "DONE"))]


def trace_preds(name, seed):
    return pd.read_csv(os.path.join(folder(name, seed), "predictions_test.csv"), dtype={"event_id": str})


def events(name, seed, region=None):
    """Event probabilities (mean over stations) of one run, optionally only for events of one region."""
    d = trace_preds(name, seed)
    if region:
        d = d[d.source_region.isin(REGIONS[region])]
    return d.groupby("event_id").agg(label=("label", "first"), p=("p_expl", "mean"))


def auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def mean_std(v):
    return round(np.mean(v), 4), round(np.std(v, ddof=1), 4) if len(v) > 1 else np.nan


def boot_diff(a, b, n=1000):
    """95% interval of AUC(b) - AUC(a); a and b are lists (one per seed) of event tables with the same events."""
    y = a[0].label.values
    pa, pb = (np.mean([e.p.reindex(a[0].index).values for e in x], axis=0) for x in (a, b))
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(auc(y[i], pb[i]) - auc(y[i], pa[i]))
    return tuple(np.nanpercentile(d, [2.5, 97.5]).round(4))


def metric(name, seed, data, level, col):
    m = pd.read_csv(os.path.join(folder(name, seed), "metrics.csv"))
    return m[(m.data == data) & (m.level == level) & (m.subset == "all")][col].iloc[0]


def save(rows, name):
    if not rows:
        print(f"\n{name}: no finished runs yet")
        return
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, name), index=False)
    print(f"\n=== {name}\n{d.to_string(index=False)}")


def main():
    # 7. unseen regions
    rows = []
    for base in ("scratch", "ft_C"):
        for r in REGIONS:
            ho, ct = f"{base}_no-{r}", f"{base}_ctl-{r}"
            sd = [s for s in seeds_done(ho) if s in seeds_done(ct)]
            if not sd:
                continue
            eh, ec = [events(ho, s) for s in sd], [events(ct, s) for s in sd]
            full = [auc(e.label.values, e.p.values) for e in (events(base, s, r) for s in seeds_done(base))]
            h, c = ([auc(e.label.values, e.p.values) for e in x] for x in (eh, ec))
            lo, hi = boot_diff(ec, eh)
            rows.append({"model": base, "region": r, "events": len(eh[0]), "explosions": int(eh[0].label.sum()),
                         "n_seeds": len(sd), "auc_all_data": round(np.mean(full), 4) if full else np.nan,
                         "auc_control": mean_std(c)[0], "auc_unseen": mean_std(h)[0], "unseen_std": mean_std(h)[1],
                         "unseen_minus_control": round(np.mean(h) - np.mean(c), 4), "ci_low": lo, "ci_high": hi,
                         "bal_acc_control": round(np.mean([metric(ct, s, "region_test", "event", "bal_acc") for s in sd]), 4),
                         "bal_acc_unseen": round(np.mean([metric(ho, s, "region_test", "event", "bal_acc") for s in sd]), 4)})
    save(rows, "7_unseen_region.csv")

    # 8. fine-tuning modes (pick the mode on validation, not on test)
    rows = []
    for frac in ("", "_f0.1", "_f0.05"):
        base_sd = seeds_done("scratch" + frac)
        for m in ("scratch", "scratch_lowlr", "ft_C", "ft_C_lowlr", "ft_C_layerwise", "ft_C_freeze", "ft_C_head"):
            n = m + frac
            sd = seeds_done(n)
            if not sd:
                continue
            v = [metric(n, s, "asia_val", "event", "auc") for s in sd]
            t = [metric(n, s, "asia_test", "event", "auc") for s in sd]
            lo = hi = np.nan
            if m != "scratch" and base_sd:
                lo, hi = boot_diff([events("scratch" + frac, s) for s in base_sd], [events(n, s) for s in sd])
            rows.append({"train_share": float(frac[2:]) if frac else 1.0, "model": m, "n_seeds": len(sd),
                         "val_auc": mean_std(v)[0], "test_auc": mean_std(t)[0], "test_std": mean_std(t)[1],
                         "vs_scratch_ci_low": lo, "vs_scratch_ci_high": hi})
    save(rows, "8_finetune_modes.csv")

    # 9. spectrogram CNN, and the average of both model types
    rows = []
    ref = seeds_done("scratch")
    for m in ("scratch", "ft_C", "spec_scratch", "spec_ft_C", "scratch+spec_scratch", "ft_C+spec_ft_C"):
        parts = m.split("+")
        sd = [s for s in SEEDS if all(s in seeds_done(p) for p in parts)]
        if not sd:
            continue
        ev, tr = [], []
        for s in sd:
            t = [trace_preds(p, s) for p in parts]
            assert all((x.event_id.values == t[0].event_id.values).all() for x in t)
            d = t[0].assign(p_expl=np.mean([x.p_expl.values for x in t], axis=0))
            tr.append(auc(d.label.values, d.p_expl.values))
            ev.append(d.groupby("event_id").agg(label=("label", "first"), p=("p_expl", "mean")))
        a = [auc(e.label.values, e.p.values) for e in ev]
        lo = hi = np.nan
        if m != "scratch" and ref:
            lo, hi = boot_diff([events("scratch", s) for s in ref], ev)
        rows.append({"model": m, "n_seeds": len(sd), "auc_event": mean_std(a)[0], "auc_event_std": mean_std(a)[1],
                     "auc_trace": mean_std(tr)[0], "auc_trace_std": mean_std(tr)[1],
                     "vs_scratch_ci_low": lo, "vs_scratch_ci_high": hi})
    save(rows, "9_spectrogram.csv")


if __name__ == "__main__":
    main()
