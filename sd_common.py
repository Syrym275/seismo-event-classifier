"""
sd_common.py - shared code for SeisDiscrim-CA experiments: data loading, splits, preprocessing, metrics.

Data layout (relative to the folder this file is in):
  data/asia_<year>/dataset/      SeisBench format, 90 s @ 50 Hz, ZNE, P at sample 750
  data/pnw/pnw_pretrain/         same format, columns set_A..set_E mark the 5 pretraining candidate sets
Results go to results/<experiment>/.
"""
import glob
import os
import time

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")

FS = 50.0
P_SAMPLE = 750
NSAMP = 4500
ASIA_YEARS = [2019, 2020, 2021, 2022, 2023]
SPLIT_OF_YEAR = {2019: "train", 2020: "train", 2021: "train", 2022: "val", 2023: "test"}
DIST_BANDS = [0, 50, 100, 150, 200, 300]
PNW_SETS = ["C", "A", "B", "D", "E"]          # C first: the recommended set

_T0 = time.time()


def log(*a):
    t = time.time() - _T0
    print(f"[{time.strftime('%H:%M:%S')} +{t / 60:5.1f}m]", *a, flush=True)


# --------------------------------------------------------------------------- loading
def read_waveforms(h5_path, trace_names):
    """trace_names like 'bucket3$17,:3,:4500' -> float32 array (n, 3, 4500), same order as given."""
    names = pd.Series(list(trace_names))
    bucket = names.str.split("$").str[0].values
    index = names.str.split("$").str[1].str.split(",").str[0].astype(int).values
    out = np.empty((len(names), 3, NSAMP), dtype=np.float32)
    with h5py.File(h5_path, "r") as f:
        fmt = f["data_format"]["component_order"][()]
        fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
        assert fmt == "ZNE", f"{h5_path}: component order {fmt}, expected ZNE"
        for b in np.unique(bucket):
            pos = np.where(bucket == b)[0]
            ds = f["data"][b]
            if len(pos) > 0.2 * ds.shape[0]:
                arr = ds[...]
                out[pos] = arr[index[pos]]
            else:                                   # few traces from this bucket: read only those
                order = np.argsort(index[pos])
                out[pos[order]] = ds[np.sort(index[pos])]
    return out


def load_asia(years=ASIA_YEARS, limit_per_year=0, seed=0):
    """All Asia years -> (meta, X). meta gets 'year' and 'split' (train 2019-21, val 2022, test 2023)."""
    metas, xs = [], []
    for y in years:
        d = os.path.join(DATA, f"asia_{y}", "dataset")
        m = pd.read_csv(os.path.join(d, "metadata.csv"), dtype={"event_id": str}, low_memory=False)
        if limit_per_year:
            m = m.sample(n=min(limit_per_year, len(m)), random_state=seed).sort_index()
        X = read_waveforms(os.path.join(d, "waveforms.hdf5"), m.trace_name)
        m = m.reset_index(drop=True)
        m["year"] = y
        m["split"] = SPLIT_OF_YEAR[y]
        metas.append(m)
        xs.append(X)
        log(f"asia {y}: {len(m)} traces, {m.event_id.nunique()} events, "
            f"labels {m.label.value_counts().sort_index().to_dict()}")
    meta = pd.concat(metas, ignore_index=True)
    meta["label"] = meta.label.astype(int)
    return meta, np.concatenate(xs)


def load_pnw(limit=0, seed=0):
    """PNW pretraining data (set A = everything) -> (meta, X). label 1 = explosion.
    'split' = train / val, a random 10% of events held out for early stopping."""
    d = os.path.join(DATA, "pnw", "pnw_pretrain")
    m = pd.read_csv(os.path.join(d, "metadata.csv"), dtype={"event_id": str}, low_memory=False)
    if limit:
        m = m.sample(n=min(limit, len(m)), random_state=seed).sort_index()
    X = read_waveforms(os.path.join(d, "waveforms.hdf5"), m.trace_name)
    m = m.reset_index(drop=True)
    m["label"] = (m.source_type == "explosion").astype(int)
    ev = pd.Series(m.event_id.unique())
    rng = np.random.default_rng(seed)
    val_ev = set(ev[rng.random(len(ev)) < 0.10])
    m["split"] = np.where(m.event_id.isin(val_ev), "val", "train")
    log(f"pnw: {len(m)} traces, {m.event_id.nunique()} events, explosions {m.label.sum()}")
    return m, X


def undersample_eq(meta, keep, seed=0):
    """Keep a fraction of earthquake EVENTS in the train split (all their traces). Returns a boolean mask."""
    mask = np.ones(len(meta), bool)
    if keep >= 1.0:
        return mask
    rng = np.random.default_rng(seed)
    eq_ev = meta.loc[(meta.split == "train") & (meta.label == 0), "event_id"].unique()
    drop = set(eq_ev[rng.random(len(eq_ev)) >= keep])
    mask &= ~(meta.event_id.isin(drop) & (meta.split == "train")).values
    return mask


def subsample_events(meta, idx, frac, seed=0):
    """Keep a random fraction of the EVENTS behind trace indices idx, separately per class (learning curves)."""
    if frac >= 1.0:
        return idx
    rng = np.random.default_rng(1000 + seed)
    sub = meta.iloc[idx]
    keep_ev = set()
    for lab in (0, 1):
        ev = sub.loc[sub.label == lab, "event_id"].unique()
        n = max(1, int(round(frac * len(ev))))
        keep_ev |= set(rng.choice(ev, size=n, replace=False))
    return idx[sub.event_id.isin(keep_ev).values]


# --------------------------------------------------------------------------- preprocessing
def preprocess(X, fmin=1.0, fmax=20.0, chunk=2048):
    """In place: bandpass fmin-fmax Hz, then divide each trace by its max |amplitude| over all 3 components."""
    sos = butter(4, [fmin, fmax], btype="band", fs=FS, output="sos")
    for i in range(0, len(X), chunk):
        y = sosfiltfilt(sos, X[i:i + chunk], axis=-1)
        peak = np.abs(y).max(axis=(1, 2), keepdims=True)
        X[i:i + chunk] = (y / np.where(peak > 0, peak, 1.0)).astype(np.float32)
    return X


# --------------------------------------------------------------------------- metrics
def _metric_row(y, p, thr):
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "n": len(y), "n_expl": int(y.sum()),
        "auc": roc_auc_score(y, p) if two else np.nan,
        "pr_auc": average_precision_score(y, p) if two else np.nan,
        "bal_acc": balanced_accuracy_score(y, pred) if two else np.nan,
        "f1_expl": f1_score(y, pred, zero_division=0),
        "precision_expl": precision_score(y, pred, zero_division=0),
        "recall_expl": recall_score(y, pred, zero_division=0),
        "recall_eq": float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
        "thr": thr,
    }


def best_threshold(y, p):
    """Threshold that maximizes balanced accuracy (chosen on validation, then applied to test)."""
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr - fpr))
    t = thr[i]
    return float(t) if np.isfinite(t) else float(np.max(p))


def event_level(meta, p):
    """Event probability = mean of its traces' probabilities."""
    d = pd.DataFrame({"event_id": meta.event_id.values, "label": meta.label.values,
                      "source_type": meta.source_type.values, "p": np.asarray(p)})
    return d.groupby("event_id").agg(label=("label", "first"), source_type=("source_type", "first"),
                                     p=("p", "mean")).reset_index()


SUBSETS = {
    "all": None,
    "eq_vs_mining": ["earthquake", "mining explosion"],
    "eq_vs_krnet": ["earthquake", "explosion"],
}


def evaluate(meta, p, thr, exp, data_name):
    """Metric rows for trace and event level, for all classes and the two explosion types separately."""
    rows = []
    ev = event_level(meta, p)
    for level, d, prob in (("trace", meta, np.asarray(p)), ("event", ev, ev.p.values)):
        for sub, types in SUBSETS.items():
            sel = np.ones(len(d), bool) if types is None else d.source_type.isin(types).values
            if sel.sum() == 0:
                continue
            r = {"exp": exp, "data": data_name, "level": level, "subset": sub}
            r.update(_metric_row(d.label.values[sel], prob[sel], thr))
            rows.append(r)
    return rows


def by_distance(meta, p, thr, exp, data_name):
    rows = []
    band = pd.cut(meta.path_ep_distance_km, DIST_BANDS)
    for b in band.cat.categories:
        sel = (band == b).values
        if sel.sum() == 0:
            continue
        r = {"exp": exp, "data": data_name, "dist_band": str(b)}
        r.update(_metric_row(meta.label.values[sel], np.asarray(p)[sel], thr))
        rows.append(r)
    return rows


def save_predictions(meta, p, path):
    cols = ["event_id", "year", "source_type", "label", "source_region", "station_network_code",
            "station_code", "station_channel_code", "path_ep_distance_km", "preferred_source_magnitude"]
    d = meta[[c for c in cols if c in meta.columns]].copy()
    d["p_expl"] = np.round(np.asarray(p), 5)
    d.to_csv(path, index=False)


def summarize():
    """results/summary.csv: test-set metrics (Asia 2023) of every finished run, one row per run.
    results/summary_mean.csv: the same averaged over seeds (mean and std; n_seeds = how many runs)."""
    import re
    parts = [pd.read_csv(f) for f in glob.glob(os.path.join(RESULTS, "*", "metrics.csv"))]
    if not parts:
        return
    m = pd.concat(parts, ignore_index=True)
    s = m[(m.data == "asia_test") & (m.subset == "all")]
    s = s.pivot_table(index="exp", columns="level", values=["auc", "bal_acc", "f1_expl"]).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.sort_values("auc_trace", ascending=False)
    s.to_csv(os.path.join(RESULTS, "summary.csv"))
    s = s.reset_index()
    s["model"] = s.exp.str.replace(r"_s\d+$", "", regex=True)
    g = s.groupby("model")
    mean = g[["auc_trace", "auc_event", "bal_acc_trace", "f1_expl_trace"]].agg(["mean", "std"]).round(4)
    mean.columns = [f"{a}_{b}" for a, b in mean.columns]
    mean.insert(0, "n_seeds", g.size())
    mean = mean.sort_values("auc_trace_mean", ascending=False)
    mean.to_csv(os.path.join(RESULTS, "summary_mean.csv"))
    log(f"updated {os.path.join(RESULTS, 'summary.csv')} and summary_mean.csv")
    print(mean.to_string())
