"""style.py - shared look and data for all figures (1920 x 1080 PNG, white background).
Color rule: red = explosion, black = earthquake, blue = the point of the chart, gray = comparison.
Networks: orange = waveform CNN, green = spectrogram CNN, blue = both combined."""
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(H))
sys.dont_write_bytecode = True
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sd_common as C

R1, R3 = os.path.join(C.HERE, "results_spark"), os.path.join(C.HERE, "results_spark3")
CACHE = os.path.join(H, "cache")
RED, INK, BLUE, AMBER, GREEN, YEL = "#d3221b", "#15171c", "#2467d6", "#e08a00", "#0f8a6b", "#ffd94a"
G1, G2, G3, SOFT = "#5b606b", "#9a9ea8", "#d9dade", "#f1f1ee"
THR = 0.47                       # combined model, seed 0, chosen on 2022
CAT = "2023 test year, catalog labels"
CLN = "2023 test year without January and December, when the catalog misses blast labels"
plt.rcParams.update({"font.family": "Arial", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": G2, "axes.labelcolor": G1, "xtick.color": G1, "ytick.color": G1,
                     "axes.linewidth": 1, "axes.axisbelow": True, "axes.grid": False, "grid.color": "#e6e7ea",
                     "grid.linewidth": 1, "text.color": INK, "legend.frameon": False, "lines.solid_capstyle": "round",
                     "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white"})


def fig(title, sub="", src="", nrows=1, ncols=1, top=.80, bottom=.13, left=.07, right=.96, **k):
    f, ax = plt.subplots(nrows, ncols, figsize=(12.8, 7.2), **k)
    f.subplots_adjust(top=top, bottom=bottom, left=left, right=right)
    f.text(.045, .945, title, fontsize=25, fontweight="bold", va="top")
    f.text(.045, .945 - .062 * (1 + title.count("\n")), sub, fontsize=15, color=G1, va="top")
    f.text(.045, .022, src, fontsize=11, color=G1, va="bottom")
    return f, ax


def save(f, name):
    f.savefig(os.path.join(H, name + ".png"), dpi=150)
    plt.close(f)
    print("saved", name)


def ref(ax, v, text, axis="y", **k):
    (ax.axhline if axis == "y" else ax.axvline)(v, color=G1, lw=1.5, ls=(0, (6, 4)), zorder=1)
    if axis == "y":
        ax.text(k.get("x", .995), v, text, transform=ax.get_yaxis_transform(), ha=k.get("ha", "right"),
                va=k.get("va", "bottom"), color=G1, fontsize=13)
    else:
        ax.text(v, k.get("y", 1.0), " " + text, transform=ax.get_xaxis_transform(), ha=k.get("ha", "left"),
                va="bottom", color=G1, fontsize=13)


def events():
    return pd.read_pickle(os.path.join(CACHE, "events.pkl"))


def bad_month(e):
    return e.month.isin([1, 12]) & (e.year == 2023)


def pred(run, root=R1):
    return pd.read_csv(os.path.join(root, run, "predictions_test.csv"), dtype={"event_id": str}, low_memory=False)


def traces():
    """Test recordings with the probabilities of both networks and their average (seed 0)."""
    w, s = pred("scratch"), pred("spec_scratch", R3)
    assert (w.event_id.values == s.event_id.values).all() and (w.station_code.values == s.station_code.values).all()
    return w.assign(wave=w.p_expl, spec=s.p_expl, p=(w.p_expl + s.p_expl) / 2)


def test_events(col="p"):
    t = traces()
    ev = C.event_level(t, t[col]).merge(events().drop(columns=["label", "source_type"]), on="event_id")
    return ev.assign(bad=bad_month(ev))


def val_events():
    v = pd.read_csv(os.path.join(R3, "analysis", "val_predictions.csv.gz"), dtype={"event_id": str})
    return C.event_level(v, (v.wave_scratch_s0 + v.spec_scratch_s0) / 2)


def scores():
    return pd.read_csv(os.path.join(CACHE, "scores.csv")).fillna({"region": ""})


def boot(y, p, n=400, seed=0):
    from scipy.stats import rankdata
    y, p, r, o = np.asarray(y), np.asarray(p), np.random.default_rng(seed), []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        n1 = y[i].sum()
        if 0 < n1 < len(y):
            o.append((rankdata(p[i])[y[i] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))
    return np.percentile(o, [2.5, 97.5]) if o else (np.nan, np.nan)
