"""
Compatibility check: how similar is the US (PNW) training data to our Central Asia data?
Outputs CSV tables only (no plots).

Needs:
  - PNW metadata:          comcat_metadata.csv
  - Phase 1 results folder: phase1_results/  (usable_events_<year>.csv, stations.csv, stations_channels.csv)

Run:
    python compare_pnw_asia.py --pnw comcat_metadata.csv --asia phase1_results
Options:
    --max-dist 300   --years 2019 2022   --drop-nets KN   --min-rate 40

Output folder ./compat_out :
    summary.csv               one row per variable: medians, overlap score, verdict
    quantiles_<var>.csv       10/25/50/75/90% per dataset and class
    bins_<var>.csv            share of records per bin, PNW vs Asia, per class
    class_balance.csv         records and events per class in each dataset
    channel_types.csv         instrument band (HH/BH/EH/SH) shares
    pnw_weights_distance.csv  how much to over/under-sample each PNW distance bin to look like Asia
    report.txt                short human-readable verdict
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pnw", default="comcat_metadata.csv")
ap.add_argument("--asia", default="phase1_results")
ap.add_argument("--out", default="compat_out")
ap.add_argument("--max-dist", type=float, default=300)
ap.add_argument("--min-rate", type=float, default=40)
ap.add_argument("--drop-nets", nargs="*", default=["KN"], help="networks that failed downloads in Phase 1")
ap.add_argument("--years", type=int, nargs="*", default=None, help="Asia years to use (default: all found)")
ap.add_argument("--max-per-event", type=int, default=3)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
report = []


def say(s=""):
    print(s)
    report.append(str(s))


def haversine_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def to_cls(s):
    s = s.astype(str).str.lower()
    return np.where(s.str.contains("explosion|blast"), "explosion",
                    np.where(s.str.contains("earthquake"), "earthquake", "other"))


# ------------------------------------------------------------------ PNW: one row per trace


# ------------------------------------------------------------------ column name resolver
# The README and the real CSV use slightly different names, so find columns by pattern.
import re as _re


def find_col(df, *candidates, pattern=None, exclude=("type", "uncertainty", "error", "author")):
    for c in candidates:
        if c in df.columns:
            return c
    if pattern:
        for c in df.columns:
            lc = c.lower()
            if _re.search(pattern, lc) and not any(x in lc for x in exclude):
                return c
    return None


def standardize_pnw(df):
    """Rename the real PNW columns to the names used in these scripts."""
    want = {
        "source_magnitude_preferred": find_col(df, "source_magnitude_preferred", "preferred_source_magnitude",
                                               "source_magnitude", pattern=r"magnitude"),
        "source_magnitude_type_preferred": find_col(df, "source_magnitude_type_preferred", "source_magnitude_type",
                                                    "preferred_source_magnitude_type",
                                                    pattern=r"magnitude_type", exclude=("uncertainty",)),
        "source_depth_km": find_col(df, "source_depth_km", pattern=r"source_depth", exclude=("uncertainty",)),
        "source_latitude_deg": find_col(df, "source_latitude_deg", pattern=r"source_lat"),
        "source_longitude_deg": find_col(df, "source_longitude_deg", pattern=r"source_lon"),
        "station_latitude_deg": find_col(df, "station_latitude_deg", pattern=r"station_lat"),
        "station_longitude_deg": find_col(df, "station_longitude_deg", pattern=r"station_lon"),
        "source_origin_time": find_col(df, "source_origin_time", pattern=r"origin_time", exclude=("uncertainty",)),
        "source_type": find_col(df, "source_type", pattern=r"^source_type$"),
        "station_channel_code": find_col(df, "station_channel_code", pattern=r"channel"),
        "station_network_code": find_col(df, "station_network_code", pattern=r"network"),
    }
    missing = [k for k, v in want.items() if v is None and k not in ("source_magnitude_type_preferred",)]
    if missing:
        raise SystemExit("Could not find columns: %s\nColumns in file:\n%s" % (missing, list(df.columns)))
    ren = {v: k for k, v in want.items() if v and v != k}
    if ren:
        print("Using columns:", ren)
    return df.rename(columns=ren)


p = standardize_pnw(pd.read_csv(args.pnw, low_memory=False))
pnw = pd.DataFrame({
    "dataset": "PNW",
    "event_id": p.event_id.astype(str),
    "cls": to_cls(p.source_type),
    "time": pd.to_datetime(p.source_origin_time, utc=True, errors="coerce"),
    "mag": p.source_magnitude_preferred,
    "mag_type": p.get("source_magnitude_type_preferred", pd.Series("?", index=p.index)).astype(str),
    "depth_km": p.source_depth_km,
    "dist_km": haversine_km(p.source_latitude_deg, p.source_longitude_deg,
                            p.station_latitude_deg, p.station_longitude_deg),
    "band": p.station_channel_code.astype(str).str[:2],
    "utc_offset": -8.0,
})
missing = p.get("trace_missing_channel", pd.Series(0, index=p.index)).fillna(0)
pnw = pnw[missing.values == 0]

# ------------------------------------------------------------------ Asia: one row per usable event-station pair
files = sorted(glob.glob(os.path.join(args.asia, "usable_events_*.csv")))
if not files:  # e.g. the zip created a nested folder: look in subfolders too
    files = sorted(glob.glob(os.path.join(args.asia, "**", "usable_events_*.csv"), recursive=True))
    if files:
        args.asia = os.path.dirname(files[0])
        print("Found Phase 1 files in:", args.asia)
if not files:
    raise SystemExit(f"No usable_events_*.csv found in {args.asia} or its subfolders.\n"
                     "Pass the folder that contains usable_events_2019.csv, stations.csv, stations_channels.csv")
if args.years:
    files = [f for f in files if any(str(y) in f for y in args.years)]
ev = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in files], ignore_index=True)
st = pd.read_csv(os.path.join(args.asia, "stations.csv"), parse_dates=["start", "end"])
ch = pd.read_csv(os.path.join(args.asia, "stations_channels.csv"))
st = st[(~st.net.isin(args.drop_nets)) & (st.max_rate >= args.min_rate) & (st.restricted != "closed")]
band = (ch[ch.rate >= args.min_rate].assign(band=ch.cha.str[:2])
          .groupby(["net", "sta"]).band.agg(lambda b: b.value_counts().index[0]).rename("band"))
st = st.join(band, on=["net", "sta"]).dropna(subset=["band"]).reset_index(drop=True)

d = haversine_km(ev.lat.values[:, None], ev.lon.values[:, None], st.lat.values[None], st.lon.values[None])
t = ev.time.values[:, None]
active = (st.start.values[None] <= t) & (t <= st.end.values[None])
d = np.where(active & (d <= args.max_dist), d, np.nan)
pairs = []
for i in range(len(ev)):
    js = np.where(np.isfinite(d[i]))[0]
    js = js[np.argsort(d[i, js])][: args.max_per_event]   # nearest N stations per event
    for j in js:
        pairs.append((i, j, d[i, j]))
pi = np.array([x[0] for x in pairs], int)
pj = np.array([x[1] for x in pairs], int)
asia = pd.DataFrame({
    "dataset": "Asia",
    "event_id": ev.event_id.astype(str).values[pi],
    "cls": to_cls(ev.event_type).astype(object)[pi] if len(pi) else [],
    "time": pd.to_datetime(ev.time.values[pi], utc=True),
    "mag": ev.mag.values[pi],
    "mag_type": ev.mag_type.astype(str).values[pi],
    "depth_km": ev.depth_km.values[pi],
    "dist_km": np.array([x[2] for x in pairs]),
    "band": st.band.values[pj],
    "utc_offset": 5.0,
})
# PNW gets the same distance window and per-event cap as Asia
pnw = pnw[pnw.dist_km <= args.max_dist]
pnw = pnw.sort_values("dist_km").groupby("event_id").head(args.max_per_event)

both = pd.concat([pnw, asia], ignore_index=True)
both = both[both.cls != "other"]
both["local_hour"] = (both.time.dt.hour + both.time.dt.minute / 60 + both.utc_offset) % 24

# ------------------------------------------------------------------ class balance
cb = (both.groupby(["dataset", "cls"])
          .agg(records=("event_id", "size"), events=("event_id", "nunique")).reset_index())
cb["record_share"] = cb.groupby("dataset").records.transform(lambda r: (r / r.sum()).round(3))
cb.to_csv(os.path.join(args.out, "class_balance.csv"), index=False)
say("CLASS BALANCE (records within %d km, max %d stations/event)" % (args.max_dist, args.max_per_event))
say(cb.to_string(index=False))

# ------------------------------------------------------------------ distributions
VARS = {
    "dist_km": [0, 25, 50, 100, 150, 200, 250, 300],
    "mag": [-1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 9],
    "depth_km": [-5, 0.5, 2, 5, 10, 15, 20, 30, 50, 700],
    "local_hour": list(range(0, 25, 3)),
}
summary = []
for var, edges in VARS.items():
    q = (both.groupby(["dataset", "cls"])[var]
             .quantile([.1, .25, .5, .75, .9]).unstack().round(2).reset_index())
    q.to_csv(os.path.join(args.out, f"quantiles_{var}.csv"), index=False)
    b = both.assign(bin=pd.cut(both[var], edges, include_lowest=True).astype(str))
    sh = (b.groupby(["cls", "bin", "dataset"]).size().unstack("dataset", fill_value=0))
    sh = sh / sh.groupby(level="cls").transform("sum")
    sh = sh.round(3).reset_index()
    sh.to_csv(os.path.join(args.out, f"bins_{var}.csv"), index=False)
    for c in ("earthquake", "explosion"):
        s = sh[sh.cls == c]
        if not {"PNW", "Asia"} <= set(s.columns):
            continue
        overlap = float(np.minimum(s.PNW, s.Asia).sum())  # 1 = identical, 0 = no overlap
        med_p = both[(both.dataset == "PNW") & (both.cls == c)][var].median()
        med_a = both[(both.dataset == "Asia") & (both.cls == c)][var].median()
        verdict = "similar" if overlap >= .7 else ("partly similar" if overlap >= .4 else "DIFFERENT")
        summary.append(dict(variable=var, cls=c, PNW_median=round(med_p, 2), Asia_median=round(med_a, 2),
                            overlap=round(overlap, 2), verdict=verdict))

# ------------------------------------------------------------------ instrument band
bt = both.groupby(["dataset", "band"]).size().unstack("dataset", fill_value=0)
bt = (bt / bt.sum()).round(3).reset_index()
bt.to_csv(os.path.join(args.out, "channel_types.csv"), index=False)
if {"PNW", "Asia"} <= set(bt.columns):
    summary.append(dict(variable="channel band", cls="all", PNW_median=None, Asia_median=None,
                        overlap=round(float(np.minimum(bt.PNW, bt.Asia).sum()), 2),
                        verdict="see channel_types.csv"))

# ------------------------------------------------------------------ magnitude types (scales differ!)
mt = both.groupby(["dataset", "mag_type"]).size().unstack("dataset", fill_value=0)
mt.sort_values(mt.columns[0], ascending=False).head(15).to_csv(os.path.join(args.out, "magnitude_types.csv"))

S = pd.DataFrame(summary)
S.to_csv(os.path.join(args.out, "summary.csv"), index=False)
say("\nSUMMARY (overlap: 1 = same distribution, 0 = no overlap)")
say(S.to_string(index=False))

# ------------------------------------------------------------------ reweighting PNW by distance
dbins = VARS["dist_km"]
w = []
for c in ("earthquake", "explosion"):
    a = pd.cut(both[(both.dataset == "Asia") & (both.cls == c)].dist_km, dbins).value_counts(normalize=True)
    pp = pd.cut(both[(both.dataset == "PNW") & (both.cls == c)].dist_km, dbins).value_counts(normalize=True)
    for k in a.index:
        w.append(dict(cls=c, _left=k.left, dist_bin=str(k), asia_share=round(a.get(k, 0), 3), pnw_share=round(pp.get(k, 0), 3),
                      pnw_weight=round(a.get(k, 0) / pp.get(k, np.nan), 2) if pp.get(k, 0) > 0 else None))
W = pd.DataFrame(w).sort_values(["cls", "_left"]).drop(columns="_left")
W.to_csv(os.path.join(args.out, "pnw_weights_distance.csv"), index=False)
say("\nPNW DISTANCE WEIGHTS (>1 = oversample this PNW bin to look like Asia; empty = PNW has no data there)")
say(W.to_string(index=False))

say("\nNOTES")
say("- Magnitude scales differ (PNW: Ml/Md; ISC: mb/ML...), so compare magnitudes only roughly - see magnitude_types.csv.")
say("- Depth and local hour are shortcut features; compare them to understand the labels, not to train on.")
say("- Asia records = nearest %d open stations (rate >= %g Hz) per event; real download success is ~50-70%%."
    % (args.max_per_event, args.min_rate))
with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print(f"\nDone. Send me the folder {args.out} (or at least summary.csv, class_balance.csv, pnw_weights_distance.csv).")
