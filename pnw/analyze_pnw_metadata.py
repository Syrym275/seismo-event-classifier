"""
Analyze the PNW metadata (comcat_metadata.csv) to decide how to sample it.
No waveforms needed.

Run (in the folder with comcat_metadata.csv):
    python -m pip install pandas numpy matplotlib
    python analyze_pnw_metadata.py
Options:
    python analyze_pnw_metadata.py --csv comcat_metadata.csv --max-dist 300 --snr-db 5 --eq-ratio 1.5

Output folder ./analysis_out :
    report.txt              all tables (send this back)
    fig_*.png               plots
    sample_selection.csv    the traces the simulated sampling would keep (trace_name, event_id, class, ...)
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="comcat_metadata.csv")
ap.add_argument("--out", default="analysis_out")
ap.add_argument("--max-dist", type=float, default=300, help="km, same as the Central Asia data")
ap.add_argument("--snr-db", type=float, default=5, help="min SNR (dB) on the median component")
ap.add_argument("--max-per-event", type=int, default=3)
ap.add_argument("--eq-ratio", type=float, default=1.5, help="earthquakes per explosion in the sample")
ap.add_argument("--utc-offset", type=float, default=-8, help="PNW local time offset for hour-of-day")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

lines = []


def out(s=""):
    print(s)
    lines.append(str(s))


def section(t):
    out("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, name), dpi=120)
    plt.close()


# ------------------------------------------------------------------ load + derive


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


m = standardize_pnw(pd.read_csv(args.csv, low_memory=False))
m["cls"] = m["source_type"].astype(str).str.lower()
m["time"] = pd.to_datetime(m["source_origin_time"], utc=True, errors="coerce")
m["year"] = m["time"].dt.year
m["local_hour"] = ((m["time"].dt.hour + m["time"].dt.minute / 60 + args.utc_offset) % 24).astype(float)
m["weekday"] = ((m["time"] + pd.Timedelta(hours=args.utc_offset)).dt.dayofweek)  # 0 = Monday


def haversine_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


m["dist_km"] = haversine_km(m.source_latitude_deg, m.source_longitude_deg,
                            m.station_latitude_deg, m.station_longitude_deg)


def parse_snr(s):
    """'6.1|3.0|11.7' -> median of the finite values (dB)."""
    try:
        v = np.array([float(x) for x in str(s).split("|")], dtype=float)
        v = v[np.isfinite(v)]
        return np.median(v) if len(v) else np.nan
    except ValueError:
        return np.nan


m["snr_med_db"] = m["trace_snr_db"].map(parse_snr) if "trace_snr_db" in m else np.nan
m["missing_ch"] = m.get("trace_missing_channel", 0).fillna(0)
m["has_P"] = m.get("trace_P_arrival_sample", pd.Series(np.nan, index=m.index)).notna()
m["has_S"] = m.get("trace_S_arrival_sample", pd.Series(np.nan, index=m.index)).notna()
classes = sorted(m.cls.unique())
ev = m.drop_duplicates("event_id")  # one row per event (event-level attributes)

# ------------------------------------------------------------------ 1. overview
section("1. OVERVIEW")
out(f"traces: {len(m):,}   events: {m.event_id.nunique():,}   years: {int(m.year.min())}-{int(m.year.max())}")
tab = pd.DataFrame({"traces": m.cls.value_counts(), "events": ev.cls.value_counts()})
tab["trace_share"] = (tab.traces / tab.traces.sum()).round(3)
tab["traces_per_event_mean"] = (tab.traces / tab.events).round(1)
out(tab.to_string())
tpe = m.groupby("event_id").size()
out(f"\ntraces (stations) per event: median {tpe.median():.0f}, mean {tpe.mean():.1f}, "
    f"90th pct {tpe.quantile(.9):.0f}, max {tpe.max()}")
out(f"events with >3 traces: {(tpe > 3).mean():.0%}  -> capping at {args.max_per_event}/event removes "
    f"{(tpe - args.max_per_event).clip(lower=0).sum():,} traces ({(tpe - args.max_per_event).clip(lower=0).sum() / len(m):.0%})")
if "source_type_pnsn_label" in m:
    out("\nPNSN label x source_type (events):")
    out(pd.crosstab(ev.source_type_pnsn_label, ev.cls).to_string())

# ------------------------------------------------------------------ 2. time
section("2. EVENTS PER YEAR AND CLASS  (for the time-based split)")
py = pd.crosstab(ev.year, ev.cls)
out(py.to_string())
splits = {"train <=2018": ev.year <= 2018, "val 2019-2020": ev.year.between(2019, 2020),
          "test 2021+": ev.year >= 2021}
out("\nproposed time split (events per class):")
out(pd.DataFrame({k: ev[v].cls.value_counts() for k, v in splits.items()}).fillna(0).astype(int).to_string())
py.plot(kind="bar", stacked=True, figsize=(11, 4), title="Events per year by class")
savefig("fig_events_per_year.png")

# ------------------------------------------------------------------ 3-5. magnitude, distance, depth
def describe_by_class(df, col, name):
    out(f"\n{name}:")
    out(df.groupby("cls")[col].describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string())


section("3. MAGNITUDE (events)")
describe_by_class(ev, "source_magnitude_preferred", "magnitude by class")
if "source_magnitude_type_preferred" in ev:
    out("\nmagnitude type by class:")
    out(pd.crosstab(ev.source_magnitude_type_preferred, ev.cls).to_string())

section("4. DISTANCE event-station (traces)")
describe_by_class(m, "dist_km", "distance (km) by class")
out(f"\nshare of traces within {args.max_dist:.0f} km:")
out(m.assign(ok=m.dist_km <= args.max_dist).groupby("cls").ok.mean().round(3).to_string())

section("5. DEPTH (events)  - shortcut check, do NOT use as a model input")
describe_by_class(ev, "source_depth_km", "depth (km) by class")
out("\nshare with depth <= 1 km:")
out(ev.assign(sh=ev.source_depth_km <= 1).groupby("cls").sh.mean().round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for c in classes:
    ax[0].hist(ev[ev.cls == c].source_magnitude_preferred.dropna(), bins=40, alpha=.5, density=True, label=c)
    ax[1].hist(m[(m.cls == c) & (m.dist_km < 500)].dist_km, bins=50, alpha=.5, density=True, label=c)
    ax[2].hist(ev[ev.cls == c].source_depth_km.dropna().clip(-2, 40), bins=42, alpha=.5, density=True, label=c)
for a, t in zip(ax, ["magnitude (events)", "distance km (traces, <500)", "depth km (events)"]):
    a.set_title(t)
    a.legend()
savefig("fig_mag_dist_depth.png")

# ------------------------------------------------------------------ 6. time of day
section("6. TIME OF DAY / WEEKDAY (events) - shortcut check")
out(ev.assign(day=ev.local_hour.between(8, 18)).groupby("cls").day.mean().round(3)
    .rename("share 08-18 local").to_string())
out(ev.assign(we=ev.weekday >= 5).groupby("cls").we.mean().round(3).rename("share weekend").to_string())
fig, ax = plt.subplots(figsize=(8, 4))
for c in classes:
    ax.hist(ev[ev.cls == c].local_hour.dropna(), bins=24, range=(0, 24), alpha=.5, density=True, label=c)
ax.set_title("Local hour of events")
ax.legend()
savefig("fig_hour_of_day.png")

# ------------------------------------------------------------------ 7. quality
section("7. QUALITY (traces): missing channels, SNR, picks")
out("missing channels by class (share of traces):")
out(pd.crosstab(m.cls, m.missing_ch, normalize="index").round(3).to_string())
describe_by_class(m, "snr_med_db", "median-component SNR (dB) by class")
out("\nshare of traces passing SNR threshold:")
out(pd.DataFrame({f">={t} dB": m.assign(p=m.snr_med_db >= t).groupby("cls").p.mean()
                  for t in (0, 5, 10, 15)}).round(3).to_string())
out("\nP / S pick available:")
out(m.groupby("cls")[["has_P", "has_S"]].mean().round(3).to_string())
fig, ax = plt.subplots(figsize=(8, 4))
for c in classes:
    ax.hist(m[m.cls == c].snr_med_db.dropna().clip(-10, 50), bins=60, alpha=.5, density=True, label=c)
ax.axvline(args.snr_db, c="k", ls="--", label=f"threshold {args.snr_db} dB")
ax.set_title("Median-component SNR (dB)")
ax.legend()
savefig("fig_snr.png")

# ------------------------------------------------------------------ 8. instruments
section("8. INSTRUMENTS (traces)")
out("channel code (HH=broadband high-rate, BH=broadband, EH=short-period, HN/EN=strong motion):")
out(pd.crosstab(m.station_channel_code, m.cls).to_string())
out("\ntop networks:")
out(pd.crosstab(m.station_network_code, m.cls).sort_values(classes[0], ascending=False).head(10).to_string())

# ------------------------------------------------------------------ 9. sampling simulation
section("9. SAMPLING SIMULATION")
f = m.copy()
steps = [("all traces", np.ones(len(f), bool)),
         (f"distance <= {args.max_dist:.0f} km", f.dist_km <= args.max_dist),
         ("no missing channel", f.missing_ch == 0),
         (f"SNR >= {args.snr_db} dB", f.snr_med_db >= args.snr_db),
         ("has P pick", f.has_P)]
keep = np.ones(len(f), bool)
rows = []
for name, cond in steps:
    keep &= np.asarray(cond)
    rows.append(dict(step=name, **f[keep].cls.value_counts().to_dict(), events=f[keep].event_id.nunique()))
f = f[keep]
# best N traces per event by SNR
f = f.sort_values("snr_med_db", ascending=False).groupby("event_id").head(args.max_per_event)
rows.append(dict(step=f"max {args.max_per_event} traces/event", **f.cls.value_counts().to_dict(),
                 events=f.event_id.nunique()))
out(pd.DataFrame(rows).fillna(0).set_index("step").astype(int).to_string())

# matched earthquake sampling in magnitude x distance bins (event-level magnitude, trace-level distance)
mag_bins = np.arange(-1, 7.01, 0.5)
dist_bins = np.array([0, 25, 50, 100, 150, 200, 300, 1e9])
f["mag_bin"] = pd.cut(f.source_magnitude_preferred, mag_bins)
f["dist_bin"] = pd.cut(f.dist_km, dist_bins)
blast_mask = f.cls.str.contains("explosion|blast")
target_cls = "earthquake"
need = (f[blast_mask].groupby(["mag_bin", "dist_bin"], observed=True).size() * args.eq_ratio).round().astype(int)
eq = f[f.cls == target_cls]
rng = np.random.default_rng(0)
picked, shortfall = [], 0
eq_groups = {k: g for k, g in eq.groupby(["mag_bin", "dist_bin"], observed=True)}
for key, n in need.items():
    g = eq_groups.get(key)
    have = 0 if g is None else len(g)
    if have:
        # sample whole events where possible: shuffle events, take their traces until n reached
        evs = g.event_id.unique()
        rng.shuffle(evs)
        sel = g.set_index("event_id").loc[evs].reset_index().head(n)
        picked.append(sel)
    shortfall += max(0, n - have)
eq_sample = pd.concat(picked) if picked else eq.head(0)
sample = pd.concat([f[blast_mask], eq_sample])

out(f"\nmatched sampling (earthquakes = {args.eq_ratio}x explosions in each magnitude x distance bin):")
out(sample.cls.value_counts().to_string())
out(f"events in sample: {sample.event_id.nunique():,}   bins where earthquakes ran short: "
    f"{shortfall:,} traces missing (fine if small)")
out("\nmatched-sample check (medians should now be close):")
out(sample.groupby("cls")[["source_magnitude_preferred", "dist_km", "snr_med_db"]].median().round(2).to_string())
out("\nsample by proposed split:")
sy = sample.year
out(pd.DataFrame({"train <=2018": sample[sy <= 2018].cls.value_counts(),
                  "val 2019-2020": sample[sy.between(2019, 2020)].cls.value_counts(),
                  "test 2021+": sample[sy >= 2021].cls.value_counts()}).fillna(0).astype(int).to_string())

# size estimate
for secs, hz in ((150, 100), (60, 50), (90, 50)):
    gb = len(sample) * 3 * secs * hz * 4 / 1e9
    out(f"size if stored as {secs}s @ {hz} Hz float32: {gb:.2f} GB")

cols = [c for c in ["trace_name", "event_id", "cls", "source_origin_time", "source_magnitude_preferred",
                    "dist_km", "snr_med_db", "station_network_code", "station_code", "station_location_code",
                    "station_channel_code", "trace_start_time", "trace_P_arrival_sample",
                    "trace_S_arrival_sample", "year"] if c in sample]
sample[cols].to_csv(os.path.join(args.out, "sample_selection.csv"), index=False)
out(f"\nsaved {len(sample):,} selected traces -> {os.path.join(args.out, 'sample_selection.csv')}")

with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print(f"\nDone. Send me {os.path.join(args.out, 'report.txt')} (and look at the fig_*.png files).")
