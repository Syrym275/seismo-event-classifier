"""
Decide WHICH PART of the PNW (US) dataset to use for pretraining.
Metadata only (comcat_metadata.csv), CSV output only.

Run:
    python pnw_pretrain_analysis.py --csv comcat_metadata.csv
Options:
    --snr-db 5  --max-per-event 3  --bands BH HH EH  --utc-offset -8

Output folder ./pretrain_out :
    01_quality_funnel.csv        how many traces survive each quality filter, per class
    02_redundancy.csv            stations per event, events per swarm/sequence
    03_explosion_sources.csv     explosion source clusters (mines): events per cluster
    04_station_concentration.csv stations that record mostly explosions (station shortcut risk)
    05_rare_useful.csv           far / large traces (most similar to Central Asia)
    06_year_class.csv            events per year per class (for the PNW validation split)
    07_candidate_sets.csv        candidate pretraining sets: size, balance, GB  <- the decision table
    candidate_<name>.csv         trace list for each candidate set (download list)
    report.txt                   everything above as text
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="comcat_metadata.csv")
ap.add_argument("--out", default="pretrain_out")
ap.add_argument("--snr-db", type=float, default=5)
ap.add_argument("--max-per-event", type=int, default=3)
ap.add_argument("--bands", nargs="*", default=["BH", "HH", "EH"])
ap.add_argument("--utc-offset", type=float, default=-8)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rep = []


def say(s=""):
    print(s)
    rep.append(str(s))


def save(df, name, title):
    df.to_csv(os.path.join(args.out, name), index=False)
    say("\n" + "=" * 78 + f"\n{title}   [{name}]\n" + "=" * 78)
    say(df.to_string(index=False) if len(df) < 60 else df.head(40).to_string(index=False) + "\n...")


# ------------------------------------------------------------------ load (robust column names)
def find_col(df, *cands, pattern=None, exclude=("type", "uncertainty", "error", "author")):
    for c in cands:
        if c in df.columns:
            return c
    if pattern:
        for c in df.columns:
            lc = c.lower()
            if re.search(pattern, lc) and not any(x in lc for x in exclude):
                return c
    return None


raw = pd.read_csv(args.csv, low_memory=False)
C = {
    "mag": find_col(raw, "source_magnitude_preferred", "preferred_source_magnitude", "source_magnitude", pattern="magnitude"),
    "lat": find_col(raw, "source_latitude_deg", pattern="source_lat"),
    "lon": find_col(raw, "source_longitude_deg", pattern="source_lon"),
    "slat": find_col(raw, "station_latitude_deg", pattern="station_lat"),
    "slon": find_col(raw, "station_longitude_deg", pattern="station_lon"),
    "time": find_col(raw, "source_origin_time", pattern="origin_time", exclude=("uncertainty",)),
    "type": find_col(raw, "source_type"),
    "depth": find_col(raw, "source_depth_km", pattern="source_depth", exclude=("uncertainty",)),
    "net": find_col(raw, "station_network_code", pattern="network"),
    "sta": find_col(raw, "station_code"),
    "band": find_col(raw, "station_channel_code", pattern="channel"),
    "snr": find_col(raw, "trace_snr_db", pattern="snr"),
    "miss": find_col(raw, "trace_missing_channel", pattern="missing"),
    "p": find_col(raw, "trace_P_arrival_sample", pattern="p_arrival_sample"),
    "s": find_col(raw, "trace_S_arrival_sample", pattern="s_arrival_sample"),
    "name": find_col(raw, "trace_name"),
}
need = ["mag", "lat", "lon", "slat", "slon", "time", "type", "net", "sta", "band"]
miss = [k for k in need if C[k] is None]
if miss:
    raise SystemExit(f"Missing columns {miss}. Columns in file: {list(raw.columns)}")


def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    x = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(x))


def snr_med(s):
    try:
        v = np.array([float(x) for x in str(s).split("|")])
        v = v[np.isfinite(v)]
        return np.median(v) if len(v) else np.nan
    except ValueError:
        return np.nan


m = pd.DataFrame({
    "trace_name": raw[C["name"]] if C["name"] else raw.index.astype(str),
    "event_id": raw.event_id.astype(str),
    "cls": np.where(raw[C["type"]].astype(str).str.lower().str.contains("explosion"), "explosion", "earthquake"),
    "time": pd.to_datetime(raw[C["time"]], utc=True, errors="coerce"),
    "mag": raw[C["mag"]], "lat": raw[C["lat"]], "lon": raw[C["lon"]],
    "depth": raw[C["depth"]] if C["depth"] else np.nan,
    "station": raw[C["net"]].astype(str) + "." + raw[C["sta"]].astype(str),
    "band": raw[C["band"]].astype(str).str[:2],
    "dist_km": hav(raw[C["lat"]], raw[C["lon"]], raw[C["slat"]], raw[C["slon"]]),
    "snr_db": raw[C["snr"]].map(snr_med) if C["snr"] else np.nan,
    "missing_ch": raw[C["miss"]].fillna(0) if C["miss"] else 0,
    "has_P": raw[C["p"]].notna() if C["p"] else True,
    "has_S": raw[C["s"]].notna() if C["s"] else False,
})
m["year"] = m.time.dt.year
say(f"Loaded {len(m):,} traces, {m.event_id.nunique():,} events, {m.time.min().date()} .. {m.time.max().date()}")

# ------------------------------------------------------------------ 1. quality funnel
steps = [("all", np.ones(len(m), bool)), ("3 components", m.missing_ch == 0),
         (f"SNR >= {args.snr_db} dB", m.snr_db >= args.snr_db), ("has P pick", m.has_P),
         (f"band in {args.bands}", m.band.isin(args.bands))]
keep = np.ones(len(m), bool)
rows = []
for name, cond in steps:
    keep &= np.asarray(cond)
    r = m[keep].cls.value_counts()
    rows.append(dict(step=name, earthquake_traces=int(r.get("earthquake", 0)), explosion_traces=int(r.get("explosion", 0)),
                     events=m[keep].event_id.nunique(), has_S_share=round(m[keep].has_S.mean(), 3)))
save(pd.DataFrame(rows), "01_quality_funnel.csv", "1. QUALITY FUNNEL (filters applied cumulatively)")
q = m[keep].copy()  # quality-filtered pool used below

# ------------------------------------------------------------------ 2. redundancy
tpe = q.groupby(["event_id", "cls"]).size().reset_index(name="n")
red = tpe.groupby("cls").n.describe(percentiles=[.5, .9]).round(1).reset_index()
red["traces_removed_by_cap"] = [int((tpe[tpe.cls == c].n - args.max_per_event).clip(lower=0).sum()) for c in red.cls]
# swarms / sequences: events in the same ~11 km cell within 3 days
evq = q.drop_duplicates("event_id")[["event_id", "cls", "time", "lat", "lon"]].copy()
evq["cell"] = (evq.lat / 0.1).round().astype(int).astype(str) + "_" + (evq.lon / 0.1).round().astype(int).astype(str)
evq = evq.sort_values("time")
evq["gap_days"] = evq.groupby("cell").time.diff().dt.total_seconds() / 86400
evq["seq_id"] = (evq.gap_days.isna() | (evq.gap_days > 3)).groupby(evq.cell).cumsum()
evq["seq"] = evq.cell + "_" + evq.seq_id.astype(str)
seq_size = evq.groupby(["seq", "cls"]).size().reset_index(name="events")
for c in ("earthquake", "explosion"):
    s = seq_size[seq_size.cls == c].events
    red.loc[red.cls == c, "sequences"] = len(s)
    red.loc[red.cls == c, "events_in_sequences_of_10plus"] = int(s[s >= 10].sum())
    red.loc[red.cls == c, "largest_sequence"] = int(s.max()) if len(s) else 0
save(red, "02_redundancy.csv", f"2. REDUNDANCY: traces per event (cap {args.max_per_event}) and swarms (same ~11 km cell, <=3 days apart)")
q = q.merge(evq[["event_id", "seq"]], on="event_id", how="left")

# ------------------------------------------------------------------ 3. explosion sources (mines)
ex = q[q.cls == "explosion"].drop_duplicates("event_id").copy()
ex["mine"] = (ex.lat / 0.05).round().astype(int).astype(str) + "_" + (ex.lon / 0.05).round().astype(int).astype(str)
mines = (ex.groupby("mine").agg(events=("event_id", "size"), lat=("lat", "mean"), lon=("lon", "mean"),
                                first=("year", "min"), last=("year", "max")).sort_values("events", ascending=False)
           .reset_index())
mines["cum_share"] = (mines.events.cumsum() / mines.events.sum()).round(3)
say(f"\nexplosion source clusters (~5 km cells): {len(mines)}; top 10 hold {mines.events.head(10).sum() / mines.events.sum():.0%} of explosion events")
save(mines.head(50), "03_explosion_sources.csv", "3. EXPLOSION SOURCES (top 50 clusters)")
q = q.merge(ex[["event_id", "mine"]], on="event_id", how="left")

# ------------------------------------------------------------------ 4. station concentration
sc = q.groupby("station").agg(traces=("cls", "size"), explosion_share=("cls", lambda c: (c == "explosion").mean())).reset_index()
sc["explosion_share"] = sc.explosion_share.round(3)
sc = sc.sort_values(["explosion_share", "traces"], ascending=False)
say(f"\nstations: {len(sc)}; with >50% explosion traces: {(sc.explosion_share > .5).sum()} "
    f"(holding {sc[sc.explosion_share > .5].traces.sum():,} traces)")
save(sc[sc.traces >= 50].head(40), "04_station_concentration.csv",
     "4. STATIONS WITH MOST EXPLOSIONS (>=50 traces) - station-shortcut risk")

# ------------------------------------------------------------------ 5. rare but useful (Asia-like)
rare = []
for name, cond in [("dist >= 100 km", q.dist_km >= 100), ("dist >= 150 km", q.dist_km >= 150),
                   ("mag >= 2.0", q.mag >= 2.0), ("dist >= 100 km & mag >= 2.0", (q.dist_km >= 100) & (q.mag >= 2.0))]:
    r = q[cond].cls.value_counts()
    rare.append(dict(subset=name, earthquake_traces=int(r.get("earthquake", 0)),
                     explosion_traces=int(r.get("explosion", 0)), events=q[cond].event_id.nunique()))
save(pd.DataFrame(rare), "05_rare_useful.csv", "5. RARE BUT USEFUL TRACES (most similar to Central Asia)")

# ------------------------------------------------------------------ 6. years
yc = pd.crosstab(q.drop_duplicates("event_id").year, q.drop_duplicates("event_id").cls).reset_index()
save(yc, "06_year_class.csv", "6. EVENTS PER YEAR (quality pool) - for a time-based PNW validation split")

# ------------------------------------------------------------------ 7. candidate pretraining sets
rng = np.random.default_rng(0)


def cap_per_event(df, n=args.max_per_event):
    return df.sort_values("snr_db", ascending=False).groupby("event_id").head(n)


def cap_per_group(df, col, n):
    """keep at most n events per group (sequence or mine), chosen at random."""
    ev = df.drop_duplicates("event_id")[["event_id", col]].sample(frac=1, random_state=0)
    keep_ev = ev.groupby(col, dropna=False).head(n).event_id
    return df[df.event_id.isin(keep_ev)]


def diverse_eq(df, target):
    """water-filling over distance x magnitude x year bins: take rare bins fully, cap common bins."""
    d = df.drop_duplicates("event_id").copy()
    d["bin"] = (pd.cut(d.dist_km, [0, 25, 50, 100, 150, 1e9]).astype(str) + "|" +
                pd.cut(d.mag, [-9, 0.5, 1, 1.5, 2, 2.5, 9]).astype(str) + "|" + (d.year // 5 * 5).astype(str))
    sizes = d.groupby("bin").size().sort_values()
    remaining, nbins, quota = target, len(sizes), {}
    for b, n in sizes.items():
        share = remaining // max(nbins, 1)
        quota[b] = min(n, share)
        remaining -= quota[b]
        nbins -= 1
    pick = pd.concat([g.sample(n=quota[b], random_state=0) for b, g in d.groupby("bin") if quota.get(b, 0) > 0])
    return df[df.event_id.isin(pick.event_id)]


base = cap_per_event(q)
eqp, exp = base[base.cls == "earthquake"], base[base.cls == "explosion"]
eq_dedup = cap_per_group(eqp, "seq", 5)            # max 5 events per swarm/sequence
n_ex_ev = exp.event_id.nunique()

cands = {
    "A_all_quality": base,
    "B_dedup_swarms": pd.concat([exp, eq_dedup]),
    "C_diverse_1.5x": pd.concat([exp, diverse_eq(eq_dedup, int(1.5 * n_ex_ev))]),
    "D_diverse_1x": pd.concat([exp, diverse_eq(eq_dedup, n_ex_ev)]),
    "E_diverse_1.5x_BH_HH": None,
}
# Repeat the diversity selection within A's BH/HH pool; do not filter C.
# This preserves E's original event selection and the associated experiment results.
e = base[base.band.isin(["BH", "HH"])]
ee, ex2 = e[e.cls == "earthquake"], e[e.cls == "explosion"]
cands["E_diverse_1.5x_BH_HH"] = pd.concat([ex2, diverse_eq(cap_per_group(ee, "seq", 5), int(1.5 * ex2.event_id.nunique()))])

rows = []
for name, df in cands.items():
    r = df.cls.value_counts()
    rows.append(dict(
        set=name, traces=len(df), events=df.event_id.nunique(),
        earthquake=int(r.get("earthquake", 0)), explosion=int(r.get("explosion", 0)),
        explosion_share=round(r.get("explosion", 0) / len(df), 3),
        far_ge100km=int((df.dist_km >= 100).sum()), mag_ge2=int((df.mag >= 2).sum()),
        stations=df.station.nunique(),
        GB_150s_100Hz=round(len(df) * 3 * 15000 * 4 / 1e9, 2),
        GB_90s_50Hz=round(len(df) * 3 * 4500 * 4 / 1e9, 2)))
    cols = [c for c in ["trace_name", "event_id", "cls", "time", "mag", "dist_km", "snr_db", "station", "band", "year", "mine", "seq"] if c in df]
    df[cols].to_csv(os.path.join(args.out, f"candidate_{name}.csv"), index=False)
save(pd.DataFrame(rows), "07_candidate_sets.csv", "7. CANDIDATE PRETRAINING SETS  <- choose one")
say("""
A_all_quality         every quality-filtered trace (max %d per event). Most data, 90/10 imbalance.
B_dedup_swarms        A, but max 5 events per earthquake swarm/sequence. Removes near-duplicates.
C_diverse_1.5x        all explosions + 1.5x as many earthquake EVENTS, spread over distance x magnitude x year bins
                      (rare far/large/old bins kept fully, common close/small bins capped).
D_diverse_1x          same as C but 1:1.
E_diverse_1.5x_BH_HH  independently reselect diverse earthquake events from A limited to BH/HH, keeping its explosions.
                      Uses the C-style 1.5x event target; E is not necessarily a subset of C.
                      Comparing C and E changes both channel coverage and the sampled event population.
""" % args.max_per_event)
with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print(f"\nDone. Send me {args.out}/07_candidate_sets.csv and report.txt")
