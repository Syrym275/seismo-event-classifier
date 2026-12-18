"""
download_asia.py - build the Central Asia labeled waveform dataset
(Kazakhstan, Kyrgyzstan, Northern Xinjiang, Tajikistan).

One year at a time. Easiest: one command does every step for a year, and can be stopped and re-run
(finished work is skipped):

  python download_asia.py year 2020                 -> data/asia_2020/

Or the steps one by one (same --out for all four):

  events    ISC bulletin (FDSN) for one year  ->  <out>/events.csv      (same columns as Phase 1 files)
  plan      events.csv + station-channel CSV  ->  <out>/pairs.csv
            (event x up to 6 nearest 3-component candidate stations within 300 km, predicted P time)
  download  pairs.csv  ->  <out>/raw/<event_id>.mseed   (P-30 s .. P+120 s, native rate, counts)
                           <out>/inventory.xml           (channel orientations, for 1/2 -> N/E)
  build     raw/  ->  <out>/dataset/  SeisBench format, same as pnw_pretrain:
            90 s @ 50 Hz, ZNE, P at sample 750 (15 s before P), mean removed, not restituted;
            keeps the 3 nearest stations with good data per event

Labels: ISC event_type "earthquake" -> 0, "mining explosion" -> 1,
        "explosion" -> 1 but kept with source_type="explosion" so it can be excluded later,
        "experimental explosion" -> dropped.
P time: iasp91 prediction (TauP) from the ISC location; not a measured pick.

Examples:
  python download_asia.py events   --year 2020 --out data/asia_2020
  python download_asia.py plan     --out data/asia_2020          (reads data/asia_2020/events.csv)
  python download_asia.py plan     --events phase1_results/phase1_for_compare/usable_events_2022.csv --out data/asia_2022
  python download_asia.py download --out data/asia_2020 --limit 20      (quick test)
  python download_asia.py download --out data/asia_2020
  python download_asia.py build    --out data/asia_2020
"""
import argparse
import csv
import os
import re
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_CHANNELS = os.path.join(HERE, "phase1_results", "phase1_for_compare", "stations_channels.csv")
# Flinn-Engdahl regions kept: Kazakhstan, Kyrgyzstan, Northern Xinjiang (NNC-labelled blasts), Tajikistan.
# Not kept: earthquake-only neighbours (S. Xinjiang, Afghanistan, Hindu Kush, Tajikistan-Xinjiang border).
REGION_RE = r"KAZAKHSTAN|KYRGYZSTAN|ISSYK-KUL|NORTHERN XINJIANG|^TAJIKISTAN$"
TYPE_LABEL = {"earthquake": 0, "mining explosion": 1, "explosion": 1}
BAND_PREF = {"HH": 0, "BH": 1, "SH": 2}

RATE = 50.0          # output sampling rate
MIN_RATE = 40.0      # raw data below this rate is not used
BEFORE_P = 15.0      # seconds kept before P in the dataset
AFTER_P = 75.0       # seconds kept after P in the dataset
NSAMP = int((BEFORE_P + AFTER_P) * RATE)   # 4500
P_SAMPLE = int(BEFORE_P * RATE)            # 750
DL_BEFORE = 30.0     # seconds downloaded before predicted P
DL_AFTER = 120.0     # seconds downloaded after predicted P


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------- events
ISC_URL = "http://www.isc.ac.uk/fdsnws/event/1/query"
ISC_BOX = dict(minlatitude=35, maxlatitude=56, minlongitude=45, maxlongitude=93)   # covers all kept regions
EVENT_COLS = ["event_id", "time", "lat", "lon", "depth_km", "mag", "mag_type", "event_type",
              "type_certainty", "preferred_agency", "n_agencies", "agencies", "isc_reviewed"]


def parse_quakeml(path):
    from obspy import read_events
    rows = []
    for e in read_events(path):
        o = e.preferred_origin() or (e.origins[0] if e.origins else None)
        if o is None:
            continue
        m = e.preferred_magnitude() or (e.magnitudes[0] if e.magnitudes else None)
        agencies = sorted({x.creation_info.agency_id for x in e.origins
                           if x.creation_info and x.creation_info.agency_id})
        rows.append({
            "event_id": e.resource_id.id.split("=")[-1],
            "time": str(o.time).replace("T", " ").rstrip("Z"),
            "lat": o.latitude, "lon": o.longitude,
            "depth_km": o.depth / 1000.0 if o.depth is not None else np.nan,
            "mag": m.mag if m else np.nan, "mag_type": m.magnitude_type if m else "",
            "event_type": e.event_type or "", "type_certainty": e.event_type_certainty or "",
            "preferred_agency": o.creation_info.agency_id if o.creation_info else "",
            "n_agencies": len(agencies), "agencies": "|".join(agencies),
            "isc_reviewed": any(c.text.strip() == "Event reviewed by the ISC" for c in e.comments),
        })
    return pd.DataFrame(rows, columns=EVENT_COLS)


def cmd_events(a):
    import requests
    from obspy import UTCDateTime
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, "events.csv")
    chunk_dir = os.path.join(a.out, "isc_chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    t, t_end = UTCDateTime(a.year, 1, 1), UTCDateTime(a.year + 1, 1, 1)
    chunks = []
    while t < t_end:
        chunks.append((t, min(t + a.chunk_days * 86400, t_end)))
        t = chunks[-1][1]
    if a.limit_chunks:
        chunks = chunks[:a.limit_chunks]
    log(f"ISC events {a.year}: {len(chunks)} requests of {a.chunk_days} days (finished ones are skipped)")
    parts = []
    for i, (t0, t1) in enumerate(chunks, 1):
        f = os.path.join(chunk_dir, f"{t0.strftime('%Y%m%d')}.csv")
        if not os.path.exists(f):
            q = dict(ISC_BOX, starttime=t0.strftime("%Y-%m-%dT%H:%M:%S"), endtime=t1.strftime("%Y-%m-%dT%H:%M:%S"),
                     includeallorigins="true", includeallmagnitudes="true")
            xml = f + ".xml"
            for attempt in range(5):
                try:
                    r = requests.get(ISC_URL, params=q, timeout=600)
                    if r.status_code == 204:          # no events in this chunk
                        open(xml, "w").close()
                        break
                    r.raise_for_status()
                    end = r.content.rfind(b"</q:quakeml>")
                    if end < 0:                       # cut-off response: retry
                        raise ValueError("incomplete QuakeML")
                    with open(xml, "wb") as fh:       # ISC sometimes appends junk after the root tag
                        fh.write(r.content[:end + len(b"</q:quakeml>")])
                    break
                except Exception as ex:
                    log(f"  {t0.date} attempt {attempt + 1} failed ({type(ex).__name__}), retrying")
                    time.sleep(20 * (attempt + 1))
            else:
                sys.exit(f"ISC request failed for {t0.date}. Run the same command again later to continue.")
            df = parse_quakeml(xml) if os.path.getsize(xml) else pd.DataFrame(columns=EVENT_COLS)
            df.to_csv(f, index=False)
            os.remove(xml)
        parts.append(pd.read_csv(f, dtype={"event_id": str}))
        log(f"  {i}/{len(chunks)}  {t0.date}  {len(parts[-1])} events")
    ev = pd.concat(parts, ignore_index=True).drop_duplicates("event_id")
    n_all = len(ev)
    ev = ev[ev.mag.notna() & (ev.mag >= a.min_mag)].sort_values("time")
    ev.to_csv(out_csv, index=False)
    log(f"wrote {out_csv}: {len(ev)} events with magnitude >= {a.min_mag} (of {n_all} in the ISC box)")
    log("event types:", ev.event_type.value_counts().to_dict())


# --------------------------------------------------------------------------- plan
def cmd_plan(a):
    from obspy import UTCDateTime
    from obspy.geodetics.flinnengdahl import FlinnEngdahl
    from obspy.taup import TauPyModel

    events_path = a.events or os.path.join(a.out, "events.csv")
    ev = pd.read_csv(events_path, dtype={"event_id": str})
    for c in ("type_certainty", "mag_type", "preferred_agency"):
        ev[c] = ev[c].fillna("")
    log(f"events in file: {len(ev)}")
    ev = ev[ev.event_type.isin(TYPE_LABEL)].copy()
    fe = FlinnEngdahl()
    ev["region"] = [fe.get_region(lo, la) for la, lo in zip(ev.lat, ev.lon)]
    ev = ev[ev.region.str.contains(a.regions, regex=True)].copy()
    ev["label"] = ev.event_type.map(TYPE_LABEL)
    ev["depth_km"] = ev.depth_km.fillna(0).clip(lower=0)
    ev["t"] = [UTCDateTime(str(s).replace(" ", "T")) for s in ev.time]
    log(f"after type + region filter: {len(ev)}  ({ev.event_type.value_counts().to_dict()})")

    ch = pd.read_csv(a.channels, keep_default_na=False, dtype={"loc": str})
    ch = ch[ch.net.isin(a.networks.split(",")) & (ch.rate.astype(float) >= a.min_rate)].copy()
    ch["band"] = ch.cha.str[:2]
    ch["comp"] = ch.cha.str[2]
    ch = ch[ch.band.isin(BAND_PREF)]
    ch["t0"] = [UTCDateTime(str(s).replace(" ", "T")) for s in ch.start]
    ch["t1"] = [UTCDateTime(str(s).replace(" ", "T")) for s in ch.end]
    ch_t0 = np.array([t.timestamp for t in ch.t0])
    ch_t1 = np.array([t.timestamp for t in ch.t1])
    log(f"candidate channels: {len(ch)} on {ch.groupby(['net', 'sta']).ngroups} stations")

    model = TauPyModel("iasp91")
    p_cache = {}

    def p_time(dist_km, depth_km):
        key = (round(dist_km, 1), round(depth_km))
        if key not in p_cache:
            arr = model.get_travel_times(source_depth_in_km=key[1], distance_in_degree=key[0] / 111.195,
                                         phase_list=["ttp"])
            p_cache[key] = min(x.time for x in arr) if arr else np.nan
        return p_cache[key]

    rows = []
    for i, e in enumerate(ev.itertuples(index=False)):
        ts = e.t.timestamp
        act = ch[(ch_t0 <= ts) & (ch_t1 > ts)]
        if act.empty:
            continue
        # one 3-component channel group per station, best band first
        groups = []
        for (net, sta, loc, band), g in act.groupby(["net", "sta", "loc", "band"]):
            comps = set(g.comp)
            if "Z" in comps and ({"N", "E"} <= comps or {"1", "2"} <= comps):
                groups.append((net, sta, loc, band, float(g.lat.iloc[0]), float(g.lon.iloc[0]),
                               float(g.rate.max()), "".join(sorted(comps))))
        if not groups:
            continue
        gdf = pd.DataFrame(groups, columns=["net", "sta", "loc", "band", "slat", "slon", "srate", "comps"])
        gdf["bpref"] = gdf.band.map(BAND_PREF)
        gdf["lpref"] = (~gdf["loc"].isin(["", "00"])).astype(int)
        gdf = gdf.sort_values(["bpref", "lpref"]).drop_duplicates(["net", "sta"])
        gdf["dist_km"] = haversine_km(e.lat, e.lon, gdf.slat.values, gdf.slon.values)
        gdf = gdf[gdf.dist_km <= a.max_dist].sort_values("dist_km")
        chosen = []
        for s in gdf.itertuples(index=False):
            # skip a station within --min-sep km of one already chosen (array elements)
            if any(haversine_km(s.slat, s.slon, c.slat, c.slon) < a.min_sep for c in chosen):
                continue
            chosen.append(s)
            if len(chosen) == a.max_cand:
                break
        for s in chosen:
            tp = p_time(s.dist_km, e.depth_km)
            if not np.isfinite(tp):
                continue
            rows.append({
                "event_id": e.event_id, "origin_time": str(e.t), "lat": e.lat, "lon": e.lon,
                "depth_km": e.depth_km, "mag": e.mag, "mag_type": e.mag_type,
                "event_type": e.event_type, "type_certainty": e.type_certainty,
                "preferred_agency": e.preferred_agency, "region": e.region, "label": e.label,
                "net": s.net, "sta": s.sta, "loc": s.loc, "band": s.band, "comps": s.comps,
                "sta_lat": s.slat, "sta_lon": s.slon, "sta_rate": s.srate,
                "dist_km": round(s.dist_km, 2), "p_travel_s": round(tp, 3),
                "p_time": str(e.t + tp),
            })
        if (i + 1) % 1000 == 0:
            log(f"  planned {i + 1}/{len(ev)} events")

    pairs = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "pairs.csv")
    pairs.to_csv(path, index=False)
    n_ev = pairs.event_id.nunique()
    log(f"wrote {path}: {len(pairs)} event-station pairs, {n_ev} events "
        f"({len(ev) - n_ev} events had no usable station)")
    summ = pairs.drop_duplicates("event_id").event_type.value_counts()
    log("events by type:", summ.to_dict())
    log("pairs by network:", pairs.net.value_counts().to_dict())
    log("pairs by band:", pairs.band.value_counts().to_dict())


# --------------------------------------------------------------------------- download
_local = threading.local()


def get_client(name):
    if not hasattr(_local, "client"):
        from obspy.clients.fdsn import Client, RoutingClient
        _local.client = RoutingClient("iris-federator", timeout=120) if name == "federator" \
            else Client(name, timeout=120)
    return _local.client


def fetch_inventory(a, pairs, path):
    from obspy import UTCDateTime
    client = get_client(a.client)
    t0 = UTCDateTime(pairs.origin_time.min()) - 86400
    t1 = UTCDateTime(pairs.origin_time.max()) + 86400
    st = pairs.drop_duplicates(["net", "sta"])
    log(f"fetching channel inventory for {len(st)} stations ...")
    inv = client.get_stations(network=",".join(sorted(st.net.unique())),
                              station=",".join(sorted(st.sta.unique())),
                              starttime=t0, endtime=t1, level="channel")
    inv.write(path, format="STATIONXML")
    log(f"wrote {path}")


def download_event(a, eid, grp, raw_dir):
    from obspy import UTCDateTime
    from obspy.clients.fdsn.header import FDSNNoDataException
    bulk = []
    for r in grp.itertuples(index=False):
        p = UTCDateTime(r.p_time)
        for band in BAND_PREF:   # ask for HH, BH and SH: metadata often lists bands that were never archived
            bulk.append((r.net, r.sta, "*", band + "?", p - DL_BEFORE, p + DL_AFTER))
    for attempt in range(3):
        try:
            st = get_client(a.client).get_waveforms_bulk(bulk)
            break
        except FDSNNoDataException:
            return eid, 0, "nodata", ""
        except Exception as ex:   # timeouts, 5xx: retry, then leave for the next run
            err = f"{type(ex).__name__}: {str(ex)[:150]}"
            time.sleep(5 * (attempt + 1))
    else:
        return eid, 0, "error", err
    if len(st) == 0:
        return eid, 0, "nodata", "empty stream"
    tmp = os.path.join(raw_dir, f"{eid}.mseed.part")
    st.write(tmp, format="MSEED")
    os.replace(tmp, os.path.join(raw_dir, f"{eid}.mseed"))
    return eid, len(st), "ok", ""


def cmd_download(a):
    pairs = pd.read_csv(os.path.join(a.out, "pairs.csv"), keep_default_na=False, dtype={"loc": str})
    raw_dir = os.path.join(a.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    inv_path = os.path.join(a.out, "inventory.xml")
    need = set(zip(pairs.net, pairs.sta))
    if os.path.exists(inv_path):
        from obspy import read_inventory
        inv = read_inventory(inv_path)
        need -= {(n.code, s.code) for n in inv for s in n}
    if need:
        fetch_inventory(a, pairs, inv_path)

    log_path = os.path.join(a.out, "download_log.csv")
    done = set()
    if os.path.exists(log_path):
        lg = pd.read_csv(log_path, dtype={"event_id": str})
        keep = ["ok", "nodata"] if not a.retry_nodata else ["ok"]
        done = set(lg[lg.status.isin(keep)].event_id)
    done |= {f[:-6] for f in os.listdir(raw_dir) if f.endswith(".mseed")}

    pairs["event_id"] = pairs.event_id.astype(str)
    todo = [(eid, g) for eid, g in pairs.groupby("event_id", sort=False) if eid not in done]
    if a.limit:
        todo = todo[:a.limit]
    log(f"events: {pairs.event_id.nunique()} total, {len(done)} already done, {len(todo)} to download "
        f"with {a.workers} workers via {a.client}")
    if not todo:
        return

    new_log = not os.path.exists(log_path)
    t_start = time.time()
    counts = {"ok": 0, "nodata": 0, "error": 0}
    with open(log_path, "a", newline="") as fh, ThreadPoolExecutor(a.workers) as pool:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["event_id", "n_traces", "status", "error", "time"])
        futs = [pool.submit(download_event, a, eid, g, raw_dir) for eid, g in todo]
        for k, f in enumerate(as_completed(futs), 1):
            try:
                eid, n, status, err = f.result()
            except Exception as ex:   # never let one bad event stop the run
                eid, n, status, err = todo[futs.index(f)][0], 0, "error", f"{type(ex).__name__}: {ex}"[:150]
            counts[status] += 1
            w.writerow([eid, n, status, err, time.strftime("%Y-%m-%d %H:%M:%S")])
            fh.flush()
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t_start
                eta = el / k * (len(todo) - k)
                log(f"  {k}/{len(todo)}  {counts}  {k / el * 60:.0f} events/min  ETA {eta / 60:.0f} min")
    log("done. errors (timeouts etc.) are retried automatically on the next run.")


# --------------------------------------------------------------------------- build
def cut_component(tr, p, rate_out):
    from scipy.signal import resample_poly
    x = tr.data.astype(np.float64)
    x -= x.mean()
    sr = tr.stats.sampling_rate
    if abs(sr - rate_out) > 1e-6:
        fr = Fraction(rate_out / sr).limit_denominator(100)
        x = resample_poly(x, fr.numerator, fr.denominator)
    i0 = int(round((p - BEFORE_P - tr.stats.starttime) * rate_out))
    out = np.zeros(NSAMP, dtype=np.float64)
    a0, a1 = max(i0, 0), min(i0 + NSAMP, len(x))
    if a1 > a0:
        out[a0 - i0:a1 - i0] = x[a0:a1]
    missing = NSAMP - max(a1 - a0, 0)
    return out, missing


_SOS = None


def snr_db(x):
    """SNR on 2-20 Hz filtered copy (raw broadband is dominated by microseism noise)."""
    global _SOS
    from scipy.signal import butter, sosfiltfilt
    if _SOS is None:
        _SOS = butter(4, [2, 20], btype="band", fs=RATE, output="sos")
    x = sosfiltfilt(_SOS, x)
    noise = x[:P_SAMPLE - int(RATE)]                    # P-15 s .. P-1 s
    sig = x[P_SAMPLE:P_SAMPLE + int(10 * RATE)]         # P .. P+10 s
    n = np.mean(noise ** 2)
    return float(10 * np.log10(np.mean(sig ** 2) / n)) if n > 0 else np.nan


def extract_trace(st, p, inv):
    """3-component stream of one channel group -> (array 3 x NSAMP, missing, rotated, rate) or (None, reason)."""
    # drop low-rate data (e.g. 20 Hz BH: nothing above 10 Hz), and keep one rate if a channel changed rate
    st.traces = [tr for tr in st if tr.stats.sampling_rate >= MIN_RATE]
    if len(st) == 0:
        return None, f"sampling rate < {MIN_RATE:g} Hz"
    top = max(tr.stats.sampling_rate for tr in st)
    st.traces = [tr for tr in st if tr.stats.sampling_rate == top]
    try:
        st.merge(method=1)
    except Exception:
        return None, "merge failed"
    if any(np.ma.isMaskedArray(tr.data) for tr in st):
        return None, "gap in data"
    rotated = False
    if not st.select(component="N") and st.select(component="1"):
        try:
            st.rotate("->ZNE", inventory=inv, components=("Z12",))
            rotated = True
        except Exception:
            return None, "rotation failed"
    data, miss = [], []
    for c in "ZNE":
        sel = st.select(component=c)
        if not sel:
            return None, "missing component"
        x, m = cut_component(sel[0], p, RATE)
        data.append(x)
        miss.append(m)
    if max(miss) > 0.1 * NSAMP:
        return None, "window >10% outside data"
    x = np.stack(data)
    x -= x.mean(axis=1, keepdims=True)
    if not np.all(np.isfinite(x)) or np.any(x.std(axis=1) == 0):
        return None, "flat or invalid"
    return (x, max(miss), rotated, st[0].stats.sampling_rate), ""


def cmd_build(a):
    import seisbench.data as sbd
    from obspy import UTCDateTime, read, read_inventory

    pairs = pd.read_csv(os.path.join(a.out, "pairs.csv"), keep_default_na=False, dtype={"loc": str})
    pairs["event_id"] = pairs.event_id.astype(str)
    raw_dir = os.path.join(a.out, "raw")
    inv = read_inventory(os.path.join(a.out, "inventory.xml"))
    ds_dir = os.path.join(a.out, "dataset")
    os.makedirs(ds_dir, exist_ok=True)
    meta_path, wave_path = os.path.join(ds_dir, "metadata.csv"), os.path.join(ds_dir, "waveforms.hdf5")
    for p in (meta_path, wave_path):
        if os.path.exists(p):
            os.remove(p)

    reasons = {}
    n_ok = n_events = 0
    with sbd.WaveformDataWriter(meta_path, wave_path) as writer:
        writer.data_format = {"dimension_order": "CW", "component_order": "ZNE",
                              "measurement": "velocity", "unit": "counts",
                              "instrument_response": "not restituted", "sampling_rate": RATE}
        for k, (eid, grp) in enumerate(pairs.groupby("event_id", sort=False), 1):
            f = os.path.join(raw_dir, f"{eid}.mseed")
            if not os.path.exists(f):
                reasons["not downloaded"] = reasons.get("not downloaded", 0) + len(grp)
                continue
            st_all = read(f)
            kept = 0
            for r in grp.sort_values("dist_km").itertuples(index=False):
                if kept == a.max_sta:
                    break
                p = UTCDateTime(r.p_time)
                res, why = None, "no data for station"
                locs = sorted({tr.stats.location for tr in st_all.select(network=r.net, station=r.sta)},
                              key=lambda l: (l != r.loc, l))
                for band in BAND_PREF:                     # HH, then BH, then SH
                    for loc in locs:
                        st = st_all.select(network=r.net, station=r.sta, location=loc,
                                           channel=band + "?").copy()
                        if len(st) >= 3:
                            res, why = extract_trace(st, p, inv)
                            if res is not None:
                                break
                    if res is not None:
                        break
                if res is None:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                x, miss, rotated, rate0 = res
                snr = [snr_db(c) for c in x]
                meta = {
                    "event_id": eid,
                    "source_origin_time": r.origin_time,
                    "source_latitude_deg": r.lat, "source_longitude_deg": r.lon,
                    "source_depth_km": r.depth_km,
                    "source_type": r.event_type, "label": int(r.label),
                    "source_type_certainty": r.type_certainty,
                    "source_agency": r.preferred_agency, "source_region": r.region,
                    "preferred_source_magnitude": r.mag, "preferred_source_magnitude_type": r.mag_type,
                    "station_network_code": r.net, "station_code": r.sta,
                    "station_location_code": loc if loc else "--", "station_channel_code": band,
                    "station_latitude_deg": r.sta_lat, "station_longitude_deg": r.sta_lon,
                    "path_ep_distance_km": r.dist_km, "station_rank": kept + 1,
                    "trace_sampling_rate_hz": RATE, "trace_original_rate_hz": rate0,
                    "trace_start_time": str(p - BEFORE_P),
                    "trace_P_arrival_sample": P_SAMPLE, "trace_P_source": "taup_iasp91",
                    "trace_snr_db": "|".join(f"{s:.3f}" for s in snr),
                    "trace_missing_samples": int(miss), "trace_rotated_12": rotated,
                    "trace_component_order": "ZNE",
                }
                writer.add_trace(meta, x.astype(np.float32))
                kept += 1
                n_ok += 1
            n_events += kept > 0
            if k % 500 == 0:
                log(f"  built {k} events, {n_ok} traces")

    log(f"wrote {ds_dir}: {n_ok} traces from {n_events} events")
    for kk, v in sorted(reasons.items(), key=lambda t: -t[1]):
        log(f"  skipped {v:6d}  {kk}")
    log('load with: sbd.WaveformDataset(r"%s", component_order="ZNE", dimension_order="NCW")' % ds_dir)


# --------------------------------------------------------------------------- year (all steps)
def cmd_year(a):
    out = a.out or os.path.join("data", f"asia_{a.year}")
    if not os.path.exists(os.path.join(out, "events.csv")):
        cmd_events(argparse.Namespace(out=out, year=a.year, chunk_days=7, limit_chunks=0, min_mag=1.5))
    else:
        log("events.csv exists, skipping the events step")
    if not os.path.exists(os.path.join(out, "pairs.csv")):
        cmd_plan(argparse.Namespace(out=out, events=None, channels=DEF_CHANNELS, regions=REGION_RE,
                                    networks="II,IU,KC,KR,KZ,CK", min_rate=MIN_RATE, max_dist=300.0,
                                    max_cand=6, min_sep=20.0))
    else:
        log("pairs.csv exists, skipping the plan step")
    cmd_download(argparse.Namespace(out=out, client="federator", workers=4, limit=0, retry_nodata=False))
    cmd_build(argparse.Namespace(out=out, max_sta=3))
    log(f"year {a.year} finished. Check it with:  python check_asia_dataset.py {os.path.join(out, 'dataset')}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("events", help="download one year of ISC events")
    ev.add_argument("--year", type=int, required=True)
    ev.add_argument("--chunk-days", type=int, default=7, help="days per ISC request")
    ev.add_argument("--limit-chunks", type=int, default=0, help="only the first N requests (for a test)")
    ev.add_argument("--min-mag", type=float, default=1.5, help="same rule as the Phase 1 files")

    y = sub.add_parser("year", help="all steps for one year: events, plan, download, build")
    y.add_argument("year", type=int)
    y.add_argument("--out", default=None, help="default data/asia_<year>")

    p = sub.add_parser("plan", help="choose stations and predict P for every event")
    p.add_argument("--events", default=None,
                   help="events CSV (default: <out>/events.csv from the events step; or a Phase 1 file)")
    p.add_argument("--channels", default=DEF_CHANNELS, help="Phase 1 stations_channels.csv")
    p.add_argument("--regions", default=REGION_RE, help="regex on Flinn-Engdahl region name")
    p.add_argument("--networks", default="II,IU,KC,KR,KZ,CK")
    p.add_argument("--min-rate", type=float, default=40.0)
    p.add_argument("--max-dist", type=float, default=300.0, help="km")
    p.add_argument("--max-cand", type=int, default=6,
                   help="candidate stations per event (many have no archived data; build keeps the best 3)")
    p.add_argument("--min-sep", type=float, default=20.0, help="km between chosen stations (skips array elements)")

    d = sub.add_parser("download", help="download raw waveforms (resumable)")
    d.add_argument("--client", default="federator",
                   help="'federator' (routes to EarthScope, GFZ, ...) or an FDSN name like EARTHSCOPE")
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--limit", type=int, default=0, help="only this many events (for a test)")
    d.add_argument("--retry-nodata", action="store_true", help="also retry events that returned no data")

    b = sub.add_parser("build", help="raw -> SeisBench dataset")
    b.add_argument("--max-sta", type=int, default=3, help="nearest stations with good data kept per event")

    for s in (ev, p, d, b):
        s.add_argument("--out", required=True, help="output folder, e.g. data/asia_2022")
    a = ap.parse_args()
    {"events": cmd_events, "year": cmd_year, "plan": cmd_plan, "download": cmd_download,
     "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
