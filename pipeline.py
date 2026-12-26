"""
pipeline.py - one script from an event to a decision.

  python pipeline.py predict --time 2023-10-12T09:05:00 --lat 43.5 --lon 70.0 [--depth 0] [--id my_event]
  python pipeline.py latest  [--days 7] [--count 3]      newest events in our regions (EMSC), then predict each of them
  python pipeline.py monitor [--year 2023]               compare predictions with catalog labels month by month, raise alarms

predict:  1 stations   up to 6 near stations (300 km), predicted first-wave time   }  the SAME functions that built the
          2 download   raw signals from public FDSN archives                       }  training data (download_asia.py), so
          3 process    clean, 50 Hz, 90 s window, 1-20 Hz filter, scaling          }  training and use cannot differ
          4 model      waveform CNN + spectrogram CNN, average over stations
          5 decision   earthquake / blast / send to an analyst   (limits chosen on 2022)
Every answer is saved in runs/<id>/result.json and appended to runs/predictions.csv, which is what monitoring needs later.
Unknown region or no usable signal: the event goes to an analyst, the script never guesses.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import download_asia as D
import sd_common as C

RUNS = os.path.join(C.HERE, "runs")


def _weights(name, trained):
    """models/<name>.pt (shipped with the service) or the original training result"""
    f = os.path.join(C.HERE, "models", name + ".pt")
    return f if os.path.exists(f) else os.path.join(C.HERE, *trained)


MODELS = {"waveform": _weights("waveform", ("results_spark", "scratch", "model_best.pt")),
          "spectrogram": _weights("spectrogram", ("results_spark3", "spec_scratch", "model_best.pt"))}
LOW, HIGH, THRESHOLD = 0.218, 0.962, 0.47            # below LOW: earthquake, above HIGH: blast, between: analyst
ALARM_DISAGREE, ALARM_DAY_EXCESS = 0.05, 20
_models = {}


def models():
    if not _models:
        import torch
        from spec_model import SpecCNN
        from train_cnn import SeisCNN
        for name, cls in (("waveform", SeisCNN), ("spectrogram", SpecCNN)):
            m = cls()
            m.load_state_dict(torch.load(MODELS[name], map_location="cpu", weights_only=False)["state_dict"])
            _models[name] = m.eval()
    return _models


def score(x):
    """x: raw signals (stations, 3, 4500) -> probability of a blast per network and station."""
    import torch
    from train_cnn import predict
    X = torch.from_numpy(C.preprocess(x.copy()))
    return {k: predict(m, X, np.arange(len(X)), torch.device("cpu")) for k, m in models().items()}


def decide(p):
    if p <= LOW:
        return "earthquake", "labeled automatically"
    if p >= HIGH:
        return "blast", "labeled automatically"
    return ("probably a blast" if p >= THRESHOLD else "probably an earthquake"), "sent to an analyst"


def run_event(eid, when, lat, lon, depth=0.0, mag=np.nan, quiet=False):
    from obspy.geodetics.flinnengdahl import FlinnEngdahl
    import re
    t0 = time.time()
    out = os.path.join(RUNS, eid)
    os.makedirs(out, exist_ok=True)
    region = FlinnEngdahl().get_region(lon, lat)
    res = {"event_id": eid, "time": when, "lat": lat, "lon": lon, "region": region, "p_blast": None, "stations": []}

    def finish(answer, action, why=""):
        res.update(answer=answer, action=action, reason=why, seconds=round(time.time() - t0, 1),
                   created=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
        row = pd.DataFrame([{k: v for k, v in res.items() if k != "stations"} | {"n_stations": len(res["stations"])}])
        log = os.path.join(RUNS, "predictions.csv")
        row.to_csv(log, mode="a", header=not os.path.exists(log), index=False)
        print(f"\nEvent {eid}: {when}, {lat:.2f} N {lon:.2f} E, {region}")
        for s in res["stations"]:
            print(f"  {s['station']:8s} {s['km']:4.0f} km   waveform {s['waveform']:.2f}   spectrogram {s['spectrogram']:.2f}   average {s['p']:.2f}")
        p = "" if res["p_blast"] is None else f"   probability of a blast {res['p_blast']:.2f}"
        print(f"  => {answer.upper()} ({action}){p}{'   ' + why if why else ''}   [{res['seconds']} s]\n", flush=True)
        return res

    if not re.search(D.REGION_RE, region):
        return finish("unknown", "sent to an analyst", "the model was not trained in this region")
    # steps 1-3: exactly the functions that built the training data; the event type is a placeholder and is not used
    pd.DataFrame([dict.fromkeys(D.EVENT_COLS, "") | {"event_id": eid, "time": when, "lat": lat, "lon": lon, "depth_km": depth,
                                                      "mag": mag, "event_type": "earthquake"}]).to_csv(os.path.join(out, "events.csv"), index=False)
    say = D.log
    if quiet:
        D.log = lambda *a: None
    try:
        D.cmd_plan(argparse.Namespace(out=out, events=None, channels=D.DEF_CHANNELS, regions=D.REGION_RE, networks="II,IU,KC,KR,KZ,CK",
                                      min_rate=D.MIN_RATE, max_dist=300.0, max_cand=6, min_sep=20.0))
        D.cmd_download(argparse.Namespace(out=out, client="federator", workers=1, limit=0, retry_nodata=True))
        D.cmd_build(argparse.Namespace(out=out, max_sta=3))
    except Exception as e:
        return finish("unknown", "sent to an analyst", f"no usable signal ({type(e).__name__})")
    finally:
        D.log = say
    f = os.path.join(out, "dataset", "metadata.csv")
    m = pd.read_csv(f, dtype={"event_id": str}) if os.path.exists(f) else pd.DataFrame()
    if len(m) == 0:
        return finish("unknown", "sent to an analyst", "no usable signal")
    # step 4
    x = C.read_waveforms(os.path.join(out, "dataset", "waveforms.hdf5"), m.trace_name)
    s = score(x)
    avg = (s["waveform"] + s["spectrogram"]) / 2
    res["stations"] = [{"station": f"{r.station_network_code}.{r.station_code}", "km": float(r.path_ep_distance_km),
                        "waveform": round(float(a), 3), "spectrogram": round(float(b), 3), "p": round(float(p), 3)}
                       for r, a, b, p in zip(m.itertuples(), s["waveform"], s["spectrogram"], avg)]
    res["p_blast"] = round(float(avg.mean()), 3)
    # step 5
    return finish(*decide(float(avg.mean())))


def latest_events(days=7):
    """Newest events in our regions from EMSC, newest first."""
    import re

    import requests
    from obspy.geodetics.flinnengdahl import FlinnEngdahl
    b = D.ISC_BOX
    now = pd.Timestamp.now("UTC")
    r = requests.get("https://www.seismicportal.eu/fdsnws/event/1/query", timeout=30, params=dict(
        format="json", limit=300, start=(now - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S"), minlat=b["minlatitude"],
        maxlat=b["maxlatitude"], minlon=b["minlongitude"], maxlon=b["maxlongitude"]))
    if r.status_code == 204:
        return []
    r.raise_for_status()
    fe, out = FlinnEngdahl(), []
    for e in r.json()["features"]:
        q = e["properties"]
        region = fe.get_region(q["lon"], q["lat"])
        if re.search(D.REGION_RE, region) and now - pd.Timestamp(q["time"]) > pd.Timedelta(minutes=10):   # signal must be complete
            out.append({"id": "emsc_" + q["unid"], "time": q["time"].rstrip("Z"), "lat": q["lat"], "lon": q["lon"],
                        "depth": max(q["depth"] or 0.0, 0.0), "magnitude": q["mag"], "region": region})
    return out


def cmd_latest(a):
    ev = latest_events(a.days)[:a.count]
    for e in ev:
        run_event(e["id"], e["time"], e["lat"], e["lon"], e["depth"], e["magnitude"], quiet=True)
    print(f"{len(ev)} new events processed")


def cmd_monitor(a):
    """Labels arrive later. Then compare them with the stored predictions and look for sudden changes."""
    e = pd.read_pickle(os.path.join(C.HERE, "figures", "cache", "events.pkl"))
    w, s = (pd.read_csv(os.path.join(C.HERE, k, "predictions_test.csv"), dtype={"event_id": str})
            for k in ("results_spark/scratch", "results_spark3/spec_scratch"))
    ev = C.event_level(w, (w.p_expl + s.p_expl) / 2)[["event_id", "p"]].merge(e, on="event_id")
    ev = ev[ev.year == a.year]
    rows = []
    for m, q in ev.groupby("month"):
        sure = q[(q.p <= LOW) | (q.p >= HIGH)]
        bad = ((sure.p >= HIGH).astype(int) != sure.label).mean()
        near = q[(q.label == 0) & q.near_mine]
        day = int(near.day.sum() - (~near.day).sum())
        rows.append({"month": f"{a.year}-{m:02d}", "events": len(q), "automatic": f"{len(sure) / len(q):.0%}",
                     "sure but label differs": f"{bad:.1%}", "day excess near mines": day,
                     "ALARM": "CHECK LABELS" if bad > ALARM_DISAGREE or day > ALARM_DAY_EXCESS else ""})
    d = pd.DataFrame(rows)
    print(d.to_string(index=False))
    os.makedirs(RUNS, exist_ok=True)
    d.to_csv(os.path.join(RUNS, f"monitor_{a.year}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--time", required=True, help="origin time, UTC")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--depth", type=float, default=0.0)
    p.add_argument("--id", default="")
    q = sub.add_parser("latest")
    q.add_argument("--days", type=float, default=7)
    q.add_argument("--count", type=int, default=3)
    q = sub.add_parser("monitor")
    q.add_argument("--year", type=int, default=2023)
    a = ap.parse_args()
    if a.cmd == "predict":
        run_event(a.id or "ev_" + a.time.replace(":", "").replace("-", "")[:15], a.time, a.lat, a.lon, a.depth)
    else:
        {"latest": cmd_latest, "monitor": cmd_monitor}[a.cmd](a)


if __name__ == "__main__":
    main()
