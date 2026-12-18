"""
show_example.py - print ONE real event from the Asia dataset: its traces (stations), a short piece of one
waveform (the numbers the CNN sees), and the 36 hand-made features of that trace.
  python show_example.py                 # a mining explosion from 2023
  python show_example.py earthquake      # an earthquake
"""
import sys

import numpy as np
import pandas as pd

import sd_common as C

kind = sys.argv[1] if len(sys.argv) > 1 else "mining explosion"
year = 2023
d = f"{C.DATA}/asia_{year}/dataset"
meta = pd.read_csv(f"{d}/metadata.csv", dtype={"event_id": str}, low_memory=False)

# an event of this type with exactly 3 stations, all at moderate distance
n = meta.groupby("event_id").size()
cand = meta[(meta.source_type == kind) & meta.event_id.map(n).eq(3)]
ev_id = cand.event_id.iloc[len(cand) // 2]
ev = meta[meta.event_id == ev_id].reset_index(drop=True)

print("=" * 90)
print("1) ONE EVENT (one row of the ISC catalog) =", ev_id)
print(ev[["source_origin_time", "source_latitude_deg", "source_longitude_deg", "source_depth_km",
          "preferred_source_magnitude", "source_type", "label", "source_region"]].iloc[:1].to_string(index=False))

print("\n2) ITS TRACES (one row per station that recorded it) - each row = one training sample")
print(ev[["station_network_code", "station_code", "path_ep_distance_km", "trace_snr_db", "label",
          "trace_name"]].to_string())

X = C.read_waveforms(f"{d}/waveforms.hdf5", ev.trace_name[:1])[0]          # shape (3, 4500)
print(f"\n3) THE WAVEFORM OF TRACE 0 = a table of 3 components x 4500 samples (50 per second, 90 s)")
print(f"   shape {X.shape}; P wave arrives at sample 750 (= 15 s). Raw numbers (counts), a few rows only:")
rows = [0, 1, 2, 749, 750, 751, 752, 760, 800, 1500, 4499]
w = pd.DataFrame({"sample": rows, "time_s": [r / 50 for r in rows],
                  "Z (up-down)": X[0, rows].round(0), "N (north)": X[1, rows].round(0),
                  "E (east)": X[2, rows].round(0)})
print(w.to_string(index=False))

Xp = C.preprocess(X[None].copy())[0]
print("\n4) AFTER PREPROCESSING (filter 1-20 Hz, divide by max) - what the CNN actually gets, values -1..1:")
w2 = pd.DataFrame({"sample": rows, "Z": Xp[0, rows].round(3), "N": Xp[1, rows].round(3), "E": Xp[2, rows].round(3)})
print(w2.to_string(index=False))

print("\n   max |amplitude| per second (Z component, preprocessed) - shows noise, then P, then S:")
sec = np.abs(Xp[0]).reshape(90, 50).max(axis=1)
print("   " + " ".join(f"{v:.2f}" for v in sec[5:45]) + "   (seconds 5..44)")

F = pd.read_csv(f"{C.HERE}/results_spark/classic/features.csv.gz", dtype={"event_id": str})
f = F[F.event_id == ev_id]
if len(f):
    print("\n5) THE 36 HAND-MADE FEATURES OF THE SAME TRACES (classic baseline input; log10 ratios):")
    cols = ["PS_Z_4-8Hz", "PS_Z_8-16Hz", "SN_Z_4-8Hz", "HV_P_1-2Hz", "spec_S_Z_1-2Hz", "spec_S_Z_8-16Hz"]
    print(f[["path_ep_distance_km", "label"] + cols].round(3).to_string(index=False), "  ... (30 more columns)")
