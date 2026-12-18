"""
check_asia_dataset.py - sanity checks for a dataset built by download_asia.py.

  python check_asia_dataset.py data/asia_2022/dataset

Prints tables: counts, traces per event, data validity, SNR, P-onset alignment,
P/S ratio by class (physics check), shortcut features (depth, hour of day).
"""
import sys
import warnings

import numpy as np
import pandas as pd
import seisbench.data as sbd
from obspy.signal.trigger import classic_sta_lta
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

path = sys.argv[1] if len(sys.argv) > 1 else "data/asia_2022/dataset"
ds = sbd.WaveformDataset(path, component_order="ZNE", dimension_order="NCW")
m = ds.metadata.copy()
X = ds.get_waveforms()                      # N x 3 x 4500
fs, p0 = 50.0, 750
m["cls"] = m.source_type.replace({"mining explosion": "mining expl", "explosion": "expl (KRNET)"})
m["dist_band"] = pd.cut(m.path_ep_distance_km, [0, 50, 100, 150, 200, 300])


def section(t):
    print("\n=== " + t)


section("size")
print(f"traces {len(m)}, events {m.event_id.nunique()}, array {X.shape}, {X.nbytes / 1e9:.2f} GB in memory")
print("duplicate event-station pairs:", m.duplicated(["event_id", "station_network_code", "station_code"]).sum())

section("events and traces by class")
print(pd.DataFrame({"events": m.groupby("cls").event_id.nunique(), "traces": m.groupby("cls").size()}))
print("traces per event:", m.groupby("event_id").size().value_counts().sort_index().to_dict())

section("traces by region x class")
print(pd.crosstab(m.source_region, m.cls, margins=True))

section("traces by network / band")
print(pd.crosstab(m.station_network_code, m.station_channel_code, margins=True))

section("data validity")
print("NaN/inf traces:", int((~np.isfinite(X)).any(axis=(1, 2)).sum()))
print("any flat component:", int((X.std(axis=2) == 0).any(axis=1).sum()))
print("traces with zero-padded samples:", int((m.trace_missing_samples > 0).sum()))
print("rotated from 1/2 to N/E:", int(m.trace_rotated_12.sum()))
peak = np.abs(X).max(axis=2)
clip = (np.abs(X) >= 0.999 * peak[..., None]).sum(axis=2).max(axis=1)
print("possibly clipped (>=20 samples at peak):", int((clip >= 20).sum()))

sos = butter(4, [2, 20], btype="band", fs=fs, output="sos")
Z = sosfiltfilt(sos, X[:, 0], axis=-1)

section("SNR on Z, 2-20 Hz (dB): median and share > 5 dB")
snr = m.trace_snr_db.str.split("|", expand=True).astype(float)[0]
m["snr_z"] = snr.values
t = m.groupby(["dist_band", "cls"]).snr_z.agg(["size", "median", lambda s: (s > 5).mean()])
t.columns = ["n", "median_dB", "share>5dB"]
print(t.round(2).unstack("cls"))

section("P onset vs predicted P (STA/LTA 0.5/5 s on Z, triggers >3 in P-5..P+15 s)")
on = []
for z in Z:
    r = classic_sta_lta(z, int(0.5 * fs), int(5 * fs))
    w = np.where(r[p0 - 250:p0 + 750] > 3)[0]
    on.append((w[0] - 250) / fs if len(w) else np.nan)
m["onset_s"] = on
g = m.groupby("dist_band").onset_s
print(pd.DataFrame({"triggered": g.apply(lambda s: s.notna().mean()), "median_s": g.median(),
                    "p10_s": g.quantile(0.1), "p90_s": g.quantile(0.9)}).round(2))

section("physics check: log10 P/S amplitude on Z, 2-8 Hz (expect explosions higher)")
sos2 = butter(4, [2, 8], btype="band", fs=fs, output="sos")
Z2 = sosfiltfilt(sos2, X[:, 0], axis=-1)
ps = []
for z, d in zip(Z2, m.path_ep_distance_km):
    s0 = p0 + int(d * (1 / 3.5 - 1 / 6.0) * fs)        # Sg/Lg after Pg
    if s0 + 250 > z.size or d < 20:
        ps.append(np.nan)
        continue
    pw = np.abs(z[p0:min(p0 + 250, s0)]).max()
    sw = np.abs(z[s0:s0 + 250]).max()
    ps.append(np.log10(pw / sw) if sw > 0 else np.nan)
m["log_ps"] = ps
good = m[m.snr_z > 5]
print(good.groupby(["dist_band", "cls"]).log_ps.median().unstack().round(2))

section("shortcut features (must NOT be model inputs)")
print("depth == 0 share:", m.groupby("cls").source_depth_km.apply(lambda s: (s <= 0.5).mean()).round(2).to_dict())
hour = (pd.to_datetime(m.source_origin_time).dt.hour + 6) % 24      # approx local time, UTC+6
print("daytime 08-18 local share:", m.assign(h=hour).groupby("cls").h.apply(
    lambda s: ((s >= 8) & (s < 18)).mean()).round(2).to_dict())
print("certainty:", pd.crosstab(m.cls, m.source_type_certainty).to_dict("index"))
