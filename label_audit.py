"""
label_audit.py - are some "earthquakes" in the catalog really mine blasts?
The check does not use any model. An event labeled earthquake is SUSPICIOUS if it
  - has at least 20 catalog explosions (other days, all years) within 15 km, and
  - happened between 8:00 and 20:00 local time (UTC+6).
Real earthquakes do not follow working hours, so near mines the day count should be close to the night count.
  python label_audit.py      -> results_spark3/analysis/11_label_audit.csv, suspicious_labels.csv
"""
import os

import numpy as np
import pandas as pd

import sd_common as C

OUT = os.path.join(C.HERE, "results_spark3", "analysis")


def load_events():
    e = pd.concat([pd.read_csv(os.path.join(C.DATA, f"asia_{y}", "dataset", "metadata.csv"), dtype={"event_id": str},
                               low_memory=False).drop_duplicates("event_id").assign(year=y) for y in C.ASIA_YEARS],
                  ignore_index=True)
    t = pd.to_datetime(e.source_origin_time, utc=True, format="ISO8601") + pd.Timedelta(hours=6)
    e["hour"], e["month"], e["date"] = t.dt.hour, t.dt.month, t.dt.date
    e["day"] = e.hour.between(8, 19)
    ex = e[e.label == 1]
    la, lo = np.radians(ex.source_latitude_deg.values), np.radians(ex.source_longitude_deg.values)
    date = ex.date.values
    n = np.empty(len(e), int)
    for i in range(0, len(e), 500):
        b = e.iloc[i:i + 500]
        a, o = np.radians(b.source_latitude_deg.values)[:, None], np.radians(b.source_longitude_deg.values)[:, None]
        d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((a - la) / 2) ** 2 + np.cos(a) * np.cos(la) * np.sin((o - lo) / 2) ** 2))
        n[i:i + 500] = ((d < 15) & (b.date.values[:, None] != date)).sum(1)
    e["blasts_15km"] = n
    e["near_mine"] = n >= 20
    e["suspicious"] = (e.label == 0) & e.near_mine & e.day
    return e


def main():
    from sklearn.metrics import roc_auc_score
    e = load_events()
    q = e[(e.label == 0) & e.near_mine]
    g = q.groupby(["year", "month"]).day.agg(day="sum", all="size").reset_index()
    g["night"] = g["all"] - g.day
    b = e[e.near_mine & (e.label == 1)].groupby(["year", "month"]).size().rename("blasts").reset_index()
    g = b.merge(g, how="outer").fillna(0).sort_values(["year", "month"]).astype(int)
    g["excess_day"] = g.day - g.night
    g.to_csv(os.path.join(OUT, "11_label_audit.csv"), index=False)
    print(g.to_string(index=False))
    print(g.groupby("year")[["blasts", "day", "night", "excess_day"]].sum())
    e.loc[e.suspicious, ["event_id", "year", "month", "hour", "source_region", "source_agency", "source_latitude_deg",
                         "source_longitude_deg", "source_depth_km", "preferred_source_magnitude", "blasts_15km"]] \
        .to_csv(os.path.join(OUT, "suspicious_labels.csv"), index=False)
    print("\nEvent AUC, 2023 test (mean of 3 seeds)")
    k = e.set_index("event_id")
    rows = []
    for name, parts in {"waveform CNN": ["results_spark/scratch"], "spectrogram CNN": ["results_spark3/spec_scratch"],
                        "combined": ["results_spark/scratch", "results_spark3/spec_scratch"]}.items():
        for s in ("", "_s1", "_s2"):
            p = [pd.read_csv(os.path.join(C.HERE, f + s, "predictions_test.csv"), dtype={"event_id": str}) for f in parts]
            ev = C.event_level(p[0], np.mean([x.p_expl.values for x in p], axis=0))
            m = k.loc[ev.event_id]
            dec, sus = (m.month == 12).values, m.suspicious.values
            r = {"model": name}
            for lab, sel in (("all", np.ones(len(ev), bool)), ("without_december", ~dec), ("december", dec),
                             ("without_suspicious", ~sus)):
                r[lab] = roc_auc_score(ev.label[sel], ev.p[sel])
                r["n_" + lab] = int(sel.sum())
            rows.append(r)
    print(pd.DataFrame(rows).groupby("model").mean().round(4).T.to_string())


if __name__ == "__main__":
    main()
