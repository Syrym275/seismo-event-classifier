"""
eda_dataset.py - exploratory analysis of the Asia and PNW datasets (metadata only, plus the 36 classic features).
  python eda_dataset.py
Writes eda/*.csv. Needs data/asia_<year>/dataset/metadata.csv, data/pnw/pnw_pretrain/metadata.csv and
results_spark/classic/features.csv.gz (the 36 hand-made features from baseline_classic.py).

Single-variable AUC: how well ONE column separates explosions from earthquakes on its own
(0.5 = useless, 1.0 = perfect; values below 0.5 mean "smaller value -> explosion", so we also give sep = max(auc, 1-auc)).
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eda")
os.makedirs(OUT, exist_ok=True)
YEARS = {2019: "train", 2020: "train", 2021: "train", 2022: "val", 2023: "test"}


def save(df, name, index=False):
    df.to_csv(os.path.join(OUT, name), index=index)
    print(f"\n=== {name}")
    print(df.to_string(index=index))


def auc1(y, x):
    ok = np.isfinite(x)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
        return np.nan
    return roc_auc_score(y[ok], x[ok])


def snr_mean(s):
    parts = s.astype(str).str.replace(r"[\[\]]", "", regex=True).str.split(r"[|,\s]+", expand=True, regex=True)
    return parts.apply(pd.to_numeric, errors="coerce").mean(axis=1)


# ------------------------------------------------------------------ load metadata
asia = []
for y, sp in YEARS.items():
    m = pd.read_csv(os.path.join(HERE, "data", f"asia_{y}", "dataset", "metadata.csv"),
                    dtype={"event_id": str}, low_memory=False)
    m["year"], m["split"] = y, sp
    asia.append(m)
asia = pd.concat(asia, ignore_index=True)
asia["label"] = asia.label.astype(int)

pnw = pd.read_csv(os.path.join(HERE, "data", "pnw", "pnw_pretrain", "metadata.csv"),
                  dtype={"event_id": str}, low_memory=False)
NCOL = {"asia": asia.shape[1] - 2, "pnw": pnw.shape[1]}     # original metadata columns (minus year/split we add)
pnw["label"] = (pnw.source_type == "explosion").astype(int)
lat1, lon1, lat2, lon2 = (np.radians(pnw[c]) for c in ("source_latitude_deg", "source_longitude_deg",
                                                         "station_latitude_deg", "station_longitude_deg"))
pnw["path_ep_distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat2 - lat1) / 2) ** 2 +
                                                          np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2))

for d in (asia, pnw):
    d["snr_db"] = snr_mean(d.trace_snr_db)
    t = pd.to_datetime(d.source_origin_time, utc=True, errors="coerce")
    d["year_"] = t.dt.year
    d["hour_utc"] = t.dt.hour + t.dt.minute / 60
asia["hour_local"] = (asia.hour_utc + 6) % 24        # Central Asia ~UTC+5/+6
pnw["hour_local"] = (pnw.hour_utc - 8) % 24          # PNW ~UTC-8 (ignores daylight saving)
for d in (asia, pnw):
    d["daytime"] = d.hour_local.between(8, 18).astype(float)

# ------------------------------------------------------------------ 1. what is a "sample" and what are the inputs
rows = []
for name, d in (("Asia 2019-2023", asia), ("PNW pretrain (all sets)", pnw), ("PNW set C", pnw[pnw.set_C == True])):
    ev = d.drop_duplicates("event_id")
    rows.append({"dataset": name, "traces": len(d), "events": len(ev), "stations": d.station_code.nunique(),
                 "networks": d.station_network_code.nunique(),
                 "traces_per_event_median": d.groupby("event_id").size().median(),
                 "expl_share_traces": round(d.label.mean(), 3), "expl_share_events": round(ev.label.mean(), 3),
                 "metadata_columns": NCOL["asia" if name.startswith("Asia") else "pnw"],
                 "model_input": "3 x 4500 waveform (CNN uses 3 x 4000 = 12,000 numbers)"})
save(pd.DataFrame(rows), "1_datasets_overview.csv")

# ------------------------------------------------------------------ 2. labels
lab = asia.groupby(["split", "year", "source_type"]).agg(traces=("event_id", "size"), events=("event_id", "nunique"))
lab = lab.reset_index().pivot_table(index=["split", "year"], columns="source_type", values=["events", "traces"])
lab.columns = [f"{a}_{b.replace(' ', '_')}" for a, b in lab.columns]
lab["expl_share_events"] = 1 - lab.events_earthquake / lab.filter(like="events_").sum(axis=1)
save(lab.round(3).reset_index().sort_values("year"), "2a_asia_labels_by_year.csv")
p = pnw.groupby("source_type").agg(traces=("event_id", "size"), events=("event_id", "nunique")).reset_index()
for s in "ABCDE":
    p[f"set_{s}_traces"] = pnw[pnw[f"set_{s}"] == True].groupby("source_type").size().reindex(p.source_type).values
save(p, "2b_pnw_labels.csv")

# ------------------------------------------------------------------ 3. metadata vs label (possible shortcuts)
# these are NOT model inputs; if one separates the classes well, a model could learn it indirectly (confound)
meta_cols = {"path_ep_distance_km": "trace", "snr_db": "trace", "preferred_source_magnitude": "event",
             "source_depth_km": "event", "hour_local": "event", "daytime": "event"}
rows = []
for dname, d in (("asia", asia), ("pnw", pnw)):
    for col, lvl in meta_cols.items():
        x = d if lvl == "trace" else d.drop_duplicates("event_id")
        v = pd.to_numeric(x[col], errors="coerce")
        q = v.groupby(x.label).quantile([0.25, 0.5, 0.75]).unstack()
        a = auc1(x.label.values, v.values)
        rows.append({"data": dname, "column": col, "level": lvl,
                     "eq_median": q.loc[0, 0.5], "eq_IQR": f"{q.loc[0, 0.25]:.1f}-{q.loc[0, 0.75]:.1f}",
                     "expl_median": q.loc[1, 0.5], "expl_IQR": f"{q.loc[1, 0.25]:.1f}-{q.loc[1, 0.75]:.1f}",
                     "auc_alone": round(a, 3), "sep": round(max(a, 1 - a), 3)})
save(pd.DataFrame(rows).round(2), "3_metadata_vs_label.csv")

# depth fixed at 0 / magnitude types: catalog artefacts that differ by class
ev = asia.drop_duplicates("event_id")
dep = ev.groupby("source_type").agg(events=("event_id", "size"),
                                    depth_is_0=("source_depth_km", lambda s: (s.fillna(0) == 0).mean()),
                                    daytime_8_18=("daytime", "mean"),
                                    mag_median=("preferred_source_magnitude", "median"))
save(dep.round(3).reset_index(), "3b_asia_catalog_by_type.csv")
mt = pd.crosstab(ev.preferred_source_magnitude_type.fillna("none"), ev.source_type, normalize="columns")
save(mt.round(3).reset_index(), "3c_asia_magnitude_type_by_class.csv")
ag = pd.crosstab(ev.source_agency.fillna("none"), ev.source_type)
save(ag.reset_index(), "3d_asia_agency_by_class.csv")

# PNW vs Asia: same columns side by side (domain shift)
rows = []
for col in ["path_ep_distance_km", "snr_db", "preferred_source_magnitude", "source_depth_km"]:
    for lab_, ln in ((0, "eq"), (1, "expl")):
        r = {"column": col, "class": ln}
        for dname, d in (("asia", asia), ("pnw", pnw)):
            v = pd.to_numeric(d.loc[d.label == lab_, col], errors="coerce")
            r[f"{dname}_median"], r[f"{dname}_p90"] = v.median(), v.quantile(0.9)
        rows.append(r)
save(pd.DataFrame(rows).round(2), "3e_asia_vs_pnw.csv")

# ------------------------------------------------------------------ 4. the 36 hand-made features (Asia)
F = pd.read_csv(os.path.join(HERE, "results_spark", "classic", "features.csv.gz"), dtype={"event_id": str})
feat = [c for c in F.columns if c not in ("event_id", "year", "split", "label", "source_type", "path_ep_distance_km")]
tr = F[F.split == "train"]
y = tr.label.values
dist = tr.path_ep_distance_km.values
mid = (dist > 100) & (dist <= 200)
rows = []
for c in feat:
    x = tr[c].values.astype(float)
    x0, x1 = x[y == 0], x[y == 1]
    sd = np.sqrt((np.nanvar(x0) + np.nanvar(x1)) / 2)
    a = auc1(y, x)
    am = auc1(y[mid], x[mid])
    rows.append({"feature": c, "missing_pct": round(100 * np.isnan(x).mean(), 2),
                 "eq_mean": np.nanmean(x0), "expl_mean": np.nanmean(x1),
                 "cohens_d": (np.nanmean(x1) - np.nanmean(x0)) / sd if sd > 0 else np.nan,
                 "corr_label": pd.Series(x).corr(pd.Series(y.astype(float))),
                 "auc_alone": a, "sep": max(a, 1 - a),
                 "sep_100_200km": max(am, 1 - am),
                 "corr_distance": pd.Series(x).corr(pd.Series(dist))})
fs = pd.DataFrame(rows).round(3).sort_values("sep", ascending=False)
imp = os.path.join(HERE, "results_spark", "classic", "feature_importance.csv")
if os.path.exists(imp):
    fi = pd.read_csv(imp)
    fi = fi.rename(columns={fi.columns[0]: "feature"}) if "feature" not in fi.columns else fi
    num = [c for c in fi.columns if c != "feature" and pd.api.types.is_numeric_dtype(fi[c])]
    if num:
        fs = fs.merge(fi[["feature", num[0]]].rename(columns={num[0]: "hgb_importance"}), on="feature", how="left")
save(fs, "4a_features_vs_label_train.csv")

# feature-feature correlation (train): full matrix + most redundant pairs
cm = tr[feat].corr()
cm.round(3).to_csv(os.path.join(OUT, "4b_feature_correlation_matrix.csv"))
iu = np.triu_indices(len(feat), 1)
pairs = pd.DataFrame({"f1": np.array(feat)[iu[0]], "f2": np.array(feat)[iu[1]], "r": cm.values[iu]})
pairs = pairs.reindex(pairs.r.abs().sort_values(ascending=False).index).head(20).round(3)
save(pairs, "4b_top_correlated_pairs.csv")
print(f"pairs with |r|>0.9: {(np.abs(cm.values[iu]) > 0.9).sum()} of {len(iu[0])}")

# drift: does each feature shift between train (2019-21) and test (2023)? standardized mean difference per class
rows = []
te = F[F.split == "test"]
for c in fs.feature.head(12):
    r = {"feature": c}
    for lab_, ln in ((0, "eq"), (1, "expl")):
        a_, b_ = tr.loc[tr.label == lab_, c], te.loc[te.label == lab_, c]
        r[f"{ln}_shift_sd"] = (b_.mean() - a_.mean()) / a_.std()
    a = auc1(te.label.values, te[c].values.astype(float))
    r["sep_train"] = fs.set_index("feature").loc[c, "sep"]
    r["sep_test"] = max(a, 1 - a)
    rows.append(r)
save(pd.DataFrame(rows).round(3), "4c_feature_drift_train_vs_test.csv")
print(f"\nCSV files in {OUT}")
