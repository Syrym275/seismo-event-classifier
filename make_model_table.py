"""
make_model_table.py - one row for every model we trained -> docs/all_models.csv
Reads the full result folders (results_spark3, results_adapt), which are not on GitHub, and stops if the counts do not match.
results_spark is not counted: its 78 runs are copies of runs in results_spark3.
  python figures/rescore.py && python make_model_table.py
"""
import glob
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R3 = os.path.join(HERE, "results_spark3")
REGION = {"kz": "Kazakhstan", "kg": "Kyrgyzstan", "xj": "Northern Xinjiang", "tj": "Tajikistan"}
MODES = {"lowlr": "10x smaller learning rate", "layerwise": "early layers learn slower", "freeze": "early layers frozen",
         "head": "only the last layer trained"}
FINAL = ("scratch", "spec_scratch")


def describe(run):
    """the name of a run -> group, network, training data, what was changed"""
    name = re.sub(r"_s\d$", "", run)
    net = "spectrogram CNN" if name.startswith("spec_") else "waveform CNN"
    k = name.removeprefix("spec_")
    frac = re.search(r"_f(0\.\d+)", k)
    hold = re.search(r"_(no|ctl)-(\w\w)", k)
    mode = next((m for m in MODES if f"_{m}" in k), None)
    us = re.match(r"(?:pre|ft)_([A-E])", k)
    data = (f"US set {us[1]}" if k.startswith("pre_") else f"US set {us[1]}, then Central Asia" if us
            else "Central Asia signals without labels, then with labels" if k.startswith("ft_SSL") else "Central Asia")
    note = [MODES[mode]] if mode else []
    if hold:
        group = "region test"
        note.append("region removed from training" if hold[1] == "no" else "control: region included, same number of events")
    elif frac:
        group = "part of the training data"
    elif "eqkeep" in k:
        group = "fewer earthquakes"
        note.append("60% of the training earthquakes")
    elif k.startswith("pre_"):
        group = "US data only"
    elif us:
        group = "US data, then ours"
    elif k.startswith("ft_SSL"):
        group = "self-supervised, then ours"
    else:
        group = "our data only"
    return {"group": group, "model": net, "trained_on": data, "change": "; ".join(note),
            "share_of_training_events": float(frac[1]) if frac else 1.0, "region": REGION[hold[2]] if hold else ""}


def main():
    s = pd.read_csv(os.path.join(HERE, "figures", "cache", "scores.csv")).fillna({"region": ""})
    s = s[~s.model.str.endswith("_full")].pivot(index="run", columns="labels", values="auc")
    rows = []
    for f in sorted(glob.glob(os.path.join(R3, "*", "config.json"))):
        run = os.path.basename(os.path.dirname(f))
        h = pd.read_csv(os.path.join(R3, run, "history.csv"))
        d = describe(run)
        rows.append({"id": run, **d, "seed": json.load(open(f, encoding="utf-8"))["seed"],
                     "tested_on": d["region"] or "all regions", "epochs": len(h), "minutes": round(h.sec.sum() / 60, 1),
                     "best_val_auc_recording": h.val_auc.max(), "test_auc_event": s["all"][run],
                     "test_auc_event_without_jan_dec": s["months"][run], "final_model": "yes" if run in FINAL else ""})
    cnn = len(rows)

    h = pd.read_csv(os.path.join(R3, "ssl", "history.csv"))
    rows.append({"id": "ssl_encoder", "group": "self-supervised encoder", "model": "waveform CNN", "seed": 0,
                 "trained_on": "Central Asia signals without labels", "share_of_training_events": 1.0, "epochs": len(h),
                 "minutes": round(h.sec.sum() / 60, 1), "change": "no labels, so no score of its own; used by all ft_SSL runs"})

    a = pd.read_csv(os.path.join(HERE, "results_adapt", "summary.csv"))
    a = a[a["mode"] != "zero"].sort_values(["region", "mode", "n", "seed"])
    for r in a.itertuples():
        ft = r.mode == "adapt"
        rows.append({"id": f"wave_{r.region}_{r.mode}_{r.wanted}_s{r.seed}", "group": "adaptation to a region", "model": "waveform CNN",
                     "trained_on": f"Central Asia without {REGION[r.region]}, then its events" if ft else f"{REGION[r.region]} only",
                     "change": f"{r.n} local events, {r.n_expl} explosions" + ("" if ft else "; new model for comparison"),
                     "region": REGION[r.region], "tested_on": REGION[r.region], "seed": r.seed,
                     "test_auc_event": r.auc_catalog, "test_auc_event_without_jan_dec": r.auc_months})

    b = pd.read_csv(os.path.join(R3, "analysis", "13_region_boosting.csv"))
    for r in b.itertuples():
        rows.append({"id": f"boosting_{r.region}_{r.version}_s{r.seed}", "group": "region test", "model": "gradient boosting",
                     "trained_on": "Central Asia, 36 physics features", "region": REGION[r.region], "tested_on": REGION[r.region],
                     "change": "region removed from training" if r.version == "unseen" else "control: region included, same number of events",
                     "share_of_training_events": 1.0, "seed": r.seed, "test_auc_event": r.auc_catalog,
                     "test_auc_event_without_jan_dec": r.auc_months})
    for run, m in (("classic_logreg", "logistic regression"), ("classic_hgb", "gradient boosting")):
        rows.append({"id": run, "group": "simple models", "model": m, "trained_on": "Central Asia, 36 physics features", "seed": 0,
                     "share_of_training_events": 1.0, "tested_on": "all regions", "test_auc_event": s["all"][run],
                     "test_auc_event_without_jan_dec": s["months"][run]})

    d = pd.DataFrame(rows)
    assert (cnn, len(a), len(b), len(d)) == (180, 96, 24, 303), (cnn, len(a), len(b), len(d))
    assert d.id.is_unique and d.test_auc_event.isna().sum() == 1
    os.makedirs(os.path.join(HERE, "docs"), exist_ok=True)
    d["epochs"] = d.epochs.astype("Int64")
    d.round(4).to_csv(os.path.join(HERE, "docs", "all_models.csv"), index=False, lineterminator="\n")
    print(d.groupby("group", sort=False).agg(models=("id", "size"), lowest=("test_auc_event", "min"), median=("test_auc_event", "median"),
                                             highest=("test_auc_event", "max")).round(3).to_string())
    print("models:", len(d), "| neural networks:", int(d.model.str.contains("CNN").sum()),
          "| logged GPU hours of 181 runs:", round(d.minutes.sum() / 60, 1), "| epochs:", int(d.epochs.sum()))


if __name__ == "__main__":
    main()
