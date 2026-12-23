"""rescore.py - event scores of every run on three versions of the 2023 test labels -> figures/cache/scores.csv
  all      catalog labels as they are
  months   without January and December 2023, the only 2 of 60 months where day "earthquakes" near mines exceed night
           ones by more than 20 (see label_audit.py)
  clean    without every suspicious label (day + near a mine + labeled earthquake); optimistic, drops hard cases too"""
import glob
import os
import re
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(H))
sys.dont_write_bytecode = True
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import sd_common as C
from label_audit import load_events
from train_cnn import REGIONS

e = load_events()
e.to_pickle(os.path.join(H, "cache", "events.pkl"))
k = e.set_index("event_id")


def sets(ev):
    m = k.loc[ev.event_id]
    return {"all": ev.label.notna().values, "months": ~m.month.isin([1, 12]).values, "clean": ~m.suspicious.values}


rows = []
for f in glob.glob(os.path.join(C.HERE, "results_spark*", "*", "predictions_test.csv")):
    run = os.path.basename(os.path.dirname(f))
    d = pd.read_csv(f, dtype={"event_id": str}, low_memory=False)
    cols = {"p_hgb": "classic_hgb", "p_logreg": "classic_logreg"} if run == "classic" else {"p_expl": run}
    for c, name in cols.items():
        r = re.search(r"_(?:no|ctl)-(\w\w)", name)
        ev = C.event_level(d, d[c].values)
        for s, sel in sets(ev).items():
            x = ev[sel]
            rows.append({"run": name, "model": re.sub(r"_s\d$", "", name), "region": r.group(1) if r else "",
                         "labels": s, "n": len(x), "n_expl": int(x.label.sum()), "auc": roc_auc_score(x.label, x.p),
                         "ap": average_precision_score(x.label, x.p)})
        if name in ("scratch", "scratch_s1", "scratch_s2", "ft_C", "ft_C_s1", "ft_C_s2"):
            for reg, names in REGIONS.items():
                q = d[d.source_region.isin(names)]
                ev2 = C.event_level(q, q[c].values)
                for s, sel in sets(ev2).items():
                    x = ev2[sel]
                    rows.append({"run": name, "model": re.sub(r"_s\d$", "", name) + "_full", "region": reg, "labels": s,
                                 "n": len(x), "n_expl": int(x.label.sum()), "auc": roc_auc_score(x.label, x.p)})
for exp in ("scratch", "ft_C"):
    for sd in ("", "_s1", "_s2"):
        p = [pd.read_csv(os.path.join(C.HERE, q, "predictions_test.csv"), dtype={"event_id": str})
             for q in (f"results_spark/{exp}{sd}", f"results_spark3/spec_{exp}{sd}")]
        ev = C.event_level(p[0], (p[0].p_expl.values + p[1].p_expl.values) / 2)
        for s, sel in sets(ev).items():
            x = ev[sel]
            rows.append({"run": f"combined_{exp}{sd}", "model": f"combined_{exp}", "region": "", "labels": s, "n": len(x),
                         "n_expl": int(x.label.sum()), "auc": roc_auc_score(x.label, x.p),
                         "ap": average_precision_score(x.label, x.p)})
r = pd.DataFrame(rows).drop_duplicates(["run", "model", "region", "labels"])
r.to_csv(os.path.join(H, "cache", "scores.csv"), index=False)
t = r.pivot_table(index=["model", "region"], columns="labels", values="auc")[["all", "months", "clean"]].round(3)
show = t[t.index.get_level_values(0).str.fullmatch(r"(classic_\w+|scratch|ft_[A-E]|ft_SSL|spec_scratch|spec_ft_C|combined_\w+|scratch_f.*|ft_C_f.*|ft_SSL_f.*|(scratch|ft_C)_(full|no-..|ctl-..)|pre_C.*)")]
print(show.to_string())
print(r[r.model == "scratch"].groupby("labels")[["n", "n_expl"]].first())
