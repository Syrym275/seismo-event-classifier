"""
region_classic.py - gradient boosting (36 physics features) on unseen regions, same protocol as train_cnn.py --holdout.
  python region_classic.py     -> results_spark3/analysis/13_region_boosting.csv and region_boosting_predictions.csv.gz
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import sd_common as C
from label_audit import load_events
from train_cnn import REGIONS, holdout_split

OUT = os.path.join(C.HERE, "results_spark3", "analysis")


def main():
    F = pd.read_csv(os.path.join(C.HERE, "results_spark", "classic", "features.csv.gz"), dtype={"event_id": str})
    cols = [c for c in F.columns if c not in ("event_id", "year", "split", "label", "source_type", "path_ep_distance_km")]
    e = load_events().set_index("event_id")
    F["source_region"] = e.source_region.loc[F.event_id].values
    F["month"] = e.month.loc[F.event_id].values
    tr0, va0 = np.where(F.split == "train")[0], np.where(F.split == "val")[0]
    rows, preds = [], []
    for seed in (0, 1, 2):
        for r in REGIONS:
            for control in (False, True):
                tr, _, inr = holdout_split(F, tr0, va0, r, control, seed)
                m = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                                   class_weight="balanced", random_state=seed)
                m.fit(F.loc[tr, cols], F.label.values[tr])
                te = np.where((F.split == "test").values & inr)[0]
                q = F.loc[te, ["event_id", "label", "month"]].assign(p=m.predict_proba(F.loc[te, cols])[:, 1])
                ev = q.groupby("event_id").agg(label=("label", "first"), month=("month", "first"), p=("p", "mean"))
                k = ~ev.month.isin([1, 12])
                rows.append({"region": r, "version": "included" if control else "unseen", "seed": seed,
                             "auc_catalog": roc_auc_score(ev.label, ev.p), "auc_months": roc_auc_score(ev.label[k], ev.p[k])})
                preds.append(ev.reset_index().assign(region=r, version=rows[-1]["version"], seed=seed))
                C.log(rows[-1])
                sys.stdout.flush()
    d = pd.DataFrame(rows)
    d.round(4).to_csv(os.path.join(OUT, "13_region_boosting.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(OUT, "region_boosting_predictions.csv.gz"), index=False)
    print(d.groupby(["region", "version"])[["auc_catalog", "auc_months"]].mean().round(3).unstack().to_string())


if __name__ == "__main__":
    main()
