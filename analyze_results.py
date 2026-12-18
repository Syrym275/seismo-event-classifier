"""
analyze_results.py - summary tables from a results folder (default: results_spark).
  python analyze_results.py [results_dir]
Writes <results_dir>/analysis/*.csv (Asia 2023 test set, mean and std over seeds 0,1,2).
"""
import glob
import os
import re
import sys

import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_spark")
OUT = os.path.join(R, "analysis")
os.makedirs(OUT, exist_ok=True)


def model_of(exp):
    return re.sub(r"_s\d+$", "", exp)


def mean_std(df, keys, cols):
    g = df.groupby(keys)[cols].agg(["mean", "std"]).round(4)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g.insert(0, "n_seeds", df.groupby(keys).size())
    return g.reset_index()


met = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, "*", "metrics.csv"))], ignore_index=True)
met = met[met.data == "asia_test"].copy()
met["model"] = met.exp.map(model_of)
dist = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, "*", "by_distance.csv"))], ignore_index=True)
dist = dist[dist.data == "asia_test"].copy()
dist["model"] = dist.exp.map(model_of)

# 1. main models (all training data), event and trace level
full = met[(met.subset == "all") & ~met.model.str.contains(r"_f0\.|eqkeep")]
wide = full.pivot_table(index=["exp", "model"], columns="level", values=["auc", "bal_acc", "f1_expl"]).reset_index()
wide.columns = [f"{a}_{b}" if b else a for a, b in wide.columns]
t1 = mean_std(wide, "model", ["auc_event", "auc_trace", "bal_acc_event", "bal_acc_trace", "f1_expl_trace"])
t1.sort_values("auc_event_mean", ascending=False).to_csv(os.path.join(OUT, "1_main_models.csv"), index=False)

# 2. learning curves: event AUC vs fraction of Asia train events
lc = met[(met.subset == "all") & met.model.str.match(r"^(scratch|ft_C|ft_SSL)(_f[0-9.]+)?$")].copy()
lc["frac"] = lc.model.str.extract(r"_f([0-9.]+)$")[0].astype(float).fillna(1.0)
lc["base"] = lc.model.str.replace(r"_f[0-9.]+$", "", regex=True)
t2 = mean_std(lc, ["level", "base", "frac"], ["auc"])
t2 = t2.pivot_table(index=["level", "frac"], columns="base", values=["auc_mean", "auc_std"]).round(4)
t2.columns = [f"{b}_{a.replace('auc_', '')}" for a, b in t2.columns]
t2 = t2[[c for m in ("scratch", "ft_C", "ft_SSL") for c in (f"{m}_mean", f"{m}_std")]]
t2.reset_index().to_csv(os.path.join(OUT, "2_learning_curves_auc.csv"), index=False)

# 3. explosion type: earthquake vs mining blasts, earthquake vs KRNET explosions (event level)
main = ["scratch", "ft_C", "ft_A", "ft_B", "ft_D", "ft_E", "ft_SSL", "ft_C_eqkeep0.6", "scratch_eqkeep0.6",
        "classic_hgb", "ssl_linear_probe", "pre_C_zeroshot"]
sub = met[met.model.isin(main) & (met.level == "event") & (met.subset != "all")]
t3 = mean_std(sub, ["model", "subset"], ["auc", "recall_expl"])
t3 = t3.pivot_table(index="model", columns="subset", values=["auc_mean", "recall_expl_mean"]).round(4)
t3.columns = [f"{b}_{a.replace('_mean', '')}" for a, b in t3.columns]
t3.reindex([m for m in main if m in t3.index]).to_csv(os.path.join(OUT, "3_by_explosion_type_event.csv"))

# 4. distance bands (trace level AUC)
d = dist[dist.model.isin(["scratch", "ft_C", "ft_SSL", "classic_hgb"])]
t4 = mean_std(d, ["dist_band", "model"], ["auc"])
n = d.groupby("dist_band")[["n", "n_expl"]].first()
t4 = t4.pivot_table(index="dist_band", columns="model", values="auc_mean").round(4)
t4 = n.join(t4)[["n", "n_expl", "classic_hgb", "scratch", "ft_C", "ft_SSL"]]
t4 = t4.loc[sorted(t4.index, key=lambda s: float(s.strip("(").split(",")[0]))]
t4.to_csv(os.path.join(OUT, "4_by_distance_auc_trace.csv"))

# 5. paired per-seed differences vs scratch (same seed, event AUC)
ev = met[(met.subset == "all") & (met.level == "event")].copy()
ev["seed"] = ev.exp.str.extract(r"_s(\d+)$")[0].fillna("0").astype(int)
base = ev[ev.model == "scratch"].set_index("seed").auc
rows = []
for m in ["ft_C", "ft_A", "ft_B", "ft_D", "ft_E", "ft_SSL", "ft_C_eqkeep0.6", "scratch_eqkeep0.6"]:
    e = ev[ev.model == m].set_index("seed").auc
    diff = (e - base).dropna()
    rows.append({"model": m, "diff_vs_scratch_mean": round(diff.mean(), 4), "diff_min": round(diff.min(), 4),
                 "diff_max": round(diff.max(), 4), "seeds_better": int((diff > 0).sum()), "n_seeds": len(diff)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "5_vs_scratch_event_auc.csv"), index=False)

# 6. SSL linear-probe history
h = os.path.join(R, "ssl", "history.csv")
if os.path.exists(h):
    s = pd.read_csv(h).dropna(subset=["probe_val_auc"])[["epoch", "loss", "probe_val_auc"]].round(4)
    s.to_csv(os.path.join(OUT, "6_ssl_probe_history.csv"), index=False)

for f in sorted(glob.glob(os.path.join(OUT, "*.csv"))):
    print(f"\n=== {os.path.basename(f)}")
    print(pd.read_csv(f).to_string(index=False))
