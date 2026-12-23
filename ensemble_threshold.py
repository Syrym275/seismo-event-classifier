"""
ensemble_threshold.py - finish the combined model (waveform CNN + spectrogram CNN).

The runs only saved test predictions, so this scores the saved models on the 2022 validation year, picks the decision
threshold there (event level, best balanced accuracy) and applies it unchanged to the 2023 test year.
  python ensemble_threshold.py            # writes results_spark3/analysis/10_ensemble_threshold.csv
Validation probabilities are kept in results_spark3/analysis/val_predictions.csv.gz.
"""
import os

import numpy as np
import pandas as pd
import torch

import sd_common as C
from spec_model import SpecCNN
from train_cnn import SeisCNN, predict

PAIRS = {"scratch": "waveform + spectrogram CNN, from scratch",
         "ft_C": "waveform + spectrogram CNN, PNW pretrained + fine-tuned"}
OUT = os.path.join(C.HERE, "results_spark3", "analysis")


def folder(kind, exp, seed):
    root, name = ("results_spark", exp) if kind == "wave" else ("results_spark3", "spec_" + exp)
    return os.path.join(C.HERE, root, name + (f"_s{seed}" if seed else ""))


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 4))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, X = C.load_asia([2022])
    Xd = torch.from_numpy(C.preprocess(X)).to(dev)
    val = meta[["event_id", "station_code", "label", "source_type"]].copy()
    rows = []
    for exp, title in PAIRS.items():
        for seed in (0, 1, 2):
            pt = []
            for kind, arch in (("wave", SeisCNN), ("spec", SpecCNN)):
                f = folder(kind, exp, seed)
                m = arch().to(dev)
                m.load_state_dict(torch.load(os.path.join(f, "model_best.pt"), map_location=dev,
                                             weights_only=False)["state_dict"])
                val[f"{kind}_{exp}_s{seed}"] = predict(m, Xd, np.arange(len(meta)), dev)
                pt.append(pd.read_csv(os.path.join(f, "predictions_test.csv"), dtype={"event_id": str}))
            assert (pt[0].event_id.values == pt[1].event_id.values).all()
            ev = C.event_level(meta, val[[f"wave_{exp}_s{seed}", f"spec_{exp}_s{seed}"]].mean(axis=1))
            thr = C.best_threshold(ev.label, ev.p)
            te = C.event_level(pt[0], (pt[0].p_expl + pt[1].p_expl) / 2)
            v, t = C._metric_row(ev.label, ev.p, thr), C._metric_row(te.label, te.p, thr)
            rows.append({"model": title, "seed": seed, "threshold": thr, "val_auc": v["auc"], "test_auc": t["auc"],
                         **{f"test_{k}": t[k] for k in ("bal_acc", "f1_expl", "precision_expl", "recall_expl",
                                                        "recall_eq")}})
            C.log(rows[-1])
    d = pd.DataFrame(rows)
    d.round(4).to_csv(os.path.join(OUT, "10_ensemble_threshold.csv"), index=False)
    val.to_csv(os.path.join(OUT, "val_predictions.csv.gz"), index=False)
    print(d.drop(columns="seed").groupby("model").agg(["mean", "std"]).round(4).T.to_string())


if __name__ == "__main__":
    main()
