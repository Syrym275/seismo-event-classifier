"""
compress_test.py - how small can the combined model get without retraining?
Rounds the weights of both CNNs to fewer bits (per output channel) and scores the full 2023 test year.
  python compress_test.py        -> results_spark3/analysis/12_compression.csv
Size = bytes needed to store the weights (scales and BatchNorm values stay 32-bit).
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import sd_common as C
from spec_model import SpecCNN
from train_cnn import SeisCNN, predict


def load():
    ms = []
    for f, arch in (("results_spark/scratch", SeisCNN), ("results_spark3/spec_scratch", SpecCNN)):
        m = arch()
        m.load_state_dict(torch.load(os.path.join(C.HERE, f, "model_best.pt"), map_location="cpu",
                                     weights_only=False)["state_dict"])
        ms.append(m.eval())
    return ms


def round_weights(m, bits):
    """Round conv and linear weights to `bits`; returns the stored size in bytes."""
    size = 0
    for t in list(m.parameters()) + [b for b in m.buffers() if b.is_floating_point() and b.numel() < 5000]:
        n = t.numel()
        if t.dim() < 2 or bits == 32:
            size += 4 * n
            continue
        if bits == 16:
            t.data = t.data.half().float()
            size += 2 * n
            continue
        s = t.data.abs().flatten(1).amax(1).clamp(min=1e-12) / (2 ** (bits - 1) - 1)
        s = s.view(-1, *[1] * (t.dim() - 1))
        t.data = (t.data / s).round() * s
        size += n * bits / 8 + 4 * t.shape[0]
    return size


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 4))
    meta, X = C.load_asia([2023])
    Xd = torch.from_numpy(C.preprocess(X))
    rows, base = [], None
    for bits in (32, 16, 8, 6, 4):
        ms = load()
        size = sum(round_weights(m, bits) for m in ms)
        p = np.mean([predict(m, Xd, np.arange(len(meta)), torch.device("cpu")) for m in ms], axis=0)
        base = p if base is None else base
        ev = C.event_level(meta, p)
        rows.append({"bits": bits, "size_mb": size / 1e6, "auc_event": roc_auc_score(ev.label, ev.p),
                     "auc_trace": roc_auc_score(meta.label, p), "mean_prob_change": np.abs(p - base).mean(),
                     "decisions_changed": float(((C.event_level(meta, base).p >= .47) != (ev.p >= .47)).mean())})
        C.log(rows[-1])
        pd.DataFrame(rows).round(5).to_csv(os.path.join(C.HERE, "results_spark3", "analysis", "12_compression.csv"), index=False)


if __name__ == "__main__":
    main()
