"""
compute.py - numbers behind the figures that were not saved during training (results go to figures/cache/).
  python figures/compute.py embed       t-SNE map of what the waveform CNN learned (test 2023)
  python figures/compute.py occlude     how much the score drops when part of the signal is hidden
  python figures/compute.py shap        which physics features drive gradient boosting
Model: waveform CNN + spectrogram CNN, from scratch, seed 0 (best 2022 validation AUC).
"""
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(H))
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import sd_common as C

OUT = os.path.join(H, "cache")


def load_models():
    import torch
    from spec_model import SpecCNN
    from train_cnn import SeisCNN
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 4))
    ms = []
    for f, arch in (("results_spark/scratch", SeisCNN), ("results_spark3/spec_scratch", SpecCNN)):
        m = arch()
        m.load_state_dict(torch.load(os.path.join(C.HERE, f, "model_best.pt"), map_location="cpu",
                                     weights_only=False)["state_dict"])
        ms.append(m.eval())
    return ms


def test_subset(n, seed=0):
    d = os.path.join(C.DATA, "asia_2023", "dataset")
    m = pd.read_csv(os.path.join(d, "metadata.csv"), dtype={"event_id": str}, low_memory=False)
    m["row"] = np.arange(len(m))
    m = m.sample(n=n, random_state=seed).sort_index().reset_index(drop=True)
    X = C.preprocess(C.read_waveforms(os.path.join(d, "waveforms.hdf5"), m.trace_name))
    return m, X[:, :, 250:4250]                                   # evaluation window, P at sample 500


def embed():
    import torch
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    m, X = test_subset(4000)
    wave, _ = load_models()
    with torch.no_grad():
        F = np.concatenate([wave.features(torch.from_numpy(X[i:i + 256].copy())).numpy() for i in range(0, len(X), 256)])
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    xy = TSNE(perplexity=40, random_state=0, init="pca").fit_transform(PCA(30, random_state=0).fit_transform(F))
    m[["row", "event_id", "label", "source_type", "source_region", "station_code", "path_ep_distance_km"]].assign(
        x=xy[:, 0], y=xy[:, 1]).to_csv(os.path.join(OUT, "tsne.csv"), index=False)
    # how well do the learned features give away the region, compared with chance?
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from train_cnn import REGIONS
    r = m.source_region.map({x: k for k, v in REGIONS.items() for x in v})
    for name, sel in (("all", np.ones(len(m), bool)), ("earthquakes", (m.label == 0).values)):
        s = cross_val_score(LogisticRegression(max_iter=2000, C=.01, class_weight="balanced"), F[sel], r[sel],
                            groups=m.event_id[sel], cv=GroupKFold(5), scoring="balanced_accuracy")
        print("region from CNN features,", name, "balanced accuracy", s.mean().round(3), "chance 0.25")


def occlude():
    import torch
    from sklearn.metrics import roc_auc_score
    m, X = test_subset(1600, 1)
    ms, y = load_models(), m.label.values
    t = (np.arange(4000) - 500) / 50.0
    ts = m.path_ep_distance_km.values * (1 / 3.5 - 1 / 6.0)
    seg = {"noise": lambda i: t < -0.5, "p": lambda i: (t >= -0.5) & (t < max(ts[i] - .5, 1)),
           "s": lambda i: (t >= max(ts[i] - .5, 1)) & (t < ts[i] + 12), "coda": lambda i: t >= ts[i] + 12}
    fr = np.fft.rfftfreq(4000, 1 / 50)

    def score(Z):
        with torch.no_grad():
            p = [np.concatenate([torch.sigmoid(k(torch.from_numpy(Z[i:i + 300]))).numpy() for i in range(0, len(Z), 300)])
                 for k in ms]
        return [roc_auc_score(y, q) for q in (p[0], p[1], (p[0] + p[1]) / 2)]

    rows = [["none", "", *score(X.astype(np.float32).copy())]]
    M = {k: np.stack([f(i) for i in range(len(m))])[:, None] for k, f in seg.items()}
    for k, a in M.items():
        rows.append(["hide_time", k, *score(np.where(a, 0, X).astype(np.float32))])
    rows.append(["only_time", "noise", *score(np.where(M["noise"], X, 0).astype(np.float32))])
    S = np.fft.rfft(X, axis=-1)
    for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 20)):
        q = S.copy()
        q[..., (fr >= (0 if lo == 1 else lo)) & (fr < (25.1 if hi == 20 else hi))] = 0
        rows.append(["hide_band", f"{lo}-{hi}", *score(np.fft.irfft(q, 4000, axis=-1).astype(np.float32))])
    d = pd.DataFrame(rows, columns=["test", "part", "wave", "spec", "both"])
    d.to_csv(os.path.join(OUT, "occlusion.csv"), index=False)
    print(d.round(3).to_string())


def shap_values():
    import shap
    from sklearn.ensemble import HistGradientBoostingClassifier
    F = pd.read_csv(os.path.join(C.HERE, "results_spark", "classic", "features.csv.gz"))
    cols = [c for c in F.columns if c not in ("event_id", "year", "split", "label", "source_type", "path_ep_distance_km")]
    tr, te = F[F.split == "train"], F[F.split == "test"].sample(1500, random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, class_weight="balanced", random_state=0)
    clf.fit(tr[cols], tr.label)
    v = shap.TreeExplainer(clf).shap_values(te[cols])
    v = v[..., 1] if v.ndim == 3 else v
    np.savez_compressed(os.path.join(OUT, "shap.npz"), v=v, x=te[cols].values, cols=np.array(cols), y=te.label.values)
    o = np.argsort(-np.abs(v).mean(0))[:10]
    print([(cols[i], round(float(np.abs(v[:, i]).mean()), 3)) for i in o])


if __name__ == "__main__":
    {"embed": embed, "occlude": occlude, "shap": shap_values}[sys.argv[1]]()
