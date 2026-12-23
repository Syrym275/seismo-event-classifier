"""
baseline_classic.py - experiment 0: no neural networks.

Hand-made physics features per trace (P/S amplitude ratios, P/noise, S/noise, coda/S, H/V, spectral shape,
in 4 frequency bands), then:
  rule_PS_Z_4-8Hz   one feature, one threshold (KNDC-style P/S discriminant)
  logreg            logistic regression on all features
  hgb               gradient boosting (sklearn HistGradientBoosting, LightGBM-like)

Split: train 2019-2021, validation 2022 (threshold chosen here), test 2023.
Not used as features: depth, time of day, location, station, magnitude, distance (shortcuts / catalog info).
Distance is only used to place the S window (predicted S-P time).

  python baseline_classic.py              # full run (about 10-20 min on CPU)
  python baseline_classic.py --quick      # tiny test
Outputs: results/classic/{metrics.csv, by_distance.csv, predictions_test.csv, feature_importance.csv, features.csv.gz}
The rule prediction column is a log10 P/S score, not an explosion probability.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

import sd_common as C

BANDS = [(1, 2), (2, 4), (4, 8), (8, 16)]


def windows(dist_km):
    """Sample windows per trace: noise, P, S, coda. S from predicted S-P time (Vp 6.0, Vs 3.5 km/s)."""
    tsp = np.asarray(dist_km, float) * (1 / 3.5 - 1 / 6.0)
    p = C.P_SAMPLE
    s = p + np.round(tsp * C.FS).astype(int)
    wp = np.round(np.clip(0.8 * tsp, 1.0, 5.0) * C.FS).astype(int)
    ws = np.round(np.clip(tsp, 2.0, 10.0) * C.FS).astype(int)
    w = {
        "noise": (np.full_like(s, 50), np.full_like(s, p - 50)),
        "P": (np.full_like(s, p), p + wp),
        "S": (s, s + ws),
        "coda": (s + ws, np.minimum(s + ws + 20 * int(C.FS), C.NSAMP)),
    }
    return w


def window_rms(cs, a, b):
    """cs: cumulative sum of squares (n, comps, T+1); a, b: (n,) sample indices -> rms (n, comps)."""
    a = np.clip(a, 0, cs.shape[-1] - 2)
    b = np.clip(b, a + 1, cs.shape[-1] - 1)
    hi = np.take_along_axis(cs, b[:, None, None].repeat(cs.shape[1], 1), axis=2)[..., 0]
    lo = np.take_along_axis(cs, a[:, None, None].repeat(cs.shape[1], 1), axis=2)[..., 0]
    return np.sqrt(np.maximum(hi - lo, 0) / (b - a)[:, None])


def features(meta, X, chunk=4096):
    w = windows(meta.path_ep_distance_km.values)
    eps = 1e-12
    out = []
    for i in range(0, len(X), chunk):
        sl = slice(i, i + chunk)
        x = X[sl].astype(np.float64)
        x -= x.mean(axis=-1, keepdims=True)
        f = {}
        logs = {}
        for lo, hi in BANDS:
            sos = butter(4, [lo, hi], btype="band", fs=C.FS, output="sos")
            y = sosfiltfilt(sos, x, axis=-1)
            e = np.concatenate([np.zeros(y.shape[:2] + (1,)), np.cumsum(y ** 2, axis=-1)], axis=-1)
            for name, (a, b) in w.items():
                r = window_rms(e, a[sl], b[sl])                       # (n, 3) for Z, N, E
                z = np.log10(r[:, 0] + eps)
                h = np.log10(np.sqrt((r[:, 1] ** 2 + r[:, 2] ** 2) / 2) + eps)
                logs[(name, lo, "Z")] = z
                logs[(name, lo, "H")] = h
        for lo, hi in BANDS:
            b = f"{lo}-{hi}Hz"
            g = lambda n, c: logs[(n, lo, c)]
            f[f"PS_Z_{b}"] = g("P", "Z") - g("S", "Z")
            f[f"PS_H_{b}"] = g("P", "H") - g("S", "H")
            f[f"PN_Z_{b}"] = g("P", "Z") - g("noise", "Z")
            f[f"SN_Z_{b}"] = g("S", "Z") - g("noise", "Z")
            f[f"CS_Z_{b}"] = g("coda", "Z") - g("S", "Z")
            f[f"HV_P_{b}"] = g("P", "H") - g("P", "Z")
            f[f"HV_S_{b}"] = g("S", "H") - g("S", "Z")
        for win in ("P", "S"):                                         # spectral shape (relative to band mean)
            mean = np.mean([logs[(win, lo, "Z")] for lo, _ in BANDS], axis=0)
            for lo, hi in BANDS:
                f[f"spec_{win}_Z_{lo}-{hi}Hz"] = logs[(win, lo, "Z")] - mean
        out.append(pd.DataFrame(f))
        C.log(f"  features {min(i + chunk, len(X))}/{len(X)}")
    return pd.concat(out, ignore_index=True)


def rule_scores(feature, train):
    """Fill missing P/S scores using only the finite training scores."""
    scores = feature.replace([np.inf, -np.inf], np.nan)
    median = scores.loc[train].median()
    if not np.isfinite(median):
        raise ValueError("P/S rule needs at least one finite training score")
    return scores.fillna(median).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny run to test the code")
    ap.add_argument("--eq-keep", type=float, default=1.0,
                    help="fraction of train earthquake events to keep (undersampling), default 1.0 = all")
    a = ap.parse_args()
    exp = "classic" if a.eq_keep >= 1 else f"classic_eqkeep{a.eq_keep:g}"
    if a.quick:
        C.RESULTS = os.path.join(C.HERE, "results_quick")
    out = os.path.join(C.RESULTS, exp)
    os.makedirs(out, exist_ok=True)

    meta, X = C.load_asia(limit_per_year=400 if a.quick else 0)
    fpath = os.path.join(out, "features.csv.gz")
    C.log("computing features ...")
    F = features(meta, X)
    del X
    pd.concat([meta[["event_id", "year", "split", "label", "source_type", "path_ep_distance_km"]], F], axis=1) \
        .to_csv(fpath, index=False)
    F = F.replace([np.inf, -np.inf], np.nan)

    keep = C.undersample_eq(meta, a.eq_keep)
    tr = ((meta.split == "train").values & keep)
    va = (meta.split == "val").values
    te = (meta.split == "test").values
    y = meta.label.values
    C.log(f"train {tr.sum()} (expl {y[tr].sum()}), val {va.sum()}, test {te.sum()}")

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {
        "logreg": make_pipeline(SimpleImputer(), StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced")),
        "hgb": HistGradientBoostingClassifier(max_iter=100 if a.quick else 600, learning_rate=0.05,
                                              max_leaf_nodes=31, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0),
    }
    rows, dist_rows, pred = [], [], meta.loc[te].copy()

    # one-feature rule: higher P/S on Z at 4-8 Hz -> explosion
    rule = "PS_Z_4-8Hz"
    s = rule_scores(F[rule], tr)
    thr = C.best_threshold(y[va], s[va])
    name = f"{exp}_rule_PS_Z_4-8Hz"
    rows += C.evaluate(meta[va], s[va], thr, name, "asia_val") + C.evaluate(meta[te], s[te], thr, name, "asia_test")
    dist_rows += C.by_distance(meta[te], s[te], thr, name, "asia_test")
    pred["score_rule_PS_Z_4-8Hz"] = s[te]

    for mname, mdl in models.items():
        C.log(f"training {mname} ...")
        mdl.fit(F[tr], y[tr])
        p = mdl.predict_proba(F)[:, 1]
        thr = C.best_threshold(y[va], p[va])
        name = f"{exp}_{mname}"
        rows += C.evaluate(meta[va], p[va], thr, name, "asia_val")
        rows += C.evaluate(meta[te], p[te], thr, name, "asia_test")
        dist_rows += C.by_distance(meta[te], p[te], thr, name, "asia_test")
        pred[f"p_{mname}"] = np.round(p[te], 5)
        if mname == "hgb":
            pi = permutation_importance(mdl, F[va], y[va], scoring="roc_auc", n_repeats=3, random_state=0)
            pd.DataFrame({"feature": F.columns, "auc_drop": pi.importances_mean}) \
                .sort_values("auc_drop", ascending=False).to_csv(os.path.join(out, "feature_importance.csv"),
                                                                 index=False)

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pd.DataFrame(dist_rows).to_csv(os.path.join(out, "by_distance.csv"), index=False)
    pred.to_csv(os.path.join(out, "predictions_test.csv"), index=False)
    show = met[(met.subset == "all")][["exp", "data", "level", "auc", "bal_acc", "f1_expl", "thr"]]
    print(show.round(4).to_string(index=False))
    C.log(f"done -> {out}")
    if not a.quick:
        C.summarize()


if __name__ == "__main__":
    main()
