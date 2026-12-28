"""
explain.py - why did the two networks decide like this? Used by service.py (GET /explain/{event_id}).

Method (occlusion): hide one part of the recording, ask both networks again and see how the probability of a blast changes.
A hidden part is replaced by the background noise from before the event, so the networks still see a normal recording.
effect > 0: the part speaks for a blast, effect < 0: it speaks for an earthquake (change of the log-odds).
"""
import numpy as np

import sd_common as C

START = 250                                                    # the networks see samples 250-4250 of the 90 s
N = 4000
P = C.P_SAMPLE - START                                         # first wave, sample 500 = second 10
NOISE = P - 50                                                 # quiet part: until 1 s before the first wave
BANDS = [(1, 2), (2, 4), (4, 8), (8, 20)]
WIN, STEP = 200, 100                                           # sliding window: 4 s, moved by 2 s


def segments(km):
    """Time parts from the distance: S-P time with Vp 6.0 and Vs 3.5 km/s, the same rule as in figures/compute.py."""
    s = km * (1 / 3.5 - 1 / 6.0)
    a, b, c = P - 25, P + int(max(s - .5, 1) * 50), min(P + int((s + 12) * 50), N)
    return {"before": (0, a), "p": (a, b), "s": (b, c), "coda": (c, N)}


def background(x):
    """Noise from before the event, repeated forwards and backwards over the whole length."""
    q = x[..., :NOISE]
    q = np.concatenate([q, q[..., ::-1]], -1)
    return np.tile(q, N // q.shape[-1] + 1)[..., :N]


def band(x, lo, hi):
    f = np.fft.rfftfreq(N, 1 / C.FS)
    s = np.fft.rfft(x, axis=-1)
    s[..., (f < (0 if lo == 1 else lo)) | (f >= (25.1 if hi == 20 else hi))] = 0
    return np.fft.irfft(s, N, axis=-1)


def hidden_versions(x, km, fill="noise"):
    """x (3, 4000), preprocessed -> names, array (versions, 3, 4000). The first version is the original."""
    bg = background(x) if fill == "noise" else np.zeros_like(x)
    names, out = [("all", 0)], [x]
    for k, (a, b) in segments(km).items():
        y = x.copy()
        y[:, a:b] = bg[:, a:b]
        names.append(("time", k))
        out.append(y)
    for lo, hi in BANDS:
        q = band(x, lo, hi)
        names.append(("band", f"{lo}-{hi}"))
        out.append(x - q + (background(q) if fill == "noise" else 0))
    for a in range(0, N - WIN + 1, STEP):
        y = x.copy()
        y[:, a:a + WIN] = bg[:, a:a + WIN]
        names.append(("slide", a))
        out.append(y)
    return names, np.stack(out).astype(np.float32)


def logits(models, X):
    import torch
    with torch.inference_mode():
        return np.stack([torch.cat([models[k](torch.from_numpy(X[i:i + 64])).float() for i in range(0, len(X), 64)]).numpy()
                         for k in ("waveform", "spectrogram")])


PART = {"before": "Before the event", "p": "First wave (P)", "s": "Second wave (S)", "coda": "Fading end (coda)"}
BAND = {"1-2": "1-2 Hz, slow", "2-4": "2-4 Hz", "4-8": "4-8 Hz", "8-20": "8-20 Hz, fast"}
THE = {"before": "the quiet part before the event", "p": "the first wave (P)", "s": "the second wave (S)", "coda": "the fading end (coda)",
       "1-2": "the slow vibrations (1-2 Hz)", "2-4": "the vibrations of 2-4 Hz", "4-8": "the vibrations of 4-8 Hz",
       "8-20": "the fast vibrations (8-20 Hz)"}


def summary(p, blast, rows):
    """Two or three plain sentences: what speaks most for the answer, and what speaks against it."""
    side, word, other = (1, "a blast", "an earthquake") if blast else (-1, "an earthquake", "a blast")
    out = []
    for group in ("time", "band"):
        r = max((r for r in rows if r["group"] == group), key=lambda r: side * r["effect"])
        if side * (p - r["without"]) >= 0.02:                  # a change that is visible in the rounded numbers
            t = THE[r["key"]]
            out.append(f"{t[0].upper() + t[1:]} {'speak' if group == 'band' else 'speaks'} most for {word}: without "
                       f"{'them' if group == 'band' else 'it'}, the probability of a blast would be {r['without']:.2f} instead of {p:.2f}.")
        else:
            out.append(f"No single {'moment' if group == 'time' else 'group of vibrations'} decides alone: whichever one we hide, "
                       "the answer stays almost the same.")
    r = min(rows, key=lambda r: side * r["effect"])
    if side * (p - r["without"]) <= -0.02:
        t = THE[r["key"]]
        out.append(f"{t[0].upper() + t[1:]} {'speak' if r['group'] == 'band' else 'speaks'} more for {other}.")
    return out


def explain_event(models, x, km, names, threshold):
    """x: raw signals (stations, 3, 4500) -> what each part of the recording contributed to the decision."""
    X = C.preprocess(x.copy())[:, :, START:START + N]
    prob, stations = [], []
    for i in range(len(X)):
        parts, V = hidden_versions(X[i], km[i])
        L = logits(models, V)
        prob.append((1 / (1 + np.exp(-L))).mean(0))
        e = L.mean(0)
        slide = [(a, e[0] - e[j]) for j, (g, a) in enumerate(parts) if g == "slide"]
        cell = np.arange(0, N, STEP)                           # 40 cells of 2 s: mean of the windows that cover the cell
        heat = [np.mean([v for a, v in slide if a <= c < a + WIN]) for c in cell]
        z = X[i, 0].reshape(400, -1)
        seg = segments(km[i])
        stations.append({"station": names[i], "heat": [round(float(h), 3) for h in heat],
                         "low": [round(float(v), 3) for v in z.min(1)], "high": [round(float(v), 3) for v in z.max(1)],
                         "starts": {k: round(a / C.FS, 1) for k, (a, b) in seg.items()}})
    prob = np.clip(np.mean(prob, 0), 1e-4, 1 - 1e-4)           # networks and stations averaged, like in the decision
    eff = np.log(prob[0] / (1 - prob[0])) - np.log(prob / (1 - prob))
    rows = [{"group": g, "key": k, "label": (PART if g == "time" else BAND)[k], "effect": round(float(eff[j]), 3),
             "without": round(float(prob[j]), 3)} for j, (g, k) in enumerate(parts) if g in ("time", "band")]
    p = round(float(prob[0]), 3)
    return {"p_blast": p, "summary": summary(p, p >= threshold, rows), "parts": rows, "stations": stations}
