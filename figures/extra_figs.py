"""Figures inspired by the ALMA deck (ablation, size against quality, split strip, simple idea): python figures/extra_figs.py"""
import traceback

from sklearn.metrics import roc_auc_score

from style import *


def f35():
    S = scores(); h = pred("classic").p_hgb.values; e = events().set_index("event_id"); full, one, plus = [], [], []
    for x in ("", "_s1", "_s2"):
        w, s = pred("scratch" + x), pred("spec_scratch" + x, R3); d = w.assign(p=(w.p_expl + s.p_expl) / 2, b=(w.p_expl + s.p_expl + h) / 3)
        d = d[~e.loc[d.event_id].month.isin([1, 12]).values].sort_values("path_ep_distance_km").groupby("event_id"); y = d.label.first()
        full.append(roc_auc_score(y, d.p.mean())); one.append(roc_auc_score(y, d.p.first())); plus.append(roc_auc_score(y, d.b.mean()))
    g = lambda k: S[(S.model == k) & (S.labels == "months") & (S.region == "")].auc.mean(); F = np.mean(full)
    L = [("Two CNNs → 36 physics features", g("classic_hgb"), BLUE), ("Without the spectrogram CNN", g("scratch"), BLUE), ("Without the waveform CNN", g("spec_scratch"), BLUE), ("Only the nearest station", np.mean(one), G2), ("With US pretraining", g("combined_ft_C"), G2), ("With gradient boosting added", np.mean(plus), G2)]
    print("full", F.round(4), [(a[0], round(a[1], 4)) for a in L])
    f, ax = fig("The two networks do the work, other changes matter little", f"Change in event-level ROC-AUC when we change one thing in the full model ({F:.3f}). Blue: clear loss. Gray: small or no effect.", CLN + ". Mean of 3 training runs, gradient boosting 1 run.", left=.33, right=.95, top=.80, bottom=.10)
    for i, (n, v, c) in enumerate(L):
        y = len(L) - 1 - i; d = v - F; ax.barh(y, d, .44, color=c); ax.text(min(d, 0) - .0005, y, f"{d:+.3f}".replace("-", "−"), ha="right", va="center", fontsize=21, fontweight="bold"); ax.text(.0022, y, f"{v:.3f}", va="center", fontsize=16, color=G1)
    ax.axvline(0, color=INK, lw=1.5); ax.text(-.0004, 5.62, "full model", ha="right", fontsize=14, color=G1); ax.text(.0022, 5.62, "score", fontsize=14, color=G1)
    ax.set_yticks(range(len(L) - 1, -1, -1), [a[0] for a in L], fontsize=18, color=INK); ax.set_xlim(-.033, .006); ax.set_ylim(-.5, 5.6); ax.set_xticks([]); ax.spines[["left", "bottom"]].set_visible(False)
    save(f, "35_ablation")


def f36():
    d = pd.read_csv(os.path.join(R3, "analysis", "12_compression.csv")); S = scores(); print(d.to_string())
    f, ax = fig("The model can be 4 times smaller with the same quality", "Weights rounded to fewer bits, no retraining. Each dot is the combined model, tested on the full 2023 test year.", CAT + ", training run 1. Size = space for the weights of both networks. 32 bits is the original.", left=.09, right=.95)
    ax.plot(d.size_mb, d.auc_event, color=BLUE, lw=3, marker="o", ms=15, mec="white", mew=2)
    for _, r in d.iterrows():
        ax.text(r.size_mb, r.auc_event + .0045, f"{r.bits:.0f} bits\n{r.size_mb:.1f} MB", ha="center", fontsize=16, fontweight="bold" if r.bits == 8 else "normal", linespacing=1.2); ax.text(r.size_mb, r.auc_event - .0065, f"{r.auc_event:.3f}", ha="center", fontsize=16, color=G1)
    b = S[(S.model == "classic_hgb") & (S.labels == "all")].auc.mean(); ref(ax, b, f"gradient boosting {b:.3f}")
    ax.set_xscale("log"); ax.invert_xaxis(); ax.minorticks_off(); ax.set_xticks([10, 5, 2, 1], ["10 MB", "5 MB", "2 MB", "1 MB"]); ax.set_ylim(.905, .965); ax.set_xlim(15, 1.05); ax.yaxis.grid(True); ax.set_ylabel("Event-level ROC-AUC"); ax.set_xlabel("Size of the model  (smaller →)")
    save(f, "36_size_and_quality")


def f37():
    e = events(); n = e.groupby("year").size(); m = {y: sum(1 for _ in open(os.path.join(C.DATA, f"asia_{y}", "dataset", "metadata.csv"), encoding="utf-8")) - 1 for y in range(2019, 2024)}
    f = plt.figure(figsize=(12.8, 7.2)); f.text(.045, .945, "Train on the past, test on the future", fontsize=25, fontweight="bold", va="top"); f.text(.045, .883, "Every event is in exactly one part, with all its recordings. The model never learns from 2022 or 2023.", fontsize=15, color=G1, va="top")
    ax = f.add_axes([.045, .06, .91, .72]); ax.set_xlim(0, 60); ax.set_ylim(0, 10); ax.axis("off")
    for a, b, c, t, tc in ((0, 36, INK, "Training", "white"), (36, 48, AMBER, "Validation", INK), (48, 60, BLUE, "Test", "white")):
        ax.add_patch(plt.Rectangle((a + .1, 6.2), b - a - .2, 2.4, color=c)); ax.text((a + b) / 2, 7.4, t, ha="center", va="center", fontsize=24, fontweight="bold", color=tc)
        ys = range(2019 + a // 12, 2019 + b // 12); ax.text(a + .3, 4.9, f"{sum(n[y] for y in ys):,} events", fontsize=20, fontweight="bold", va="top"); ax.text(a + .3, 4.05, f"{sum(m[y] for y in ys):,} recordings", fontsize=15, color=G1, va="top")
    for y in range(5):
        ax.text(12 * y + 6, 9.0, str(2019 + y), ha="center", fontsize=17, color=G1); y and y < 3 and ax.plot([12 * y] * 2, [6.2, 8.6], color=G1, lw=1)
    for x in (48.1, 58.9):
        ax.add_patch(plt.Rectangle((x, 6.2), 1, 2.4, facecolor="none", edgecolor="white", hatch="////", lw=0))
    for x, t in ((.3, "The networks learn from\nthese recordings."), (36.3, "Decides when to stop,\nwhich model is best\nand the threshold."), (48.3, "The final score.\nStriped: January and\nDecember, with missing\nblast labels.")):
        ax.text(x, 3.0, t, fontsize=15.5, va="top", linespacing=1.4)
    save(f, "37_split")


def f38():
    from data_figs import recs
    from scipy.signal import stft
    f = plt.figure(figsize=(12.8, 7.2)); f.text(.045, .945, "The idea in three verbs", fontsize=25, fontweight="bold", va="top"); f.text(.045, .883, "Two networks look at the same recording in different ways, and their answers are averaged.", fontsize=15, color=G1, va="top")
    ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1280); ax.set_ylim(0, 720); ax.axis("off"); r, X = recs([("636849945", "KKAR")]); z = X[0, 0, 250:4250]
    for x, c, n, v, t in ((58, AMBER, "Waveform CNN", "sees the shape", "Like reading handwriting:\nwhen does the shaking start,\nhow does it grow and fade?"), (463, GREEN, "Spectrogram CNN", "hears the pitch", "Like listening to music:\nis it a low rumble\nor a sharp crack?"), (868, BLUE, "Average", "decides", "Like asking two experts:\nwhen both agree,\nwe can be sure.")):
        ax.add_patch(plt.Rectangle((x, 560), 354, 9, color=c)); ax.text(x, 528, n, fontsize=17, color=G1, va="center"); ax.text(x, 489, v, fontsize=29, fontweight="bold", va="center"); ax.text(x, 196, t, fontsize=17, va="top", linespacing=1.45)
    a = f.add_axes([58 / 1280, .32, 354 / 1280, .27]); a.plot(z, color=INK, lw=.6); a.axis("off")
    b = f.add_axes([463 / 1280, .32, 354 / 1280, .27]); _, _, Z = stft(z, 50, nperseg=128, noverlap=96); s = np.log(np.abs(Z) + 1e-5)[3:52]; b.imshow(s, origin="lower", aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list("q", ["white", G3, INK]), vmin=np.percentile(s, 10)); b.axis("off")
    t = traces(); q = t[(t.event_id == "636849945") & (t.station_code == "KKAR")].iloc[0]; print("example", q.wave, q.spec, q.p)
    for y, l, p, c in ((400, "Shape", q.wave, AMBER), (340, "Pitch", q.spec, GREEN), (268, "Blast", q.p, BLUE)):
        ax.add_patch(plt.Rectangle((940, y - 14), 200, 28, color=SOFT)); ax.add_patch(plt.Rectangle((940, y - 14), 200 * p, 28, color=c)); ax.text(930, y, l, ha="right", va="center", fontsize=16, fontweight="bold" if c == BLUE else "normal"); ax.text(1152, y, f"{p:.0%}", va="center", fontsize=20, fontweight="bold" if c == BLUE else "normal")
    ax.plot([868, 1222], [306, 306], color=G2, lw=1); f.text(.045, .022, "Example: a mine blast of 12 October 2023 at station KKAR, 94 km away. An event gets the average over all its stations.", fontsize=11, color=G1)
    save(f, "38_simple_idea")


if __name__ == "__main__":
    for k in ([int(a) for a in sys.argv[1:]] or range(35, 39)):
        try:
            globals()[f"f{k}"]()
        except Exception:
            traceback.print_exc()
