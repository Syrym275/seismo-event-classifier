"""Figures about robustness and what is inside the models: python figures/model_figs.py [numbers]"""
import traceback

import matplotlib.patheffects as pe
from sklearn.metrics import roc_auc_score

from data_figs import recs
from style import *

S = scores()


def sc(model, labels="months", region=""):
    return S[(S.model == model) & (S.labels == labels) & (S.region == region)].auc.values


def f19():
    f, ax = fig("The model loses much of its skill in a region it has never seen", "Event-level ROC-AUC inside each region. Small dots are single training runs, large dots their mean.",
                CLN + ". Waveform CNN. Both versions were trained on the same number of events.", left=.25, right=.93, top=.76)
    L = [("Kyrgyzstan", "kg"), ("Tajikistan", "tj"), ("Kazakhstan", "kz"), ("Northern Xinjiang", "xj")]
    for i, (n, r) in enumerate(L):
        y = 3 - i; a, b = sc(f"scratch_ctl-{r}", region=r), sc(f"scratch_no-{r}", region=r)
        q = S[(S.model == f"scratch_no-{r}") & (S.labels == "months") & (S.region == r)].iloc[0]
        ax.annotate("", (b.mean() + .012, y), (a.mean() - .012, y), arrowprops=dict(arrowstyle="-|>", color=G2, lw=3, mutation_scale=22))
        for v, c in ((a, INK), (b, BLUE)):
            ax.scatter(v, [y - .17] * len(v), s=34, color=c, alpha=.55, lw=0); ax.plot(v.mean(), y, "o", ms=17, color=c, mec="white", mew=2, zorder=4)
        ax.text(a.mean() + .014, y, f"{a.mean():.2f}", va="center", fontsize=20); ax.text(b.mean() - .014, y, f"{b.mean():.2f}", va="center", ha="right", fontsize=22, fontweight="bold").set_path_effects([pe.withStroke(linewidth=5, foreground="white")])
        ax.text(-.02, y, n, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=19, fontweight="bold"); ax.text(-.02, y - .24, f"{q.n:,} events, {q.n_expl:,} blasts", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=13, color=G1)
    ref(ax, .5, "guessing", "x"); ax.set_yticks([]); ax.set_ylim(-.5, 3.5); ax.set_xlim(.29, 1); ax.xaxis.grid(True); ax.spines["left"].set_visible(False); ax.set_xticks([.3, .4, .5, .6, .7, .8, .9, 1])
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=13, color=c) for c in (INK, BLUE)], labels=["Region included in training", "Region never seen"], loc="lower left", bbox_to_anchor=(.18, 1.02), ncol=2, fontsize=15, handletextpad=.3)
    save(f, "19_unseen_region")


def f20():
    f, ax = fig("US data helps only when local labels are scarce", "Event-level ROC-AUC when the network learns from a part of the Central Asia training events. Bars: spread of 3 training runs.",
                CAT + ". With the 3 runs averaged first, the gain at 5% is +0.013 (95% interval +0.007 to +0.018). From 10% on, the interval includes zero.", left=.08, right=.78)
    d = pd.read_csv(os.path.join(R1, "analysis", "2_learning_curves_auc.csv")).query("level == 'event'"); x = np.arange(5)
    for k, n, c, lw, dx, dy in (("ft_SSL", "Self-supervised first", G2, 2.5, .03, -.004), ("scratch", "Central Asia only", INK, 3, 0, .0045), ("ft_C", "US data first", BLUE, 3.5, -.03, 0.0)):
        ax.errorbar(x + dx, d[k + "_mean"], d[k + "_std"], color=c, lw=lw, marker="o", ms=11, mec="white", mew=1.5, capsize=0, elinewidth=1.6)
        ax.text(4.12, d[k + "_mean"].iloc[-1] + dy, n, va="center", fontsize=17, fontweight="bold" if c == BLUE else "normal")
        ax.plot([], [], color=c, lw=lw, marker="o", label=n)
    ax.annotate("+0.02", (-.03, .8855), xytext=(-.12, .899), fontsize=22, fontweight="bold")
    ax.set_xticks(x, ["5%", "10%", "25%", "50%", "100%"], fontsize=16); ax.set_xlabel("Share of Central Asia training events used"); ax.set_ylim(.85, .945); ax.yaxis.grid(True); ax.set_xlim(-.2, 4.08); ax.legend(loc="lower right", fontsize=14)
    save(f, "20_learning_curve")


def f21():
    d = pd.read_csv(os.path.join(R3, "analysis", "8_finetune_modes.csv"))
    L = [("Standard: all layers", "ft_C"), ("10x smaller learning rate", "ft_C_lowlr"), ("Early layers learn slower", "ft_C_layerwise"), ("Early layers frozen", "ft_C_freeze"), ("Only the last layer trained", "ft_C_head")]
    f, ax = fig("Standard fine-tuning was already the best choice", "Change in event-level ROC-AUC against training on Central Asia alone. Bars: 95% interval. Right of zero = US data helps.",
                CAT + ". Intervals from 1,000 resamples of the test events. Dot: middle of the interval. The last row is far off the chart.", 1, 3, sharey=True, left=.25, right=.98, top=.74, gridspec_kw={"wspace": .08})
    for a, (s, t) in zip(ax, ((.05, "5% of the training events"), (.1, "10%"), (1, "100%"))):
        for i, (n, k) in enumerate(L):
            q = d[(d.train_share == s) & (d.model == k)].iloc[0]; lo, hi = q.vs_scratch_ci_low, q.vs_scratch_ci_high; y = 4 - i
            if hi < -.03:
                a.annotate("", (-.0285, y), (-.015, y), arrowprops=dict(arrowstyle="-|>", color=G1, lw=2.5, mutation_scale=18)); a.text(-.013, y, f"{(lo + hi) / 2:+.2f}", va="center", fontsize=16); continue
            c = BLUE if lo > 0 else (INK if hi < 0 else G2); a.plot([lo, hi], [y, y], color=c, lw=5, solid_capstyle="round"); a.plot((lo + hi) / 2, y, "o", ms=13, color=c, mec="white", mew=2)
        a.axvline(0, color=G1, lw=1.5, ls=(0, (6, 4))); a.set_xlim(-.03, .024); a.set_ylim(-.6, 4.5); a.set_xticks([-.02, 0, .02], ["−0.02", "0", "+0.02"]); a.xaxis.grid(True); a.spines["left"].set_visible(False); a.set_title(t, fontsize=17, fontweight="bold", color=INK, loc="left")
    ax[0].set_yticks([4, 3, 2, 1, 0], [n for n, _ in L], fontsize=16, color=INK)
    f.legend(handles=[plt.Line2D([], [], marker="o", lw=5, ms=11, color=c) for c in (BLUE, G2, INK)], labels=["helps", "no clear difference", "hurts"], loc="upper left", bbox_to_anchor=(.24, .85), ncol=3, fontsize=14)
    save(f, "21_finetuning")


def f22():
    t = traces().merge(events()[["event_id", "month", "year"]], on="event_id"); t = t[~t.month.isin([1, 12])]; h = pred("classic"); hh = h.set_index(["event_id", "station_code"]).p_hgb
    t["hgb"] = hh.loc[list(zip(t.event_id, t.station_code))].values
    b = pd.cut(t.path_ep_distance_km, C.DIST_BANDS)
    f, ax = fig("The networks help most where physics features struggle: 100-200 km", "ROC-AUC for single recordings, by distance to the station", CLN, left=.08, right=.78)
    lab = ["0-50", "50-100", "100-150", "150-200", "200-300"]; out = {}
    for k, n, c, lw in (("hgb", "Gradient boosting", G1, 3), ("wave", "Waveform CNN", AMBER, 3), ("p", "Combined CNNs", BLUE, 3.6)):
        v = [roc_auc_score(q.label, q[k]) for _, q in t.groupby(b, observed=True)]; out[k] = v; ax.plot(range(5), v, color=c, lw=lw, marker="o", ms=12, mec="white", mew=2); ax.text(4.12, v[-1] + (.003 if c == BLUE else -.002 if c == AMBER else 0), n, va="center", fontsize=17, fontweight="bold" if c == BLUE else "normal", linespacing=1.0)
    print(pd.DataFrame(out, lab).round(3).T.to_string()); n = t.groupby(b, observed=True).size().values
    ax.set_xticks(range(5), [f"{l} km\n{c:,} rec." for l, c in zip(lab, n)], fontsize=15); ax.yaxis.grid(True); ax.set_xlim(-.2, 4.05); ax.set_ylim(.82, 1)
    save(f, "22_by_distance")


def f23():
    e = test_events(); e = e[~e.bad]; t = traces(); m = pd.read_csv(os.path.join(C.DATA, "asia_2023", "dataset", "metadata.csv"), usecols=["event_id", "station_code", "trace_snr_db"], dtype={"event_id": str})
    m["snr"] = m.trace_snr_db.str.split("|", expand=True).astype(float).mean(axis=1); g = m.groupby("event_id").snr.agg(["max", "size"]); e = e.join(g, on="event_id")
    P = [("Best signal-to-noise ratio, dB", pd.cut(e["max"], [-50, 0, 5, 10, 20, 99], labels=["<0", "0-5", "5-10", "10-20", ">20"])), ("Magnitude", pd.cut(e.preferred_source_magnitude, [0, 2, 2.5, 3, 3.5, 9], labels=["<2", "2-2.5", "2.5-3", "3-3.5", ">3.5"])), ("Stations that recorded it", e["size"].clip(upper=3))]
    f, ax = fig("Very small events are the hardest", "Event-level ROC-AUC of the combined model for different kinds of events. Bars: 95% interval. Numbers: events in the group.", CLN, 1, 3, sharey=True, left=.07, right=.98, top=.76, bottom=.17, gridspec_kw={"wspace": .08})
    for a, (n, b) in zip(ax, P):
        for i, (k, q) in enumerate(e.groupby(b, observed=True)):
            v = roc_auc_score(q.label, q.p); lo, hi = boot(q.label, q.p, 300); a.plot([i, i], [lo, hi], color=BLUE, lw=5, alpha=.35, solid_capstyle="round"); a.plot(i, v, "o", ms=14, color=BLUE, mec="white", mew=2); a.text(i, .803, f"{len(q):,}", ha="center", fontsize=13, color=G1); print(n, k, len(q), round(v, 3), round(lo, 3), round(hi, 3), "blasts", q.label.sum())
        ks = [str(k) for k in sorted(b.dropna().unique())] if b.dtype.name != "category" else list(b.cat.categories); a.set_xticks(range(len(ks)), ks, fontsize=15); a.set_title(n, loc="left", fontsize=17, fontweight="bold", color=INK); a.yaxis.grid(True); a.spines["left"].set_visible(False); a.set_xlim(-.6, len(ks) - .4)
    ax[0].set_ylim(.795, 1.003)
    save(f, "23_hard_cases")


def f24():
    e = test_events(); w = (e.p >= THR) != e.label; f, ax = fig("", "All 5,395 events of the test year", "2023 test year. A probable label error is labeled “earthquake”, but lies near a mine and happened in working hours.", left=.40, right=.99, top=.985, bottom=.055)
    f.texts[0].set_text("Many “errors” sit\non mines, where\nthe labels are\nsuspicious"); f.texts[1].set_position((.045, .70)); sus = w & e.suspicious
    for q, c, s, z in ((~w, G3, 7, 1), (w & ~sus, INK, 26, 3), (sus, BLUE, 34, 4)):
        ax.scatter(e.source_longitude_deg[q], e.source_latitude_deg[q], s=s, color=c, lw=.6 if z > 1 else 0, ec="white", zorder=z)
    for n, a, b in (("Almaty", 76.95, 43.24), ("Bishkek", 74.59, 42.87), ("Astana", 71.43, 51.13), ("Ekibastuz", 75.32, 51.72), ("Dushanbe", 68.79, 38.56)):
        ax.text(a, b, n, fontsize=14, fontweight="bold", zorder=6, ha="center", va="center").set_path_effects([pe.withStroke(linewidth=4, foreground="white")])
    ax.set_xlim(66, 86.4); ax.set_ylim(36.8, 53.6); ax.set_aspect(1 / np.cos(np.radians(45.3))); ax.axis("off")
    for y, c, n, t in ((.60, G3, (~w).sum(), "correct"), (.44, BLUE, sus.sum(), "wrong, but the label is suspicious"), (.28, INK, (w & ~sus).sum(), "wrong")):
        f.patches.append(plt.Rectangle((.045, y - .115), .008, .115, color=c, transform=f.transFigure)); f.text(.068, y, f"{n:,}", fontsize=34, fontweight="bold", va="top"); f.text(.068, y - .072, t, fontsize=16, color=G1, va="top")
    save(f, "24_error_map")


def f25():
    z = np.load(os.path.join(CACHE, "shap.npz"), allow_pickle=True); v, x, cols = z["v"], z["x"], [str(c) for c in z["cols"]]
    N = {"PS": "P wave against S wave", "SN": "S wave against noise", "PN": "P wave against noise", "CS": "Coda against S wave", "HV": "Sideways against vertical", "spec": "Share of the band"}
    def nm(c):
        p = c.split("_"); b = p[-1].replace("Hz", " Hz"); return f"{N[p[0]]}{' in the ' + p[1] + ' wave' if p[0] in ('HV', 'spec') else ''}, {b}"
    o = np.argsort(-np.abs(v).mean(0))[:10]; rng = np.random.default_rng(0); cm = matplotlib.colors.LinearSegmentedColormap.from_list("v", ["#d9dade", BLUE])
    f, ax = fig("What drives gradient boosting", "Each dot is one recording. Right = pushes the answer towards a blast. Dark = the feature has a high value.", "SHAP values for 1,500 recordings of the 2023 test year, 10 most important of 36 features", left=.40, right=.96)
    for i, k in enumerate(o):
        r = pd.Series(x[:, k]).rank(pct=True).values; s = v[:, k]; h, b = np.histogram(s, 60); d = h[np.clip(np.digitize(s, b) - 1, 0, 59)] / h.max(); ax.scatter(s, 9 - i + rng.uniform(-.38, .38, len(s)) * d, c=r, cmap=cm, s=9, lw=0, rasterized=True)
    ax.axvline(0, color=G1, lw=1.2); ax.set_yticks(range(9, -1, -1), [nm(cols[k]) for k in o], fontsize=15, color=INK); ax.set_xlim(-2, 2.9); ax.spines["left"].set_visible(False); ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xlabel("← earthquake          effect on the score          blast →", x=.408)
    save(f, "25_feature_effects")


def f26():
    from train_cnn import REGIONS
    t = pd.read_csv(os.path.join(CACHE, "tsne.csv")); reg = t.source_region.map({x: k for k, v in REGIONS.items() for x in v})
    f = plt.figure(figsize=(12.8, 7.2)); f.text(.045, .945, "The network separates the classes, but it also learned the place", fontsize=25, fontweight="bold", va="top")
    f.text(.045, .883, "Each dot is a recording, placed by the 512 features inside the waveform CNN. Close dots look alike to the network.", fontsize=15, color=G1, va="top")
    f.text(.045, .022, "t-SNE map of 4,000 recordings from 2023. Only neighborhoods matter, not the axes. From these features, a simple classifier names the region\nwith 78% balanced accuracy (guessing: 25%), and still 73% when it sees only earthquakes.", fontsize=11, color=G1)
    a = f.add_axes([.045, .09, .49, .67]); [a.scatter(t.x[t.label == l], t.y[t.label == l], s=9, color=c, lw=0, alpha=.6, rasterized=True) for l, c in ((0, INK), (1, RED))]; a.axis("off"); a.set_title("By class", loc="left", fontsize=18, fontweight="bold")
    a.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=10, color=c) for c in (RED, INK)], labels=["Blast", "Earthquake"], loc="lower left", fontsize=15, handletextpad=.2)
    for i, (k, n) in enumerate((("kz", "Kazakhstan"), ("kg", "Kyrgyzstan"), ("xj", "Northern Xinjiang"), ("tj", "Tajikistan"))):
        b = f.add_axes([.57 + .205 * (i % 2), .43 - .37 * (i // 2), .195, .30]); q = reg == k; b.scatter(t.x[~q], t.y[~q], s=3, color=G3, lw=0, rasterized=True); b.scatter(t.x[q], t.y[q], s=5, color=BLUE, lw=0, rasterized=True); b.axis("off"); b.set_title(n, loc="left", fontsize=15, fontweight="bold", pad=1)
    f.text(.57, .775, "By region", fontsize=18, fontweight="bold", va="bottom")
    save(f, "26_feature_map")


def f27():
    d = pd.read_csv(os.path.join(CACHE, "occlusion.csv")); base = d[d.test == "none"].iloc[0]
    f, ax = fig("The two networks rely on different parts of the signal", "Drop in ROC-AUC when we hide one part of the recording. Longer bar = the network needs this part more.",
                "1,600 recordings of the 2023 test year. The networks never saw hidden parts in training, so read the order, not the exact size.", 1, 2, left=.17, right=.96, top=.71, gridspec_kw={"wspace": .42})
    T = {"noise": "Before the event", "p": "First wave (P)", "s": "Second wave (S)", "coda": "Fading tail", "1-2": "1-2 Hz", "2-4": "2-4 Hz", "4-8": "4-8 Hz", "8-20": "8-20 Hz"}
    for a, t, n in ((ax[0], "hide_time", "Hide a moment"), (ax[1], "hide_band", "Hide a frequency band")):
        q = d[d.test == t].reset_index(drop=True)
        for i, r in q.iterrows():
            for k, c, o in (("wave", AMBER, .19), ("spec", GREEN, -.19)):
                v = base[k] - r[k]; a.barh(3 - i + o, v, .33, color=c); a.text(v + .005, 3 - i + o, f"{v:.2f}", va="center", fontsize=14)
        a.set_yticks([3, 2, 1, 0], [T[p] for p in q.part], fontsize=17, color=INK); a.set_xlim(0, .36); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.set_title(n, loc="left", fontsize=18, fontweight="bold", color=INK)
    f.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (AMBER, GREEN)], labels=["Waveform CNN", "Spectrogram CNN"], loc="upper left", bbox_to_anchor=(.155, .855), ncol=2, fontsize=15)
    save(f, "27_what_networks_need")


def f28():
    f, ax = fig("We stop when the score on new data stops improving", "The error on training data keeps falling, which alone would mean memorizing. We keep the version at the dot.", "3 training runs of each network from scratch. Validation: 2022 recordings.", 1, 2, top=.77, gridspec_kw={"wspace": .22}, right=.97)
    for k, n, c, r in (("scratch", "Waveform CNN", AMBER, R1), ("spec_scratch", "Spectrogram CNN", GREEN, R3)):
        for i, s in enumerate(("", "_s1", "_s2")):
            h = pd.read_csv(os.path.join(r, k + s, "history.csv")); b = h.val_auc.idxmax(); lw = 3 if not i else 1.3; al = 1 if not i else .45
            ax[0].plot(h.epoch, h.train_loss, color=c, lw=lw, alpha=al, label=n if not i else None); ax[1].plot(h.epoch, h.val_auc, color=c, lw=lw, alpha=al)
            ax[1].plot(h.epoch[b], h.val_auc[b], "o", ms=13 if not i else 8, color=c, mec="white", mew=1.8, zorder=5, alpha=1 if not i else .6)
    for a, t in ((ax[0], "Error on training data (loss)"), (ax[1], "ROC-AUC on 2022 recordings")):
        a.set_title(t, loc="left", fontsize=17, fontweight="bold", color=INK); a.set_xlabel("Passes over the training data (epochs)"); a.yaxis.grid(True)
    ax[1].set_ylim(.85, .98); ax[0].set_ylim(0, None); ax[0].legend(loc="upper right", fontsize=15)
    save(f, "28_training")


def f29():
    f = plt.figure(figsize=(12.8, 7.2)); f.text(.045, .945, "How the combined model is built", fontsize=25, fontweight="bold", va="top"); f.text(.045, .883, "Block height = length of the signal or picture, block width = number of learned patterns. The signal shrinks, the patterns multiply.", fontsize=15, color=G1, va="top")
    ax = f.add_axes([0, 0, 1, .86]); ax.set_xlim(0, 1280); ax.set_ylim(0, 619); ax.axis("off")
    r, X = recs([("636849945", "KKAR")]); z = X[0, 0, 250:4250]
    from scipy.signal import stft
    def arrow(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, mutation_scale=18))
    def net(yc, c, blocks, head, par, gap=30):
        x = 330
        for h, w, t in blocks:
            ax.add_patch(plt.Rectangle((x, yc - h / 2), w, h, color=c)); ax.text(x + w / 2, yc - h / 2 - 9, t, ha="center", va="top", fontsize=11.5, color=G1, linespacing=1.15); x += w + gap
        arrow(x - 16, yc, x + 18, yc); ax.text(x + 28, yc + 16, head, fontsize=14, va="center", linespacing=1.3); ax.text(x + 28, yc - 34, par, fontsize=12.5, color=G1, va="center"); return x
    a = f.add_axes([.045, .60, .16, .15]); a.plot(z, color=RED, lw=.5); a.axis("off"); ax.text(58, 555, "Waveform", fontsize=17, fontweight="bold"); ax.text(58, 414, "3 directions × 4,000 values", fontsize=13, color=G1)
    b = f.add_axes([.045, .20, .16, .17]); fr, ts, Z = stft(z, 50, nperseg=128, noverlap=96); s = np.log(np.abs(Z) + 1e-5)[3:52]; b.imshow(s, origin="lower", aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list("q", ["white", YEL, RED, "#4a0805"]), vmin=np.percentile(s, 5)); b.axis("off"); ax.text(58, 279, "Spectrogram", fontsize=17, fontweight="bold"); ax.text(58, 124, "3 directions × 49 × 126 values", fontsize=13, color=G1)
    ax.text(330, 578, "Waveform CNN: 6 residual blocks", fontsize=17, fontweight="bold"); ax.text(330, 279, "Spectrogram CNN: 4 residual blocks", fontsize=17, fontweight="bold")
    arrow(275, 465, 316, 465); arrow(275, 188, 316, 188); arrow(160, 400, 160, 302)
    H = [2000, 1000, 500, 250, 125, 62, 31]; W = [32, 32, 64, 96, 128, 192, 256]
    net(465, AMBER, [(26 + 150 * (h / 2000) ** .5, 6 + w / 9, f"{w}\n×{h}") for h, w in zip(H, W)], "average and maximum\nover time, 512 numbers", "1.7 million parameters")
    net(188, GREEN, [(26 + 110 * (h / 49) ** .7, 8 + w / 7, t) for h, w, t in ((49, 32, "32\n×49×126"), (24, 32, "32\n×24×63"), (12, 64, "64\n×12×31"), (6, 128, "128\n×6×15"), (3, 224, "224\n×3×7"))], "average and maximum over\ntime, keeps the frequency,\n1,344 numbers", "1 million parameters", 46)
    ax.add_patch(plt.Rectangle((1040, 266), 190, 120, color=BLUE)); ax.text(1135, 340, "Average", ha="center", fontsize=21, fontweight="bold", va="center", color="white"); ax.text(1135, 302, "probability\nof a blast", ha="center", fontsize=14, va="center", linespacing=1.2, color="white"); arrow(930, 440, 1034, 362); arrow(930, 212, 1034, 290)
    f.text(.045, .022, "Both networks are trained separately. An event gets the average over its stations.", fontsize=11, color=G1); save(f, "29_network_architecture")


def f30():
    G = [("P/S rule, regression, boosting", ["classic_logreg", "classic_hgb"], None), ("CNN from scratch", r"scratch(_lowlr)?", 0), ("Trained on US data only", r"(spec_)?pre_[A-E]", 0), ("US data, then fine-tuning", r"ft_[A-E](_\w+)?", 0), ("Self-supervised, then fine-tuning", r"ft_SSL", 0),
         ("Only 5-50% of the training data", r".*_f0\.\d+", 0), ("Fewer earthquakes in training", r".*eqkeep.*", 0), ("Spectrogram CNN", r"spec_(scratch|ft_C)", 0), ("Two networks combined", r"combined_.*", 0), ("Region included, same size", r".*_ctl-..", 1), ("Region never seen", r".*_no-..", 1)]
    q = S[(S.labels == "all") & ~S.model.str.endswith("_full")]; f, ax = fig("Every experiment at a glance", "", CAT + ". Region tests are scored inside the region.", left=.29, right=.96, top=.80, bottom=.10); rng = np.random.default_rng(1); tot = 0
    for i, (n, p, r) in enumerate(G):
        s = q[q.model.isin(p)] if isinstance(p, list) else q[q.model.str.fullmatch(p) & ((q.region != "") == bool(r)) & (True if "0\\." in p else ~q.model.str.contains(r"_f0\."))]
        v = list(s.auc); v += [.671] if i == 0 else []; tot += 0 if "combined" in n else len(v); y = len(G) - 1 - i; c = BLUE if "combined" in n else G1
        ax.scatter(v, y + rng.uniform(-.24, .24, len(v)), s=62, color=c, alpha=.6, ec="white", lw=.8); ax.plot([np.median(v)] * 2, [y - .33, y + .33], color=INK, lw=2.5)
    print("runs shown", tot); f.texts[1].set_text(f"Each dot is one trained model, {tot} in total, plus 6 combinations. Event-level ROC-AUC, black line = median of the group.")
    ref(ax, .5, "guessing", "x"); ax.set_yticks(range(len(G) - 1, -1, -1), [g[0] for g in G], fontsize=15, color=INK); ax.xaxis.grid(True); ax.spines["left"].set_visible(False); ax.set_xlim(.30, 1)
    save(f, "30_all_experiments")


def f31():
    e = test_events(); t = traces(); q = e[~e.suspicious & ~e.bad]
    m = pd.read_csv(os.path.join(C.DATA, "asia_2023", "dataset", "metadata.csv"), usecols=["event_id", "station_code", "trace_snr_db"], dtype={"event_id": str}); m["snr"] = m.trace_snr_db.str.split("|", expand=True).astype(float).mean(axis=1)
    t = t.merge(m[["event_id", "station_code", "snr"]], on=["event_id", "station_code"]); t = t[t.event_id.isin(q.event_id) & t.path_ep_distance_km.between(60, 200) & (t.snr > 8)]
    P = [t[(t.label == 0)].nsmallest(40, "p").iloc[3], t[(t.label == 0) & ~t.event_id.isin(e.event_id[e.near_mine])].nlargest(1, "p").iloc[0], t[t.source_type == "mining explosion"].nsmallest(1, "p").iloc[0], t[t.source_type == "mining explosion"].nlargest(40, "p").iloc[3]]
    _, X = recs([(p.event_id, p.station_code) for p in P]); s = np.arange(4500) / 50 - 15
    f, ax = fig("What right and wrong answers look like", "Real recordings from the 2023 test year with clear signals. The two mistakes are the most confident ones in their group.", "Vertical direction. Mistakes were picked among events without suspicious labels.", 2, 2, top=.76, bottom=.15, left=.16, right=.97, sharex=True, gridspec_kw={"hspace": .42, "wspace": .10})
    for a, p, x in zip(ax.ravel(), P, X):
        a.plot(s, x[0] / np.abs(x[0]).max(), color=RED if p.label else INK, lw=.6); a.set_ylim(-1.05, 1.05); a.set_yticks([]); a.spines["left"].set_visible(False); ok = (p.p >= THR) == p.label
        a.set_title(f"{'Correct' if ok else 'Wrong'}: {p.p:.0%} blast   ({p.path_ep_distance_km:.0f} km, station {p.station_code})", loc="left", fontsize=15.5, fontweight="bold", color=INK); print(p.event_id, p.station_code, p.label, round(p.p, 3), p.source_region, p.preferred_source_magnitude)
    for i, l in enumerate(("Earthquake\nin the catalog", "Blast\nin the catalog")):
        f.text(.145, .635 - .345 * i, l, fontsize=18, fontweight="bold", ha="right", va="center")
    f.text(.16, .80, "Model says earthquake" if 0 else "", fontsize=16); ax[1, 0].set_xlabel("Seconds after the first wave"); ax[1, 1].set_xlabel("Seconds after the first wave")
    save(f, "31_right_and_wrong")


if __name__ == "__main__":
    g = globals()
    for i in ([int(a) for a in sys.argv[1:]] or range(19, 32)):
        try:
            g[f"f{i:02d}"]()
        except Exception:
            traceback.print_exc()
