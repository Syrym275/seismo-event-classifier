"""Figures about the results: python figures/result_figs.py [numbers]"""
import traceback

from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)

from style import *

S = scores()
T, V = test_events(), val_events()
N = T[~T.bad]


def m(model, labels="all", region="", col="auc"):
    q = S[(S.model == model) & (S.labels == labels) & (S.region == region)][col]
    return q.mean(), q.min(), q.max(), len(q)


def rule():
    F = pd.read_csv(os.path.join(R1, "classic", "features.csv.gz"), usecols=["event_id", "split", "label", "PS_Z_4-8Hz"], dtype={"event_id": str})
    return F[F.split == "test"].groupby("event_id").agg(label=("label", "first"), p=("PS_Z_4-8Hz", "mean")).reset_index()


def f08():
    r = rule(); bad = set(T.event_id[T.bad]); rc = r[~r.event_id.isin(bad)]
    L = [("Waveform + spectrogram CNN", "combined_scratch"), ("Waveform CNN", "scratch"), ("Waveform CNN, US pretraining", "ft_C"),
         ("Spectrogram CNN", "spec_scratch"), ("Waveform CNN, self-supervised", "ft_SSL"), ("Gradient boosting, 36 features", "classic_hgb"),
         ("Logistic regression, 36 features", "classic_logreg"), ("CNN trained on US data only", "pre_C"), ("P/S rule, 1 feature", None)]
    f, ax = fig("Combining two networks gives the best result", "Event-level ROC-AUC on the 2023 test year. 0.5 is guessing, 1 is perfect.",
                "Mean of 3 training runs for the networks, 1 run for the other models. Problem months: January and December, when the catalog misses blast labels.", left=.33, top=.77)
    y = np.arange(len(L))[::-1]
    for i, (n, k) in zip(y, L):
        a = (roc_auc_score(r.label, r.p) if k is None else m(k)[0]); b = (roc_auc_score(rc.label, rc.p) if k is None else m(k, "months")[0])
        c = BLUE if k == "combined_scratch" else G1
        ax.plot([a, b], [i, i], color=c, lw=3, alpha=.35, solid_capstyle="butt"); ax.plot(a, i, "o", ms=13, color=c); ax.plot(b, i, "o", ms=11, mfc="white", mec=c, mew=2.5)
        ax.text(min(a, b) - .012, i, f"{a:.3f}", ha="right", va="center", fontsize=16, fontweight="bold" if i == y[0] else "normal")
    ax.set_yticks(y, [n for n, _ in L], fontsize=16, color=INK); ax.set_xlim(.5, 1); ax.xaxis.grid(True); ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(.5, 1.01, .1), [f"{v:.1f}" for v in np.arange(.5, 1.01, .1)])
    h = [plt.Line2D([], [], marker="o", ls="", ms=12, color=G1), plt.Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec=G1, mew=2.5)]
    ax.legend(h, ["Catalog labels as they are (number shown)", "Without the 2 problem months"], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, fontsize=14.5, handletextpad=.3)
    save(f, "08_model_comparison")


def f09():
    r = rule()
    L = [("P/S rule", 1 - roc_auc_score(r.label, r.p), "1 physics\nfeature"), ("Logistic\nregression", 1 - m("classic_logreg")[0], "36 features"),
         ("Gradient\nboosting", 1 - m("classic_hgb")[0], "36 features"), ("Waveform\nCNN", 1 - m("scratch")[0], "learns its own\nfeatures"), ("Combined\nCNNs", 1 - m("combined_scratch")[0], "adds the\nspectrogram")]
    f, ax = fig("Each step removes errors: from 33 to 6 mistakes per 100 pairs", "Take one random blast and one random earthquake. How often does the model rank them in the wrong order?", CAT + ", event level. Value = 100 × (1 − ROC-AUC)", left=.05)
    v = [100 * x[1] for x in L]
    ax.bar(range(5), v, .46, color=[G2] * 4 + [BLUE])
    for i, (n, _, t) in enumerate(L):
        ax.text(i, v[i] + .7, f"{v[i]:.1f}", ha="center", fontsize=26, fontweight="bold")
        ax.text(i, v[i] + 4.1, t, ha="center", fontsize=13.5, color=G1, va="bottom")
    ax.set_xticks(range(5), [x[0] for x in L], fontsize=17, color=INK); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(0, 42)
    save(f, "09_error_steps")


def f10():
    r, h = rule(), pred("classic")
    ev = {k: C.event_level(h, h[c]) for k, c in (("hgb", "p_hgb"), ("lr", "p_logreg"))}; tr = traces(); w = C.event_level(tr, tr.wave)
    L = [("P/S rule", r, G3, 2), ("Logistic regression", ev["lr"], G2, 2), ("Gradient boosting", ev["hgb"], G1, 2), ("Waveform CNN", w, AMBER, 2.4), ("Combined CNNs", T, BLUE, 3.2)]
    f, ax = fig("The combined model gives the best trade-off at our threshold", "Left: how many blasts are found against how many earthquakes are misread. Right: how many blast alarms are correct.",
                CAT + ", event level, first training run. Dot: threshold chosen on 2022. The dip at the far left of the right chart comes from blasts labeled as earthquakes.", 1, 2, top=.77, bottom=.15, gridspec_kw={"wspace": .22})
    for n, d, c, lw in L:
        a, b, _ = roc_curve(d.label, d.p); p, q, _ = precision_recall_curve(d.label, d.p)
        ax[0].plot(a, b, color=c, lw=lw, label=f"{n}  {roc_auc_score(d.label, d.p):.2f}"); ax[1].plot(q[:-1], p[:-1], color=c, lw=lw, label=f"{n}  {average_precision_score(d.label, d.p):.2f}")
    pr = T.p >= THR; tp = (pr & (T.label == 1)).sum(); fp = (pr & (T.label == 0)).sum(); P = T.label.sum()
    ax[0].plot(fp / (len(T) - P), tp / P, "o", ms=13, mfc=BLUE, mec="white", mew=2, zorder=5); ax[1].plot(tp / P, tp / (tp + fp), "o", ms=13, mfc=BLUE, mec="white", mew=2, zorder=5)
    ax[0].plot([0, 1], [0, 1], color=G1, lw=1.5, ls=(0, (6, 4))); ax[1].axhline(P / len(T), color=G1, lw=1.5, ls=(0, (6, 4)))
    ax[0].text(.60, .555, "guessing", color=G1, fontsize=13, rotation=43); ax[1].text(.99, P / len(T) - .05, "guessing 0.43", ha="right", color=G1, fontsize=13)
    for a, t, x, y in ((ax[0], "ROC curve, area under it", "Earthquakes called blasts", "Blasts found"), (ax[1], "Precision-recall, average precision", "Blasts found (recall)", "Correct blast alarms (precision)")):
        a.set_title(t, loc="left", fontsize=17, fontweight="bold", color=INK); a.set_xlabel(x); a.set_ylabel(y); a.grid(True); a.set_xlim(-.01, 1.01); a.set_ylim(0, 1.02)
        a.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"]); t = [0, .25, .5, .75, 1]; a.set_yticks(t, [f"{v:.0%}" for v in t]); a.legend(loc="lower right" if a is ax[0] else "lower left", fontsize=13.5, reverse=True)
    save(f, "10_roc_and_pr")


def f11():
    f, ax = fig("About 9 of 10 events are classified correctly", "Combined model, one decision per event, threshold 0.47 chosen on 2022", "2023 test year. Problem months: January and December, when the catalog misses blast labels.",
                1, 2, top=.68, bottom=.08, left=.17, right=.97, gridspec_kw={"wspace": .22})
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE])
    for a, d, t in ((ax[0], T, "Catalog labels as they are"), (ax[1], N, "Without the 2 problem months")):
        M = np.array([[((d.label == i) & ((d.p >= THR) == j)).sum() for j in (0, 1)] for i in (0, 1)]); q = M / M.sum(1, keepdims=True)
        for i in (0, 1):
            for j in (0, 1):
                a.add_patch(plt.Rectangle((j + .01, i + .01), .98, .98, color=cm(q[i, j] * .95))); c = "white" if q[i, j] > .5 else INK
                a.text(j + .5, i + .46, f"{q[i, j]:.0%}", ha="center", va="center", fontsize=40, fontweight="bold", color=c); a.text(j + .5, i + .74, f"{M[i, j]:,} events", ha="center", va="center", fontsize=15, color=c)
        a.set_xlim(0, 2); a.set_ylim(2, 0); a.set_xticks([.5, 1.5], ["Model: earthquake", "Model: blast"], fontsize=15, color=INK); a.xaxis.tick_top(); [s.set_visible(False) for s in a.spines.values()]
        a.set_yticks([.5, 1.5], ["Earthquake\nin the catalog", "Blast\nin the catalog"] if a is ax[0] else ["", ""], fontsize=16, color=INK)
        a.set_title(f"{t}\nbalanced accuracy {q.diagonal().mean():.1%}", fontsize=16, fontweight="bold", loc="left", color=INK, pad=12)
    save(f, "11_confusion_matrix")


def f12():
    f, ax = fig("Most events get a clear answer", "Probability of explosion from the combined model. Bars left of the line are called earthquakes, right of it blasts.", CLN, 2, 1, sharex=True, left=.21, gridspec_kw={"hspace": .22})
    b = np.linspace(0, 1, 41)
    for a, lab, n, c in ((ax[0], 1, "Real blasts", RED), (ax[1], 0, "Real\nearthquakes", INK)):
        x = N.p[N.label == lab]; h, _ = np.histogram(x, b); ok = (b[:-1] >= THR - .01) == bool(lab)
        a.bar(b[:-1] + .0125, h, .021, color=[c if o else matplotlib.colors.to_rgba(c, .3) for o in ok]); a.axvline(THR, color=BLUE, lw=3)
        a.set_yticks([0, 400, 800] if lab else [0, 400, 800]); a.set_ylim(0, 1050); a.yaxis.grid(True); a.spines["left"].set_visible(False)
        a.text(-.085, .5, n, transform=a.transAxes, ha="right", va="center", fontsize=18, fontweight="bold")
        w = ((x >= THR) == bool(lab)).mean(); a.text(.5 if lab else .5, 870, f"{w:.0%} correct", fontsize=18, fontweight="bold", ha="left") if lab else a.text(.44, 870, f"{w:.0%} correct", fontsize=18, fontweight="bold", ha="right")
    ax[1].set_xticks([0, .25, THR, .75, 1], ["0\nsurely earthquake", "0.25", "0.47\nthreshold", "0.75", "1\nsurely blast"], fontsize=14)
    save(f, "12_scores")


def f13():
    f, ax = fig("When the model says 98%, it is right about 97% of the time", "Predicted probability of a blast against the real share of blasts. On the diagonal, the probability means exactly what it says.",
                "Combined model, events grouped into 10 bins. Dot area = number of events.", left=.09, right=.62)
    ax.plot([0, 1], [0, 1], color=G1, lw=1.5, ls=(0, (6, 4)))
    for n, d, c, z in (("2023, catalog labels", T, G2, 2), ("2023, without the 2 problem months", N, BLUE, 3)):
        g = d.groupby(np.clip((d.p * 10).astype(int), 0, 9)).agg(n=("p", "size"), p=("p", "mean"), y=("label", "mean"))
        ax.plot(g.p, g.y, color=c, lw=2.5, zorder=z, label=n); ax.scatter(g.p, g.y, s=40 + g.n / 4, color=c, ec="white", lw=1.5, zorder=z + 1)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Real share of blasts"); ax.grid(True); ax.set_xlim(-.02, 1.05); ax.set_ylim(-.02, 1.05); ax.legend(loc="upper left", fontsize=14)
    for y, h, t in ((.70, "At the ends: reliable", "Below 10%: 1% are really blasts.\nAbove 90%: 97% are."), (.50, "In the middle: too cautious", "At 55% predicted, about 75%\nare really blasts."), (.30, "With the broken months", "The top group drops to 89%,\nbecause blasts are labeled\nas earthquakes there.")):
        f.text(.67, y, h, fontsize=18, fontweight="bold", va="top"); f.text(.67, y - .048, t, fontsize=15.5, color=G1, va="top", linespacing=1.35)
    save(f, "13_calibration")


def f14():
    E = pd.read_csv(os.path.join(R3, "analysis", "10_ensemble_threshold.csv")); E = E[E.model.str.contains("scratch")]
    L = [("Waveform + spectrogram CNN", "combined"), ("Spectrogram CNN", "spec_scratch"), ("Waveform CNN, US pretraining", "ft_C"), ("Waveform CNN", "scratch"), ("Waveform CNN, self-supervised", "ft_SSL"),
         ("Gradient boosting", "classic_hgb"), ("Logistic regression", "classic_logreg"), ("CNN, US data only", "pre_C_zeroshot"), ("P/S rule", "classic_rule_PS_Z_4-8Hz")]
    import glob
    M = pd.concat([pd.read_csv(q) for r in (R1, R3) for q in glob.glob(os.path.join(r, "*", "metrics.csv"))]).drop_duplicates(["exp", "data", "level", "subset"])
    M = M[(M.data == "asia_test") & (M.level == "event") & (M.subset == "all")].assign(model=lambda d: d.exp.str.replace(r"_s\d$", "", regex=True))
    cols = ["auc", "pr_auc", "bal_acc", "f1_expl", "recall_expl", "recall_eq"]
    A = np.array([[m("combined_scratch")[0], m("combined_scratch", col="ap")[0], E.test_bal_acc.mean(), E.test_f1_expl.mean(), E.test_recall_expl.mean(), E.test_recall_eq.mean()] if k == "combined" else M[M.model == k][cols].mean().values for _, k in L], float)
    print(pd.DataFrame(A, [n for n, _ in L], cols).round(3).to_string())
    f, ax = fig("All models on all metrics", "Event level. Darker = better. Bold = best in the column.", CAT + ". Mean of 3 training runs for networks. Thresholds were chosen on 2022. PR-AUC suffers most from the missing blast labels.", left=.31, right=.97, top=.74, bottom=.09)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#8fb3ee"])
    for i, r in enumerate(A):
        for j, v in enumerate(r):
            ax.add_patch(plt.Rectangle((j + .02, i + .04), .96, .92, color=cm(np.clip((v - .5) / .45, 0, 1)))); ax.text(j + .5, i + .52, f"{v:.3f}", ha="center", va="center", fontsize=17, fontweight="bold" if round(v, 3) == round(A[:, j].max(), 3) else "normal")
    ax.set_xlim(0, 6); ax.set_ylim(9, 0); ax.set_yticks(np.arange(9) + .5, [n for n, _ in L], fontsize=16, color=INK); ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks(np.arange(6) + .5, ["ROC-AUC", "PR-AUC", "Balanced\naccuracy", "F1\n(blasts)", "Blasts\nfound", "Earthquakes\nrecognized"], fontsize=14.5, color=INK)
    save(f, "14_metrics_table")


def f15():
    L = [("Combined CNNs", "combined_scratch", BLUE), ("Waveform CNN", "scratch", AMBER), ("Gradient boosting", "classic_hgb", G1)]
    f, ax = fig("The score drop in 2023 comes mostly from broken labels", "Event-level ROC-AUC. We first blamed time. Two months with missing blast labels explain most of it.", "Problem months found with a rule that uses no model output (near a mine + working hours). We noticed them through the model’s most confident errors.", left=.05, right=.72)
    vv = {}
    for k, r, c in ((k, r, c) for _, k, c in L for r in (R1,)):
        import glob
        if k == "combined_scratch":
            vv[k] = pd.read_csv(os.path.join(R3, "analysis", "10_ensemble_threshold.csv")).query("model.str.contains('scratch')").val_auc.mean()
        else:
            q = [pd.read_csv(p) for p in ([os.path.join(R1, "classic", "metrics.csv")] if k == "classic_hgb" else [os.path.join(R1, "scratch" + s, "metrics.csv") for s in ("", "_s1", "_s2")])]
            q = pd.concat(q); vv[k] = q[(q.data == "asia_val") & (q.level == "event") & (q.subset == "all") & (q.exp.str.contains("hgb") if k == "classic_hgb" else True)].auc.mean()
    print("val", vv)
    for n, k, c in L:
        y = [vv[k], m(k)[0], m(k, "months")[0]]
        ax.plot([0, 1, 2], y, color=c, lw=3.2, marker="o", ms=13, mec="white", mew=2)
        ax.text(2.07, y[2], f"{y[2]:.3f}  {n}", va="center", fontsize=17, fontweight="bold" if c == BLUE else "normal"); ax.text(-.05, y[0], f"{y[0]:.3f}", ha="right", va="center", fontsize=16); ax.text(1, y[1] + (.0055 if c == BLUE else -.0055), f"{y[1]:.3f}", ha="center", fontsize=16, va="center")
    ax.set_xlim(-.25, 2.02); ax.set_ylim(.905, .99); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xticks([0, 1, 2], ["2022\nvalidation", "2023 test\ncatalog labels", "2023 test\nwithout 2 problem months"], fontsize=16, color=INK)
    save(f, "15_label_effect")


def conf(d):
    return np.abs(d.p - THR) / np.where(d.p > THR, 1 - THR, THR)


def f16():
    f, ax = fig("The model can label 6 of 10 events alone with 98% accuracy", "Events sorted by confidence. The more we label automatically, the more mistakes appear. The rest goes to an analyst.", "Combined model, event level. Problem months: January and December 2023.", left=.08, right=.80)
    for n, d, c, lw, dy in (("2022 validation", V, G2, 2.5, .0), ("2023 without the\n2 problem months", N, BLUE, 3.5, 0), ("2023 with catalog\nlabels", T, G1, 2.5, 0)):
        o = np.argsort(-conf(d).values, kind="stable"); ok = ((d.p >= THR) == d.label).values[o]; a = ok.cumsum() / np.arange(1, len(d) + 1); x = np.arange(1, len(d) + 1) / len(d); s = x > .05
        ax.plot(x[s], a[s], color=c, lw=lw); ax.text(1.012, a[-1] + dy, f"{n}: {a[-1]:.0%}" if "\n" not in n else f"{n}: {a[-1]:.0%}", va="center", fontsize=14.5, fontweight="bold" if c == BLUE else "normal")
        if c == BLUE:
            i = np.where(a >= .98)[0].max(); ax.plot(x[i], a[i], "o", ms=14, color=c, mec="white", mew=2, zorder=5); ax.annotate(f"{x[i]:.0%} of events,\n98% correct", (x[i], a[i]), xytext=(x[i] + .02, .991), fontsize=17, fontweight="bold", va="bottom")
    ref(ax, .98, "98% target"); ax.set_xlim(0, 1); ax.set_ylim(.895, 1.005); ax.yaxis.grid(True); ax.set_yticks([.9, .92, .94, .96, .98, 1], ["90%", "92%", "94%", "96%", "98%", "100%"]); ax.set_xticks(np.arange(0, 1.1, .2), [f"{v:.0%}" for v in np.arange(0, 1.1, .2)])
    ax.set_xlabel("Share of events labeled automatically, most confident first"); ax.set_ylabel("Share of these labels that are correct")
    save(f, "16_automatic_share")


def f17():
    lo, hi = .218, .962
    a, b = N.p <= lo, N.p >= hi
    v = np.array([(a & (N.label == 0)).mean(), (a & (N.label == 1)).mean(), (b & (N.label == 1)).mean(), (b & (N.label == 0)).mean(), (~a & ~b).mean()]) * 100
    n = np.floor(v).astype(int); n[np.argsort(-(v - n))[:100 - n.sum()]] += 1; print("waffle", v.round(2), n)
    f, ax = fig("Out of 100 events, 65 need no analyst, and 2 of those are wrong", "What the system would do with 100 typical events. Limits were set on 2022 so that 98% of automatic labels are correct.", CLN + ". Combined model, limits 0.22 and 0.96.", left=.04, right=.56, top=.80, bottom=.08)
    cols = [INK] * n[0] + ["x" + INK] * n[1] + [RED] * n[2] + ["x" + RED] * n[3] + [G3] * n[4]
    for i, c in enumerate(cols):
        x, y = i // 10, i % 10; bad = c[0] == "x"; ax.add_patch(plt.Rectangle((x + .06, 9 - y + .06), .88, .88, color=c[1:] if bad else c))
        if bad:
            ax.plot([x + .28, x + .72], [9 - y + .28, 9 - y + .72], color="white", lw=4); ax.plot([x + .28, x + .72], [9 - y + .72, 9 - y + .28], color="white", lw=4)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.axis("off")
    for y, c, k, t in ((.73, INK, n[0] + n[1], f"labeled earthquake\n{n[1]} of them is really a blast"), (.52, RED, n[2] + n[3], f"labeled blast\n{n[3]} of them is really an earthquake"), (.31, G3, n[4], "sent to an analyst\nthe model is not sure enough")):
        f.patches.append(plt.Rectangle((.60, y - .125), .009, .125, color=c, transform=f.transFigure)); f.text(.63, y, str(k), fontsize=44, fontweight="bold", va="top"); f.text(.705, y - .012, t, fontsize=17, va="top", linespacing=1.4)
    save(f, "17_hundred_events")


def f18():
    f, ax = fig("Blasts are missed a little more often than earthquakes", "Share of events of each type that the combined model gets right, at threshold 0.47", CLN, left=.30, top=.78)
    L = [("Earthquakes", "earthquake", INK), ("Mining explosions\n(mostly Kazakhstan)", "mining explosion", RED), ("Explosions reported\nby Kyrgyzstan", "explosion", RED)]
    for i, (n, k, c) in enumerate(L):
        q = N[N.source_type == k]; v = ((q.p >= THR) == (k != "earthquake")).mean(); ax.barh(2 - i, 1, .34, color=SOFT); ax.barh(2 - i, v, .34, color=c); ax.text(1.02, 2 - i, f"{v:.0%}", fontsize=30, fontweight="bold", va="center"); ax.text(0, 2 - i - .31, f"{len(q):,} events", fontsize=13.5, color=G1, va="center")
    ax.set_yticks([2, 1, 0], [n for n, *_ in L], fontsize=18, color=INK); ax.set_xlim(0, 1.12); ax.set_xticks([]); ax.spines[["left", "bottom"]].set_visible(False); ax.set_ylim(-.5, 2.4)
    save(f, "18_by_event_type")


if __name__ == "__main__":
    g = globals()
    for i in ([int(a) for a in sys.argv[1:]] or range(8, 19)):
        try:
            g[f"f{i:02d}"]()
        except Exception:
            traceback.print_exc()
