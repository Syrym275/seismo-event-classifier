"""Figures about the data: python figures/data_figs.py"""
from scipy.signal import stft

from style import *

e = events()
SRC = "Our Central Asia dataset, 2019-2023: 37,942 events, 88,276 recordings"


def f01():
    f, ax = fig("The mix of classes changes every year",
                "Events per year. Percent = share of explosions. We use a balanced loss and metrics that do not depend on this mix.", SRC)
    g = e.groupby(["year", "label"]).size().unstack()
    x = np.arange(5)
    ax.bar(x, g[0], .42, color=INK)
    ax.bar(x, g[1], .42, bottom=g[0] + 70, color=RED)
    for i, (y, r) in enumerate(g.iterrows()):
        ax.text(i, r.sum() + 330, f"{r[1] / r.sum():.0%}", ha="center", fontsize=21, fontweight="bold")
    ax.set_xticks(x, [f"{y}\n{s}" for y, s in zip(g.index, ["train", "train", "train", "validate", "test"])], fontsize=16, color=INK)
    ax.set_ylim(0, 13600); ax.yaxis.grid(True); ax.set_yticks(range(0, 12001, 3000), [f"{v:,}" for v in range(0, 12001, 3000)])
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RED), plt.Rectangle((0, 0), 1, 1, color=INK)],
              labels=["Explosions", "Earthquakes"], loc="upper left", ncol=2)
    save(f, "01_classes_by_year")


def f02():
    f, ax = fig("", "Every event of 2019-2023",
                SRC + ". Straight edges: we selected whole seismic regions.", left=.38, right=.99, top=.985, bottom=.03)
    for lab, c, z in ((0, INK, 1), (1, RED, 2)):
        q = e[e.label == lab]
        ax.scatter(q.source_longitude_deg, q.source_latitude_deg, s=2.2, c=c, alpha=.35, lw=0, zorder=z, rasterized=True)
    for n, a, b in (("Almaty", 76.95, 43.24), ("Bishkek", 74.59, 42.87), ("Astana", 71.43, 51.13), ("Ekibastuz", 75.32, 51.72),
                    ("Semey", 80.23, 50.41), ("Dushanbe", 68.79, 38.56), ("Karaganda", 73.1, 49.8)):
        ax.plot(a, b, "s", ms=6, mfc="white", mec=INK, mew=1.6, zorder=4)
        t = ax.text(a + .28, b, n, fontsize=14, fontweight="bold", va="center", zorder=5)
        t.set_path_effects([matplotlib.patheffects.withStroke(linewidth=4, foreground="white")])
    ax.set_xlim(66, 86.4); ax.set_ylim(36.8, 53.6); ax.set_aspect(1 / np.cos(np.radians(45.3))); ax.axis("off")
    f.texts[0].set_text("Blasts cluster\nat mines,\nearthquakes spread\nover the south"); f.texts[1].set_position((.045, .70))
    for y, c, n, t in ((.56, RED, (e.label == 1).sum(), "explosions"), (.42, INK, (e.label == 0).sum(), "earthquakes")):
        f.text(.045, y, f"{n:,}", fontsize=36, fontweight="bold", va="top"); f.text(.045, y - .066, t, fontsize=16, color=G1, va="top")
        f.patches.append(plt.Rectangle((.045, y + .008), .05, .006, color=c, transform=f.transFigure))
    save(f, "02_map")


def f03():
    m = pd.concat([pd.read_csv(os.path.join(C.DATA, f"asia_{y}", "dataset", "metadata.csv"), low_memory=False,
                               usecols=["source_type", "path_ep_distance_km"]) for y in C.ASIA_YEARS])
    f, ax = fig("Mine blasts are recorded much farther away",
                "Distance from event to station. The model could learn “far = blast”, so we also report scores per distance.",
                SRC, 3, 1, sharex=True, left=.24, top=.78, gridspec_kw={"hspace": .35})
    for a, (t, n, c) in zip(ax, (("earthquake", "Earthquakes", INK), ("mining explosion", "Mining explosions\n(Kazakhstan)", RED),
                                 ("explosion", "Explosions reported\nby Kyrgyzstan", RED))):
        d = m.path_ep_distance_km[m.source_type == t]
        h, b = np.histogram(d, np.arange(0, 301, 10))
        a.bar(b[:-1] + 5, h / h.sum(), 8.6, color=c); a.set_yticks([]); a.spines["left"].set_visible(False)
        a.text(-.03, .45, n, transform=a.transAxes, ha="right", va="center", fontsize=17, fontweight="bold")
        a.set_ylim(0, a.get_ylim()[1] * 1.2); a.axvline(d.median(), color=BLUE, lw=2.5); a.text(d.median() + 3, a.get_ylim()[1], f"median {d.median():.0f} km", fontsize=14, va="top")
    ax[-1].set_xlabel("Distance to the station, km"); ax[-1].set_xlim(0, 300)
    save(f, "03_distance")


def f04():
    f = plt.figure(figsize=(12.8, 7.2))
    f.text(.045, .945, "Mines work by the clock, earthquakes do not", fontsize=25, fontweight="bold", va="top")
    f.text(.045, .883, "Share of events in each hour of the day (local time, UTC+6)", fontsize=15, color=G1, va="top")
    for k, (q, c, n) in enumerate(((e[e.source_type == "mining explosion"], RED, "Mining explosions"), (e[e.label == 0], INK, "Earthquakes"))):
        ax = f.add_axes([.07 + .46 * k, .08, .40, .60], projection="polar")
        h = np.bincount(q.hour, minlength=24) / len(q)
        ax.bar(np.arange(24) * np.pi / 12 + np.pi / 24, h, 2 * np.pi / 24 * .88, color=c)
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1); ax.set_ylim(0, .24)
        ax.set_xticks(np.arange(0, 24, 3) * np.pi / 12, [f"{i}:00" for i in range(0, 24, 3)], fontsize=14)
        ax.set_yticks([.1, .2], ["10%", "20%"], fontsize=12); ax.set_rlabel_position(80); ax.grid(color="#e0e1e5"); ax.spines["polar"].set_color(G3)
        d = q.hour.between(8, 19).mean()
        f.text(.27 + .46 * k, .815, n, fontsize=18, fontweight="bold", ha="center"); f.text(.27 + .46 * k, .775, f"{d:.0%} between 8:00 and 20:00", fontsize=14.5, color=G1, ha="center")
    f.text(.045, .022, SRC, fontsize=11, color=G1)
    save(f, "04_clock")


def recs(ids):
    d = os.path.join(C.DATA, "asia_2023", "dataset")
    m = pd.read_csv(os.path.join(d, "metadata.csv"), dtype={"event_id": str}, low_memory=False).set_index(["event_id", "station_code"], drop=False)
    r = m.loc[ids]
    return r, C.preprocess(C.read_waveforms(os.path.join(d, "waveforms.hdf5"), r.trace_name))


def f05():
    r, X = recs([("637110361", "KKAR"), ("636849945", "KKAR")])
    f, ax = fig("Same station, same distance, two different sources", "Vertical ground motion and its spectrogram. The network gives the first a 4% chance of being a blast, the second 93%.",
                "Station KKAR, 22 Nov and 12 Oct 2023, magnitudes 2.8 and 3.2. Both events are from the test year.", 2, 2, top=.76, sharex=True,
                gridspec_kw={"hspace": .08, "wspace": .08, "height_ratios": [1, 1.1]})
    t = np.arange(4500) / 50 - 15
    for k, (n, c) in enumerate((("Earthquake, 95 km away", INK), ("Mine blast, 94 km away", RED))):
        a, b = ax[:, k]
        a.plot(t, X[k, 0], color=c, lw=.55); a.set_ylim(-1.05, 1.05); a.axis("off"); a.set_title(n, loc="left", fontsize=18, fontweight="bold", color=INK, pad=4)
        fr, ts, Z = stft(X[k, 0], 50, nperseg=128, noverlap=112)
        s = 20 * np.log10(np.abs(Z) + 1e-4); q = (fr >= 1) & (fr <= 20)
        b.pcolormesh(ts - 15, fr[q], s[q], cmap="inferno_r" if 0 else matplotlib.colors.LinearSegmentedColormap.from_list("q", ["white", YEL, RED, "#4a0805"]),
                     vmin=np.percentile(s[q], 25), vmax=np.percentile(s[q], 99.7), shading="gouraud", rasterized=True)
        b.set_xlabel("Seconds after the first wave"); b.set_xlim(-10, 70)
    ax[1, 0].set_ylabel("Frequency, Hz"); ax[1, 1].set_yticks([])
    save(f, "05_look_alike")


def f06():
    d = [("Our combined model (waveform only)", .942, BLUE), ("Depth in the catalog", .83, INK), ("Daytime or night", .74, INK),
         ("P/S rule (physics)", .671, G2), ("Distance to the station", .67, INK), ("Magnitude", .56, INK)]
    f, ax = fig("Four catalog columns we refused to use", "ROC-AUC when a single column guesses the class alone. They reflect how the catalog is made, not the physics of the signal.",
                "Black: catalog columns, all years. Blue and gray: scores on the 2023 test year. The catalog sets the depth of 96% of mining explosions to 0 km.", left=.33)
    y = np.arange(len(d))[::-1]
    ax.barh(y, [v - .5 for _, v, _ in d], .44, left=.5, color=[c for *_, c in d])
    for i, (n, v, c) in zip(y, d):
        ax.text(v + .008, i, f"{v:.2f}", va="center", fontsize=19, fontweight="bold")
    ax.set_yticks(y, [n for n, *_ in d], fontsize=17, color=INK); ax.set_xlim(.5, 1); ax.set_xticks([.5, .6, .7, .8, .9, 1], ["0.5\nguessing", ".6", ".7", ".8", ".9", "1.0\nperfect"])
    ax.xaxis.grid(True); ax.spines["left"].set_visible(False)
    save(f, "06_shortcuts")


def f07():
    a = pd.read_csv(os.path.join(R3, "analysis", "11_label_audit.csv"))
    x = np.arange(len(a))
    f, ax = fig("The catalog is missing blast labels in two test months",
                "Monthly events within 15 km of known mines. Real earthquakes ignore working hours, so day and night should match.",
                "Day = 8:00-20:00 local time. A mine = at least 20 catalog explosions within 15 km on other days. The rule uses no model output.",
                2, 1, sharex=True, left=.09, gridspec_kw={"hspace": .32, "height_ratios": [1.6, 1]})
    ax[0].bar(x - .21, a.day, .40, color=[BLUE if (y, m) in ((2023, 1), (2023, 12)) else G2 for y, m in zip(a.year, a.month)])
    ax[0].bar(x + .21, a.night, .40, color=INK)
    ax[0].set_ylim(0, 122); ax[0].yaxis.grid(True); ax[0].set_yticks([0, 50, 100])
    for i in (48, 59):
        ax[0].annotate(f"{'Jan' if i == 48 else 'Dec'} 2023\n{a.day[i]} by day, {a.night[i]} at night", (i - .3, a.day[i]), xytext=(i - 2.2, a.day[i] + (17 if i == 48 else -8)),
                       ha="right", va="center", fontsize=14.5, fontweight="bold")
    ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (G2, INK)], labels=["By day", "At night"], loc="upper left", ncol=2)
    ax[0].set_title("Labeled “earthquake” near mines", loc="left", fontsize=15, color=INK, pad=2)
    ax[1].bar(x, a.blasts, .62, color=[BLUE if i in (48, 59) else RED for i in x]); ax[1].set_yticks([0, 150, 300]); ax[1].yaxis.grid(True)
    ax[1].set_title("Labeled “explosion” near mines", loc="left", fontsize=15, color=INK, pad=4)
    ax[1].set_xticks(np.arange(5) * 12 + 5.5, [str(y) for y in range(2019, 2024)], fontsize=15)
    for q in ax:
        q.spines["left"].set_visible(False); q.set_xlim(-.8, 59.8)
        [q.axvline(12 * j - .5, color=G3, lw=1) for j in range(1, 5)]
    save(f, "07_label_audit")


if __name__ == "__main__":
    import matplotlib.patheffects
    import traceback
    for g in (f01, f02, f03, f04, f05, f06, f07):
        try:
            g()
        except Exception:
            traceback.print_exc()
