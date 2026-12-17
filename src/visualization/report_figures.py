"""Semua gambar laporan, dibuat dari berkas hasil. python -m src.visualization.report_figures"""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, Polygon
from src import config as C

F = C.ROOT / "reports/figures"; BLUE, ORANGE, VIO, GREY, INK = "#0081a7", "#cc5a1e", "#5b4fc4", "#8fa3aa", "#102a33"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a9aa0", "axes.grid": True, "grid.color": "#e3eaec", "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 200, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
BULAN = "J F M A M J J A S O N D".split(); TN = dict(discharge="Debit", rainfall="Curah hujan")


def save(fig, name): F.mkdir(parents=True, exist_ok=True); fig.savefig(F / f"{name}.png", bbox_inches="tight", facecolor="w"); plt.close(fig)
def info(): return json.load(open(C.PROC / "dataset_info.json"))
def sites(): return pd.read_csv(C.PROC / "sites.csv")
def trials(): return pd.read_csv(C.ROOT / "experiment_summary.csv")


# ---------- diagram alir hitam-putih, sudut siku ----------
class Flow:
    def __init__(s, w, h): s.fig, s.ax = plt.subplots(figsize=(w, h)); s.ax.set(xlim=(0, w), ylim=(0, h)); s.ax.axis("off"); s.ax.set_aspect("equal")
    def box(s, x, y, t, w=2.2, h=.62, kind="proses", fs=8.2):
        k = dict(fc="w", ec="k", lw=1.1)
        if kind == "terminal": p = Ellipse((x, y), w * .8, h, **k)
        elif kind == "data": d = .16; p = Polygon([(x - w/2 + d, y + h/2), (x + w/2 + d/2, y + h/2), (x + w/2 - d, y - h/2), (x - w/2 - d/2, y - h/2)], **k)
        elif kind == "keputusan": p = Polygon([(x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)], **k)
        else: p = Rectangle((x - w/2, y - h/2), w, h, **k)
        s.ax.add_patch(p); s.ax.text(x, y, t, ha="center", va="center", fontsize=fs, color="k", linespacing=1.15)
    def line(s, *pts, arrow=True, text=None, at=0):
        X, Y = zip(*pts); s.ax.plot(X, Y, color="k", lw=1.1, solid_joinstyle="miter", solid_capstyle="butt", zorder=0)
        if arrow: s.ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color="k", lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9))
        if text: (a, b), (c, d) = pts[at], pts[at + 1]; s.ax.text((a + c) / 2 + .05, (b + d) / 2 + .06, text, fontsize=8)
    def panel(s, x0, y0, x1, y1, t): s.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec="k", lw=.9, ls=(0, (5, 3)), zorder=0)); s.ax.text((x0 + x1) / 2, y1 - .2, t, ha="center", va="center", fontsize=8.6, fontweight="bold")


def methodology():
    f = Flow(8.4, 10.2); A, B, Z = 1.5, 4.2, 6.9; b, l = f.box, f.line
    f.panel(.1, 6.15, 2.78, 10.1, "1. Data"); f.panel(2.98, 6.15, 8.3, 10.1, "2. Persiapan"); f.panel(.1, 2.25, 8.3, 6.0, "3. Pemodelan (training dan validation)"); f.panel(.1, .1, 8.3, 2.1, "4. Pengujian dan penerapan")
    b(A, 9.45, "Mulai", kind="terminal"); b(A, 8.5, "Cuaca harian\nERA5-Seamless", kind="data"); b(A, 7.6, "Debit harian\nGloFAS v4", kind="data"); b(A, 6.7, "Pilih sel alur utama\n34 sungai")
    l((A, 9.14), (A, 8.82)); l((A, 8.19), (A, 7.92)); l((A, 7.29), (A, 7.02))
    b(B, 9.45, "Pemeriksaan mutu\ndan pembersihan"); b(B, 8.5, "Rekayasa 22 fitur\nkausal"); b(B, 7.6, "Pembagian kronologis\n70 / 20 / 10"); b(Z, 9.45, "Sisihkan 7 sungai\nuji lokasi baru"); b(Z, 8.5, "StandardScaler\nfit pada training"); b(Z, 7.6, "Sliding window\ndengan pemisah"); b(Z, 6.7, "Data training dan\nvalidation siap", kind="data")
    l((A + 1.1, 6.7), (2.88, 6.7), (2.88, 9.45), (B - 1.1, 9.45)); l((B, 9.14), (B, 8.82)); l((B, 8.19), (B, 7.92)); l((B + 1.1, 7.6), (5.55, 7.6), (5.55, 9.45), (Z - 1.1, 9.45)); l((Z, 9.14), (Z, 8.82)); l((Z, 8.19), (Z, 7.92)); l((Z, 7.29), (Z, 7.02))
    b(A, 5.2, "Baseline: persistence,\nregresi, random forest"); b(A, 4.2, "8 arsitektur\n× 3 seed (T1–T8)"); b(B, 5.2, "Random search\n2 arsitektur terbaik"); b(B, 4.2, "Ulangi konfigurasi\nterbaik 3 seed (T9)"); b(Z, 4.7, "Validation loss\nrata-rata terendah?", w=2.6, h=1.15, kind="keputusan", fs=7.8); b(Z, 2.85, "Tetapkan model final"); b(B, 2.85, "Trial berikutnya")
    l((Z, 6.39), (Z, 6.08), (.25, 6.08), (.25, 5.2), (A - 1.1, 5.2)); l((A, 4.89), (A, 4.52)); l((A + 1.1, 4.2), (2.85, 4.2), (2.85, 5.2), (B - 1.1, 5.2)); l((B, 4.89), (B, 4.52)); l((B + 1.1, 4.2), (5.45, 4.2), (5.45, 4.7), (Z - 1.3, 4.7)); l((Z, 4.12), (Z, 3.17), text="Ya"); l((Z - .65, 4.41), (Z - .65, 3.55), (B, 3.55), (B, 3.17), text="Tidak", at=1); l((B - 1.1, 2.85), (A, 2.85), (A, 3.88))
    b(Z, 1.35, "Uji satu kali: testing\ndan sungai baru"); b(B, 1.35, "Ekspor bobot ke situs\ndan pembaruan harian"); b(A, 1.35, "Laporan dan situs", kind="data"); b(A, .5, "Selesai", kind="terminal", h=.5)
    l((Z, 2.54), (Z, 1.67)); l((Z - 1.1, 1.35), (B + 1.1, 1.35)); l((B - 1.1, 1.35), (A + 1.15, 1.35)); l((A, 1.04), (A, .75)); save(f.fig, "alur_metodologi")


def system():
    f = Flow(8.4, 4.3); b, l = f.box, f.line
    f.panel(.1, 2.3, 8.3, 4.2, "Pembaruan terjadwal (GitHub Actions, dua kali sehari)"); f.panel(.1, .1, 8.3, 2.15, "Permintaan pengunjung (berjalan di browser)")
    for x, t, k in ((1.45, "API Open-Meteo:\ncuaca dan debit", "data"), (4.2, "Fitur, model NumPy,\nindikator (Python)", "proses"), (6.95, "live.json dan situs\ndi GitHub Pages", "data")): b(x, 3.1, t, 2.2, .75, k)
    for x, t, k in ((1.45, "Cari kota atau\nklik peta", "data"), (4.2, "Ambil data, kunci alur\nutama, jalankan model", "proses"), (6.95, "Tampilkan debit, hujan,\ndan indikator", "data")): b(x, .95, t, 2.2, .75, k)
    for y in (3.1, .95): l((2.6, y), (3.1, y)); l((5.3, y), (5.8, y))
    l((6.95, 2.72), (6.95, 1.33)); save(f.fig, "alur_sistem")


def architecture(sel):
    for t in C.TARGETS:
        r = sel[t]; cnn = r["architecture"].startswith("CNN"); cell = r["architecture"].replace("CNN-", "").replace("Stacked ", "").replace("Bidirectional", "Bi"); n = max(2, r["layers"]) if r["architecture"] in ("Stacked LSTM", "Transformer") else r["layers"]
        B = [f"Masukan\n{r['window']} hari × {r['n_features']} fitur"] + ([f"Conv1D kausal, ReLU\n{r['filters']} filter, kernel {r['kernel']}", "Max pooling\nukuran 2"] if cnn else []) + [f"{cell}\n{r['units']} unit"] * n + [f"Dropout\n{r['dropout']}".replace(".", ","), "Dense linear\n1 keluaran"] + (["Tambahkan debit\nhari terakhir"] if r["residual"] else []) + ["Prediksi H+1"]
        rows = -(-len(B) // 4); f = Flow(8.4, rows * 1.1 + .1)
        for i, x in enumerate(B):
            c, q = i % 4, i // 4; X, Y = 1.05 + 2.1 * c, rows * 1.1 - .5 - q * 1.1; f.box(X, Y, x, 1.65, .68, "data" if i in (0, len(B) - 1) else "proses", 7.8)
            if i < len(B) - 1: f.line((X + .83, Y), (X + 2.1 - .83, Y)) if c < 3 else f.line((X, Y - .34), (X, Y - .55), (1.05, Y - .55), (1.05, Y - .76))
        save(f.fig, f"arsitektur_{t}")


# ---------- data ----------
def study_map():
    s = sites(); g = json.load(open(C.ROOT / "frontend/data/provinces.json")); fig, ax = plt.subplots(figsize=(8.2, 3.7))
    for x in g["features"]:
        c = x["geometry"]["coordinates"]
        for poly in (c if x["geometry"]["type"] == "MultiPolygon" else [c]): p = np.array(poly[0]); ax.fill(p[:, 0], p[:, 1], fc="#e2e8e4", ec="#fff", lw=.4)
    for role, m, col, lab in (("train", "o", BLUE, "Sungai training"), ("holdout", "D", ORANGE, "Sungai uji lokasi baru")):
        d = s[s.role == role]; ax.scatter(d.lon, d.lat, marker=m, s=34, color=col, ec="w", lw=.7, zorder=3, label=f"{lab} ({len(d)})")
    for i, r in enumerate(s.itertuples(), 1): ax.annotate(str(i), (r.lon, r.lat), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
    ax.set(xlim=(94.5, 141.5), ylim=(-11.2, 6.5), xlabel="Bujur (°BT)", ylabel="Lintang (°)", aspect="equal"); ax.legend(loc="upper right", fontsize=8); save(fig, "peta_studi")


def timeline():
    s = info()["split"]; fig, ax = plt.subplots(figsize=(8.2, 1.5))
    for (k, n), c in zip((("train", "Training 70%"), ("validation", "Validation 20%"), ("test", "Testing 10%")), (BLUE, VIO, ORANGE)):
        a, b = map(pd.Timestamp, s[k]); ax.barh(0, b - a, left=a, color=c, height=.6, ec="w", lw=1.5); ax.text(a + (b - a) / 2, 0, n.replace(" ", "\n") if k == "test" else n, ha="center", va="center", color="w", fontweight="bold", fontsize=8.5)
        ax.text(a, -.42, a.strftime("%d/%m/%Y"), fontsize=7.5, va="top")
    ax.set(yticks=[], ylim=(-.75, .4)); ax.grid(False); ax.spines["left"].set_visible(False); save(fig, "timeline_split")


def eda():
    s = sites(); d = pd.read_parquet(C.PROC / "clean_daily.parquet").merge(s[["site", "region", "role"]], on="site"); d = d[d.role == "train"]; d["m"] = d.time.dt.month; reg = ["Sumatra", "Jawa", "Kalimantan", "Sulawesi", "Bali-Nusa Tenggara", "Maluku", "Papua"]
    fig, ax = plt.subplots(2, 7, figsize=(8.4, 3.2), sharex=True, sharey="row")
    for j, r in enumerate(reg):
        g = d[d.region == r]; R = g.groupby("m").rain.mean() * 30.4; q = g.groupby(["site", "m"]).discharge.mean().unstack(0); q = (q / q.mean()).mean(axis=1)
        ax[0, j].bar(range(12), R, color=VIO, width=.75); ax[1, j].plot(range(12), q, color=BLUE, lw=2); ax[1, j].axhline(1, color=GREY, lw=.8, ls="--"); ax[0, j].set_title(r.replace("Bali-Nusa Tenggara", "Bali-Nusra"), fontsize=8.5); ax[1, j].set_xticks(range(0, 12, 2), BULAN[::2], fontsize=7)
    ax[0, 0].set_ylabel("Hujan (mm/bulan)"); ax[1, 0].set_ylabel("Debit relatif\nterhadap rerata"); fig.tight_layout(); save(fig, "iklim_wilayah")
    p = pd.read_parquet(C.PROC / "panel.parquet"); i = info(); tr = p[(p.date <= i["split"]["train"][1]) & ~p.site.isin(C.HOLDOUT)]; cols = i["features"] + ["y_discharge", "y_rainfall"]; c = tr[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.4, 6.4)); im = ax.imshow(c, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#b4521b", "#f3f5f5", "#00698a"]), vmin=-1, vmax=1); ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7.5); ax.set_yticks(range(len(cols)), cols, fontsize=7.5); ax.grid(False)
    for a in range(len(cols)):
        for b in range(len(cols)):
            if abs(c.iloc[a, b]) >= .5 and a != b: ax.text(b, a, f"{c.iloc[a, b]:.1f}".replace(".", ","), ha="center", va="center", fontsize=5.5, color="w" if abs(c.iloc[a, b]) > .7 else INK)
    fig.colorbar(im, shrink=.7, label="Korelasi Spearman"); save(fig, "korelasi")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 2.9)); e = np.linspace(-3.5, 3.5, 50); k = np.array([0, .1, 1, 5, 10, 20, 50, 600])
    for w, (q, (n, col)) in enumerate(zip(("train", "validation", "test"), (("Training", BLUE), ("Validation", VIO), ("Testing", ORANGE)))):
        a, b = i["split"][q]; g = p[(p.date >= a) & (p.date <= b) & ~p.site.isin(C.HOLDOUT)]; h = np.histogram(g.q_z.dropna(), e, density=True)[0]; ax[0].plot((e[1:] + e[:-1]) / 2, h, color=col, lw=1.8, label=n); r = np.histogram(g.rain.dropna(), k)[0]; ax[1].bar(np.arange(7) + (w - 1) * .27, r / r.sum() * 100, .25, color=col, label=n)
    ax[0].set(xlabel="Debit terstandardisasi per sungai", ylabel="Kerapatan", title="Debit"); ax[1].set(ylabel="Persen hari", xlabel="Hujan (mm/hari)", title="Curah hujan"); ax[1].set_xticks(range(7), ["<0,1", "0,1–1", "1–5", "5–10", "10–20", "20–50", ">50"], fontsize=7.5); ax[1].grid(axis="x", visible=False); ax[0].legend(fontsize=8); fig.tight_layout(); save(fig, "distribusi_subset")


# ---------- hasil ----------
def losses():
    S = trials()
    for t in C.TARGETS:
        fig, axs = plt.subplots(3, 3, figsize=(8.4, 7)); T = S[(S.target == t) & (S.seed == 42)].sort_values("trial")
        for ax, r in zip(axs.flat, T.itertuples()):
            h = pd.read_csv(C.EXP / f"trial_{r.trial[1:].zfill(2)}/{t}/seed_42/history.csv"); ax.plot(h.epoch, h.loss, color=BLUE, lw=1.5, label="Training loss"); ax.plot(h.epoch, h.val_loss, color=ORANGE, lw=1.5, label="Validation loss"); ax.axvline(r.best_epoch, color="#555", ls=":", lw=1); ax.plot(r.best_epoch, r.best_val_loss, "o", color=ORANGE, mec="k", ms=5, label="Terbaik")
            ax.set_title(f"{r.trial} {r.architecture}", fontsize=8.8); ax.text(.97, .93, f"epoch {r.best_epoch}\nval {r.best_val_loss:.4f}".replace(".", ","), transform=ax.transAxes, ha="right", va="top", fontsize=7.5, bbox=dict(fc="w", ec="none", pad=1))
            if t == "discharge": ax.set_ylim(min(h.loss.min(), h.val_loss.min()) * .85, min(h.val_loss.min() * 4, max(h.loss.max(), h.val_loss.max())))
        for ax in axs[-1]: ax.set_xlabel("Epoch")
        for ax in axs[:, 0]: ax.set_ylabel("Loss (MSE)")
        H, Lb = axs[0, 0].get_legend_handles_labels(); fig.legend(H, Lb, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.02)); fig.tight_layout(); save(fig, f"loss_{t}")


def ranking():
    g = pd.read_csv(C.MET / "ranking_validation.csv"); b = pd.read_csv(C.MET / "baseline_validation.csv"); fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1))
    for a, t in zip(ax, C.TARGETS):
        d = g[g.target == t].sort_values("val_loss_mean", ascending=False); y = range(len(d)); a.errorbar(d.val_loss_mean, y, xerr=d.val_loss_std, fmt="none", ecolor=GREY, lw=1.2); a.scatter(d.val_loss_mean, y, s=42, color=[ORANGE if r == 1 else BLUE for r in d["rank"]], zorder=3); a.set_yticks(y, d.trial + " " + d.architecture, fontsize=8)
        l = b[(b.target == t) & (b.model == "Linear Regression")].loss.iloc[0]; a.axvline(l, color="k", ls="--", lw=1); a.text(l, len(d) - .45, "regresi linear", fontsize=7.5, ha="right", va="bottom"); a.set(title=TN[t], xlabel="Validation loss (rerata 3 seed ± simpangan baku)")
    fig.tight_layout(); save(fig, "peringkat")


def tuning():
    d = pd.read_csv(C.MET / "tuning.csv"); fig, axs = plt.subplots(2, 5, figsize=(8.4, 4), sharey="row"); P = [("lr", "Learning rate"), ("units", "Unit"), ("window", "Jendela (hari)"), ("dropout", "Dropout"), ("batch", "Batch")]
    for row, t in zip(axs, C.TARGETS):
        g = d[d.target == t]
        for a, (k, n) in zip(row, P):
            v = sorted(g[k].unique()); a.scatter([v.index(x) for x in g[k]], g.best_val_loss, s=26, color=BLUE, alpha=.75, ec="w"); b = g.loc[g.best_val_loss.idxmin()]; a.scatter(v.index(b[k]), b.best_val_loss, s=46, color=ORANGE, ec="k", zorder=4); a.set_xticks(range(len(v)), [str(x).replace(".", ",") for x in v], fontsize=7); a.set_xlim(-.5, len(v) - .5); a.set_yscale("log"); a.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))); a.tick_params(axis="y", which="both", labelsize=7)
            if t == "rainfall": a.set_xlabel(n)
        row[0].set_ylabel(f"{TN[t]}\nvalidation loss")
    fig.tight_layout(); save(fig, "tuning")


def hydrographs():
    s = sites().set_index("site"); fig, axs = plt.subplots(3, 2, figsize=(8.4, 6.2), sharex=True)
    for a, (i, sub) in zip(axs.flat, ((18, "test"), (15, "unseen"), (8, "test"), (22, "unseen"), (25, "test"), (41, "unseen"))):
        d = pd.read_csv(C.RES / f"predictions/discharge_{sub}.csv", parse_dates=["date"]); d = d[d.site == i]; a.plot(d.date, d.observed, color=BLUE, lw=1.6, label="GloFAS"); a.plot(d.date, d.predicted, color=ORANGE, lw=1.1, label="Prediksi H+1"); n = 1 - ((d.observed - d.predicted) ** 2).sum() / ((d.observed - d.observed.mean()) ** 2).sum()
        a.set_title(f"{s.river[i]}, {s.city[i]}" + (" (sungai baru)" if sub == "unseen" else ""), fontsize=8.8); a.text(.98, .95, f"NSE {n:.3f}".replace(".", ","), transform=a.transAxes, ha="right", va="top", fontsize=8); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%y")); a.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2)); a.set_ylim(0)
    for a in axs[:, 0]: a.set_ylabel("Debit (m³/s)")
    axs[0, 0].legend(fontsize=7.5, loc="upper left"); fig.tight_layout(); save(fig, "hidrograf")


def per_river():
    d = pd.read_csv(C.MET / "test_per_river.csv"); d = d[d.horizon == 1]; fig, ax = plt.subplots(1, 2, figsize=(8.4, 6.6))
    for a, t in zip(ax, C.TARGETS):
        g = d[d.target == t].sort_values(["subset", "R2"], ascending=[False, True]).reset_index(drop=True); lo = .5 if t == "discharge" else -1; y = np.arange(len(g)); a.hlines(y, g.R2_persistence.clip(lo), g.R2.clip(lo), color="#cfd9dc", lw=2); a.scatter(g.R2_persistence.clip(lo), y, s=22, color=GREY, label="Persistence"); a.scatter(g.R2.clip(lo), y, s=26, color=ORANGE, label="Model terpilih", zorder=3); a.set_yticks(y, [f"{r.river}, {r.city}" + (" *" if r.subset == "unseen" else "") for r in g.itertuples()], fontsize=6.8); a.set(title=TN[t], xlabel="NSE pada data uji", ylim=(-.7, len(g) - .3))
        if t == "discharge": a.set_xlim(max(lo, g[["R2", "R2_persistence"]].min().min() - .02), 1.005)
    ax[0].legend(fontsize=7.5, loc="lower left"); fig.tight_layout(); save(fig, "nse_per_sungai")


def horizon():
    m = pd.read_csv(C.MET / "test_metrics.csv"); fig, ax = plt.subplots(1, 2, figsize=(8.2, 2.8))
    for a, t in zip(ax, C.TARGETS):
        for sub, ls in (("test", "-"), ("unseen", "--")):
            g = m[(m.target == t) & (m.subset == sub)]; q = g[g.model == "Persistence"].sort_values("horizon"); k = g[~g.model.isin(["Persistence", "Linear Regression", "Random Forest"])].sort_values("horizon"); n = " (sungai baru)" if sub == "unseen" else ""; a.plot(k.horizon, k.median_NSE, ls, marker="o", color=ORANGE, label="Model" + n); a.plot(q.horizon, q.median_NSE, ls, marker="s", ms=4, color=GREY, label="Persistence" + n)
        a.set(title=TN[t], xlabel="Horizon (hari)", ylabel="NSE median antarsungai", xticks=[1, 3, 7])
    ax[0].legend(fontsize=7.5); fig.tight_layout(); save(fig, "horizon")


if __name__ == "__main__":
    only = sys.argv[1:]
    for f in (methodology, system, study_map, timeline, eda, losses, ranking, tuning, hydrographs, per_river, horizon):
        if not only or f.__name__ in only: f()
    if not only or "architecture" in only: architecture(json.load(open(C.MET / "selected.json")))
