"""Scaler (fit HANYA pada training) dan sliding window tanpa kebocoran antarperiode."""
import json
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from src import config as C
from src.feature_engineering.features import LOG


def load():
    return (pd.read_parquet(C.PROC / "panel.parquet"), json.load(open(C.PROC / "dataset_info.json")),
            pd.read_csv(C.PROC / "sites.csv").set_index("site"))


class Pipeline:
    """Transformasi masukan & target. Target debit sudah berupa z log-debit per sungai; hujan: log1p + standardisasi."""
    def __init__(self, features, target): self.features, self.target, self.calib = list(features), target, None
    def _x(self, d):
        x = d[self.features].to_numpy("float64").copy()
        for j, c in enumerate(self.features):
            if c in LOG: x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
        return x
    def fit(self, tr):
        self.xs = StandardScaler().fit(self._x(tr))
        y = tr["y_rainfall"].dropna().to_numpy(); self.ym, self.yd = (0., 1.) if self.target == "discharge" else (np.log1p(y).mean(), np.log1p(y).std())
        return self
    def x(self, d): return self.xs.transform(self._x(d)).astype("float32")
    def raw_target(self, d): return (d["q_z"] if self.target == "discharge" else d["rain"]).to_numpy("float64")
    def enc(self, v): return v if self.target == "discharge" else (np.log1p(v) - self.ym) / self.yd
    def dec(self, z, mu=None, sd=None):
        z = np.asarray(z, "float64")
        if self.target == "discharge": return np.clip(np.expm1(z * sd + mu), 0, None)
        if self.calib: return np.interp(z, *self.calib)
        return np.clip(np.expm1(z * self.yd + self.ym), 0, None)
    def calibrate(self, z, y_std, bins=30):
        """Hujan: membalik log memberi nilai tengah, bukan rata-rata. Di sini rata-rata hujan aktual (mm) dihitung untuk
        tiap kelas prediksi pada data TRAINING, dibuat monoton, lalu dipakai sebagai tabel konversi z -> mm."""
        mm, q = np.expm1(y_std * self.yd + self.ym), np.unique(np.quantile(z, np.linspace(0, 1, bins + 1))); k = np.clip(np.searchsorted(q, z, side="right") - 1, 0, len(q) - 2)
        x, y, n = (np.array([f(a[k == i]) for i in range(len(q) - 1)]) for f, a in ((np.mean, z), (np.mean, mm), (len, z))); self.calib = [x.round(5).tolist(), np.clip(IsotonicRegression().fit_transform(x, y, sample_weight=n), 0, None).round(4).tolist()]


def datasets(target, window, horizon=1):
    """Dict subset -> X, y (terstandardisasi), site, date (tanggal target), last (nilai target pada hari terakhir masukan).
    Seluruh hari masukan dan hari target berada di dalam subset yang sama, jadi window+horizon-1 hari pertama
    tiap subset otomatis menjadi pemisah (purge gap)."""
    p, info, sites = load(); s = {k: [pd.Timestamp(t) for t in v] for k, v in info["split"].items()}
    tr = p[(p.date <= s["train"][1]) & ~p.site.isin(C.HOLDOUT)]
    pipe = Pipeline(info["features"], target).fit(tr); acc = {}
    for site, g in p.groupby("site"):
        X, y, dt = pipe.x(g), pipe.enc(pipe.raw_target(g)), g.date.to_numpy(); hold = site in C.HOLDOUT
        for k, (a, b) in s.items():
            if hold and k != "test": continue
            i = np.flatnonzero((dt >= a) & (dt <= b)); skip = window if k == "train" else max(window, C.EVAL_SKIP)
            t = np.arange(i[0] + skip - 1, i[-1] - horizon + 1)
            if k == "train": t = t[(t + site) % C.TRAIN_STRIDE == 0]
            xx = X[t[:, None] + np.arange(-window + 1, 1)]; ok = np.isfinite(xx).all((1, 2)) & np.isfinite(y[t + horizon])
            t = t[ok]; acc.setdefault("unseen" if hold else k, []).append((xx[ok], y[t + horizon].astype("float32"), np.full(len(t), site), dt[t + horizon], y[t].astype("float32")))
    return {k: dict(zip(("X", "y", "site", "date", "last"), map(np.concatenate, zip(*v)))) for k, v in acc.items()}, pipe, sites
