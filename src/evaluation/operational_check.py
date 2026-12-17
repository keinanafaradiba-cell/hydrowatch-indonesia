"""Uji operasional dengan masukan langsung (ECMWF IFS dan GloFAS prakiraan), kondisi yang sama dengan pemakaian di situs.
Juga menghitung faktor peredam debit: prediksi = nilai hari ini + faktor x (perubahan yang diprediksi model).
Faktor diuji jujur: dihitung dari separuh pertama periode, dinilai pada separuh kedua. Yang dipasang dihitung dari seluruh periode.
   python -m src.evaluation.operational_check"""
import gzip, json, shutil
import numpy as np, pandas as pd
from src import config as C
from backend.predictor import load_assets, frame
from src.feature_engineering.features import build_site, LOG
from src.models.engine import predict_bundle


def main():
    raw = json.loads(gzip.decompress((C.RAW / "hydrowatch_raw.json.gz").read_bytes())); order = json.loads(raw["meta"])["order"]; today = json.loads(raw["live:cur"])[0]["current"]["time"][:10]
    wx, fl = ({i: x for i, x in zip(order, json.loads(raw[f"live:{k}"]))} for k in ("wx", "flood")); sites, B = load_assets(); rows = []
    for i, s in sites.iterrows():
        d = frame(wx[i], fl[i]).loc[:today]; f = build_site(d, s.q_level, s.q_spread)
        for key in ("discharge", "discharge_h3", "discharge_h7", "rainfall"):
            b = B[key]; h, w = b["horizon"], b["window"]; a = f[b["features"]].to_numpy("float64").copy()
            for j, c in enumerate(b["features"]):
                if c in LOG: a[:, j] = np.log1p(np.clip(a[:, j], 0, None))
            a = (a - b["x_mean"]) / b["x_scale"]; T = np.arange(29 + w - 1, len(f) - h); z = predict_bundle(b, np.stack([a[k - w + 1:k + 1] for k in T]), f["q_z"].to_numpy()[T])
            v = f["q_z"].to_numpy() if key != "rainfall" else (np.log1p(f["rain"].to_numpy()) - b["ym"]) / b["yd"]; rows.append(pd.DataFrame(dict(key=key, site=i, date=f.index[T + h], obs=v[T + h], pred=z, last=v[T])))
    r = pd.concat(rows); r.to_csv(C.RES / "predictions/operational.csv", index=False, float_format="%.4f"); out = []; rng = np.random.default_rng(0)
    for key, g in r.groupby("key"):
        dp, dy = g.pred - g["last"], g.obs - g["last"]; mid = g.date.quantile(.5); A, Z = g.date < mid, g.date >= mid; fac = lambda m: float(np.clip((dp * dy)[m].sum() / (dp ** 2)[m].sum(), 0, 1)); skill = lambda k, m: 1 - ((k * dp - dy) ** 2)[m].mean() / (dy ** 2)[m].mean()
        o = dict(key=key, n=len(g), start=str(g.date.min().date()), end=str(g.date.max().date()), skill_raw=skill(1, g.date == g.date))
        if key != "rainfall":
            k1 = fac(A); e = pd.DataFrame(dict(s=g.site, e=(k1 * dp - dy) ** 2, p=dy ** 2))[Z].groupby("s").sum().to_numpy(); ix = rng.integers(0, len(e), (4000, len(e))); bs = 1 - e[ix, 0].sum(1) / e[ix, 1].sum(1)
            o |= dict(factor_first_half=k1, skill_second_half=skill(k1, Z), ci_low=np.quantile(bs, .025), ci_high=np.quantile(bs, .975), live_factor=round(fac(g.date == g.date), 3)); B[key]["live_factor"] = o["live_factor"]
        out.append(o)
    o = pd.DataFrame(out); o.to_csv(C.MET / "operational.csv", index=False); print(o.round(3).to_string()); json.dump(B, open(C.MODELS / "web_bundle.json", "w"), separators=(",", ":"))


if __name__ == "__main__": main()
