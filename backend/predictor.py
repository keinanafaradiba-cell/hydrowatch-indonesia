"""Prediksi langsung: data terkini Open-Meteo -> fitur yang sama dengan training -> model terlatih (NumPy)."""
import json
import numpy as np, pandas as pd
from src import config as C
from src.evaluation.indicator import indicator
from src.feature_engineering.features import build_site, LOG
from src.models.engine import predict_bundle


def load_assets():
    sites = pd.read_csv(C.PROC / "sites.csv").set_index("site")
    num = sites.select_dtypes("number").columns; sites[num] = sites[num].map(lambda v: float(f"{v:.6g}"))      # pembulatan sama dengan meta.json
    return sites, json.load(open(C.MODELS / "web_bundle.json"))


def frame(wx, flood):
    """JSON Open-Meteo (cuaca, debit) satu lokasi -> tabel harian."""
    w = pd.DataFrame(wx["daily"]); w.index = pd.to_datetime(w.pop("time")); f = pd.DataFrame(flood["daily"]); f.index = pd.to_datetime(f.pop("time"))
    return w.rename(columns=C.WEATHER).join(f.rename(columns={"river_discharge": "discharge"}))


def run_models(d, today, mu, sd, bundle):
    """Prediksi H+1/H+3/H+7 dengan masukan sampai `today`."""
    x = build_site(d, mu, sd).loc[:today]; out = {}
    for key, b in bundle.items():
        a = x[b["features"]].to_numpy("float64").copy()
        for j, c in enumerate(b["features"]):
            if c in LOG: a[:, j] = np.log1p(np.clip(a[:, j], 0, None))
        a = ((a - b["x_mean"]) / b["x_scale"])[-b["window"]:][None]
        if not np.isfinite(a).all(): out[key] = None; continue
        last = x["q_z"].iloc[-1]; z = float(predict_bundle(b, a, last)[0])
        if key.startswith("discharge"): z = last + b.get("live_factor", 1) * (z - last)      # peredam masukan langsung, lihat operational_check
        v = np.expm1(z * sd + mu) if key.startswith("discharge") else np.interp(z, *b["calib"])
        out[key] = round(max(float(v), 0), 3)
    return out


def site_live(d, today, t, bundle):
    today = pd.Timestamp(today); p = run_models(d, today, t["q_level"], t["q_spread"], bundle); n = d.loc[today]
    rain3 = d["rain"].loc[:today].iloc[-2:].sum() + (p["rainfall"] or 0)      # dua hari terakhir + prediksi besok
    s = d.loc[today - pd.Timedelta(days=59):today + pd.Timedelta(days=7)]; r = lambda c, k=2: [None if pd.isna(v) else round(float(v), k) for v in s[c]]
    return dict(now={c: None if pd.isna(n[c]) else round(float(n[c]), 3) for c in ("rain", "temp", "rh", "pressure", "wind_speed", "wind_dir", "sm_top", "discharge")},
                pred=p, indicator=indicator(n["discharge"], p["discharge"], rain3, n["sm_top"], t) if p["discharge"] is not None else None,
                series=dict(start=str(s.index[0].date()), today=str(today.date()), rain=r("rain", 1), q=r("discharge"), temp=r("temp", 1), rh=r("rh", 0)))
