import numpy as np, pandas as pd


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y; mse = float(np.mean(e ** 2))
    return dict(MAE=float(np.abs(e).mean()), MSE=mse, RMSE=mse ** .5, R2=float(1 - mse / y.var()))


def kge(y, p):
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else 0.
    return float(1 - np.sqrt((r - 1) ** 2 + (np.std(p) / np.std(y) - 1) ** 2 + (np.mean(p) / np.mean(y) - 1) ** 2))


def physical(d, z, pipe, sites):
    """Prediksi terstandardisasi -> satuan fisik (m³/s atau mm)."""
    mu, sd = sites.q_level.reindex(d["site"]).to_numpy(), sites.q_spread.reindex(d["site"]).to_numpy()
    return pipe.dec(z, mu, sd)


def truth(d, pipe, sites):
    """Nilai aktual dalam satuan fisik: transformasi dibalik persis, TANPA kalibrasi prediksi."""
    c, pipe.calib = pipe.calib, None
    try: return physical(d, d["y"], pipe, sites)
    finally: pipe.calib = c


def per_site(d, obs, pred):
    """NSE (= R² terhadap rerata sungai itu) dan KGE per sungai."""
    f = pd.DataFrame(dict(site=d["site"], o=obs, p=pred))
    return pd.DataFrame([dict(site=s, **scores(g.o, g.p), KGE=kge(g.o, g.p)) for s, g in f.groupby("site")])
