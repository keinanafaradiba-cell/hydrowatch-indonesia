"""Baca paket data mentah Open-Meteo (data/raw/hydrowatch_raw.json.gz): teks CSV asli per lokasi, tanpa perubahan."""
import gzip, io, json, re
import numpy as np, pandas as pd
from src import config as C


def parse(text):
    head, body = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip(), maxsplit=1)
    meta, df = pd.read_csv(io.StringIO(head)).iloc[0].to_dict(), pd.read_csv(io.StringIO(body))
    df.columns = [re.sub(r" \(.*\)$", "", c) for c in df.columns]
    return meta, df.assign(time=pd.to_datetime(df["time"]))


def load_raw():
    """(sites, weather panjang, debit panjang). Hanya sungai yang kedua datanya lengkap terunduh."""
    p = C.RAW / "hydrowatch_raw.json.gz"
    if not p.exists(): raise FileNotFoundError(f"{p} belum ada. Lihat README bagian Data.")
    raw = json.loads(gzip.decompress(p.read_bytes())); m = json.loads(raw["meta"])
    el = json.loads(raw.get("elev", "[]")); sites, W, F = [], [], []
    for j, i in enumerate(m["order"]):
        if f"wx:{i}" not in raw or f"flood:{i}" not in raw: continue
        (mw, w), (mf, f) = parse(raw[f"wx:{i}"]), parse(raw[f"flood:{i}"])
        river, city, island = m["sites"][i][:3]
        sites.append(dict(site=i, river=river, city=city, region=island, lat=m["best"][i][3], lon=m["best"][i][4],
                          elevation=mw["elevation"], wx_lat=mw["latitude"], wx_lon=mw["longitude"],
                          role="holdout" if i in C.HOLDOUT else "train"))
        if el:     # DEM Copernicus 90 m: titik pusat, utara, selatan, timur, barat (jarak 0,005 derajat)
            z = el[5 * j:5 * j + 5]; ew = 1112 * np.cos(np.deg2rad(sites[-1]["lat"]))
            sites[-1].update(elevation=z[0], slope=float(np.degrees(np.arctan(np.hypot((z[1] - z[2]) / 1112, (z[3] - z[4]) / ew)))))
        W.append(w.rename(columns=C.WEATHER).assign(site=i)); F.append(f.rename(columns={"river_discharge": "discharge"}).assign(site=i))
    return pd.DataFrame(sites).sort_values("site").reset_index(drop=True), pd.concat(W), pd.concat(F), m["retrieved"]
