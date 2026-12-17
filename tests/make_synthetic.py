"""DATA SINTETIS khusus uji teknis kode. BUKAN data penelitian. python tests/make_synthetic.py <folder_sementara>"""
import sys, gzip, json
from pathlib import Path
import numpy as np, pandas as pd
root = Path(sys.argv[1]) / "data/raw"; root.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
dw, df = pd.date_range("2012-08-01", "2022-07-31"), pd.date_range("2012-08-01", "2026-12-15"); R = {}; order = [0, 1, 2, 3, 15, 18, 20, 22]
for i in order:
    n = len(df); s = np.cos(2 * np.pi * (df.day_of_year - 20) / 365); r = rng.gamma(.5, 1, n) * np.clip(9 + 8 * s, .3, None); q = np.zeros(n); q[0] = 50
    for t in range(1, n): q[t] = .93 * q[t - 1] + (i + 1) * (.5 * r[t - 1] + .3 * r[t]) + .2
    H = "latitude,longitude,elevation\n-7.1,112.0,33.0\n\n"; m = len(dw)
    W = pd.DataFrame({"time": dw.date, "precipitation_sum (mm)": r[:m].round(2), "temperature_2m_mean (°C)": (27 - s[:m]).round(1), "relative_humidity_2m_mean (%)": (75 + 10 * s[:m]).round(), "surface_pressure_mean (hPa)": (1008 + rng.normal(0, 1, m)).round(1),
        "wind_speed_10m_max (km/h)": rng.gamma(5, 3, m).round(1), "wind_direction_10m_dominant (°)": rng.integers(0, 360, m), "et0_fao_evapotranspiration (mm)": (4.5 - s[:m]).round(2), "soil_moisture_0_to_7cm_mean (m³/m³)": (.3 + .1 * s[:m]).round(3)})
    R[f"wx:{i}"], R[f"flood:{i}"] = H + W.to_csv(index=False), H + pd.DataFrame({"time": df.date, "river_discharge (m³/s)": q.round(2)}).to_csv(index=False)
live = pd.date_range("2026-09-16", "2026-12-24"); n = len(live); L = {"wx": [], "flood": [], "cur": []}
for i in order:
    r = rng.gamma(.5, 12, n); q = 60 * (i + 1) + np.convolve(r, .9 ** np.arange(30))[:n] * (i + 1)
    v = [r, 27 + rng.normal(0, 1, n), 80 + rng.normal(0, 4, n), 1008 + rng.normal(0, 1, n), rng.gamma(5, 3, n), rng.integers(0, 360, n), rng.normal(4, .3, n), rng.normal(.35, .02, n)]
    k = ["precipitation_sum", "temperature_2m_mean", "relative_humidity_2m_mean", "surface_pressure_mean", "wind_speed_10m_max", "wind_direction_10m_dominant", "et0_fao_evapotranspiration", "soil_moisture_0_to_7cm_mean"]
    t = [str(x.date()) for x in live]; L["wx"].append(dict(daily=dict(time=t, **{a: np.round(b.astype(float), 2).tolist() for a, b in zip(k, v)}))); L["flood"].append(dict(daily=dict(time=t, river_discharge=q.round(2).tolist())))
    L["cur"].append(dict(current=dict(time="2026-12-17T12:00", temperature_2m=31.2, relative_humidity_2m=70, precipitation=0, weather_code=61, wind_speed_10m=8, surface_pressure=1007)))
for k, v in L.items(): R["live:" + k] = json.dumps(v)
R["meta"] = json.dumps(dict(retrieved="SINTETIS", order=order, sites=[[f"Uji {i}", f"Kota {i}", "Uji", 0, 0] for i in range(44)], best=[[i, "", "", -7.1, 112.0, 1, 1] for i in range(44)]))
(root / "hydrowatch_raw.json.gz").write_bytes(gzip.compress(json.dumps(R).encode()))
