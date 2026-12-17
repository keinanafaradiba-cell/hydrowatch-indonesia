"""Pembaruan harian semua sungai pantauan -> frontend/data/live.json. Dijalankan GitHub Actions terjadwal.
   python -m backend.update_live            (mengambil dari Open-Meteo)
   python -m backend.update_live --file x   (memakai respons tersimpan)"""
import argparse, gzip, json, time
from datetime import datetime, timedelta, timezone
from src import config as C
from backend.predictor import load_assets, frame, site_live

WIB = timezone(timedelta(hours=7)); CUR = "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m,surface_pressure"


def fetch(sites):
    import requests
    loc = dict(latitude=",".join(map(str, sites.lat)), longitude=",".join(map(str, sites.lon)))
    def get(u, **q):
        for k in range(4):
            r = requests.get(u, params={**loc, **q}, timeout=120)
            if r.ok: return r.json()
            time.sleep(65)
        r.raise_for_status()
    fc = "https://api.open-meteo.com/v1/forecast"
    return (get(fc, daily=",".join(C.WEATHER) + ",weather_code", models="ecmwf_ifs025", past_days=92, forecast_days=8, timezone="Asia/Jakarta"),
            get("https://flood-api.open-meteo.com/v1/flood", daily="river_discharge", past_days=92, forecast_days=8, cell_selection="nearest"),
            get(fc, current=CUR, timezone="Asia/Jakarta"))


def main(a):
    sites, bundle = load_assets()
    if a.file:
        raw = json.loads(gzip.decompress(open(a.file, "rb").read())); order = json.loads(raw["meta"])["order"]
        wx, fl, cur = ({i: x for i, x in zip(order, json.loads(raw[f"live:{k}"]))} for k in ("wx", "flood", "cur")); now = next(iter(cur.values()))["current"]["time"] + "+07:00"
    else:
        wx, fl, cur = (dict(zip(sites.index, x)) for x in fetch(sites)); now = datetime.now(WIB).isoformat(timespec="minutes")
    out, bad = {}, []
    for i, t in sites.iterrows():
        try: out[i] = {**site_live(frame(wx[i], fl[i]), now[:10], t.to_dict(), bundle), "current": cur[i]["current"]}
        except Exception as e: bad.append(f"{i}: {e!r}")          # sungai gagal tampil sebagai "tidak ada data", bukan "aman"
    if not out: raise SystemExit(f"Tidak ada lokasi yang berhasil diperbarui: {bad[:3]}")
    p = C.ROOT / "frontend/data/live.json"; p.write_text(json.dumps(dict(updated=now, failed=bad, sites=out), separators=(",", ":"), allow_nan=False)); print(now, len(out), "lokasi;", "gagal:", bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--file"); main(ap.parse_args())
