// Uji: mesin JavaScript (browser) harus memberi angka yang sama dengan mesin Python (pembaruan harian).
// node tests/parity.mjs <folder frontend> <berkas raw json>
import { readFileSync } from "fs"; import { gunzipSync } from "zlib"; import { pathToFileURL } from "url"; import { resolve } from "path";
const [root, rawf] = process.argv.slice(2), J = f => JSON.parse(readFileSync(f)); const { runModels, indicator } = await import(pathToFileURL(resolve(root, "js/model.js")));
const raw = JSON.parse(gunzipSync(readFileSync(rawf))), order = JSON.parse(raw.meta).order, wx = JSON.parse(raw["live:wx"]), fl = JSON.parse(raw["live:flood"]), live = J(root + "/data/live.json"), meta = J(root + "/data/meta.json"), B = J(root + "/data/model.json");
if (JSON.parse(raw["live:cur"])[0].current.time !== live.updated.slice(0, 16)) { console.log("live.json berasal dari data lain. Jalankan dulu: python -m backend.update_live --file data/raw/hydrowatch_raw.json.gz"); process.exit(2); }
const W = { precipitation_sum: "rain", temperature_2m_mean: "temp", relative_humidity_2m_mean: "rh", surface_pressure_mean: "pressure", wind_speed_10m_max: "wind_speed", wind_direction_10m_dominant: "wind_dir", et0_fao_evapotranspiration: "et0", soil_moisture_0_to_7cm_mean: "sm_top" }; let worst = 0, n = 0;
for (const s of meta.sites) { const i = order.indexOf(s.site), l = live.sites[s.site]; if (!l) continue; const d = { time: wx[i].daily.time }; for (const [k, v] of Object.entries(W)) d[v] = wx[i].daily[k]; const m = new Map(fl[i].daily.time.map((t, j) => [t, fl[i].daily.river_discharge[j]])); d.discharge = d.time.map(t => m.get(t));
  const p = runModels(d, l.series.today, s.q_level, s.q_spread, B); for (const k in p) { n++; worst = Math.max(worst, Math.abs(p[k] - l.pred[k]) / Math.max(Math.abs(l.pred[k]), 1)); }
  const e = d.time.indexOf(l.series.today), a = indicator(d.discharge[e], p.discharge, d.rain[e] + d.rain[e - 1] + p.rainfall, d.sm_top[e], s); if (a.level !== l.indicator.level) throw new Error("Indikator berbeda di " + s.river); }
console.log(`${n} prediksi dibandingkan, selisih relatif terbesar ${worst.toExponential(2)}`); if (!n || worst > 2e-3) process.exit(1);
