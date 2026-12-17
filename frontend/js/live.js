// Analisis langsung untuk titik mana pun di Indonesia: ambil data Open-Meteo dari browser pengunjung, jalankan model di sini.
import { runModels, indicator } from "./model.js";
const W = { precipitation_sum: "rain", temperature_2m_mean: "temp", relative_humidity_2m_mean: "rh", surface_pressure_mean: "pressure", wind_speed_10m_max: "wind_speed", wind_direction_10m_dominant: "wind_dir", et0_fao_evapotranspiration: "et0", soil_moisture_0_to_7cm_mean: "sm_top" };
const FLOOD = "https://flood-api.open-meteo.com/v1/flood", FC = "https://api.open-meteo.com/v1/forecast";
async function get(u, q) {
  const r = await fetch(u + "?" + new URLSearchParams(q)), j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(/limit/i.test(j.reason || "") ? `Batas permintaan gratis Open-Meteo untuk jaringan internet Anda tercapai. Coba lagi ${/daily/i.test(j.reason) ? "besok" : /hourly/i.test(j.reason) ? "satu jam lagi" : "satu menit lagi"}, atau pakai jaringan lain.` : "Open-Meteo menolak permintaan: " + (j.reason || r.status));
  return j;
}
export const todayWIB = () => new Date(Date.now() + 7 * 36e5).toISOString().slice(0, 10);
export async function geocode(name) { return (await get("https://geocoding-api.open-meteo.com/v1/search", { name, count: 6, language: "id", countryCode: "ID" })).results || []; }
const quant = (s, p) => { const i = (s.length - 1) * p, a = Math.floor(i); return s[a] + (s[Math.min(a + 1, s.length - 1)] - s[a]) * (i - a); };
const km = (a, b, c, d) => Math.hypot(a - c, (b - d) * Math.cos(a * Math.PI / 180)) * 111.2;
export async function analyze(lat, lon, name, meta, bundle, say = () => {}) {
  const key = `hw1:${lat.toFixed(2)},${lon.toFixed(2)}`; let base = null; try { base = JSON.parse(localStorage.getItem(key)); } catch {}
  const near = [...meta.sites].sort((a, b) => km(lat, lon, a.lat, a.lon) - km(lat, lon, b.lat, b.lon))[0];
  if (!base) {
    say("Mencari alur sungai utama di sekitar titik ini…"); const o = [-.1, -.05, 0, .05, .1], P = o.flatMap(a => o.map(b => [lat + a, lon + b]));
    const s = await get(FLOOD, { latitude: P.map(p => p[0].toFixed(3)).join(), longitude: P.map(p => p[1].toFixed(3)).join(), daily: "river_discharge", past_days: 14, forecast_days: 1, cell_selection: "nearest" });
    const c = s.map(x => ({ lat: x.latitude, lon: x.longitude, q: x.daily.river_discharge.filter(v => v != null) })).filter(x => x.q.length).map(x => ({ ...x, m: x.q.reduce((a, b) => a + b) / x.q.length })).sort((a, b) => b.m - a.m)[0];
    if (!c) throw new Error("GloFAS tidak punya data debit di sekitar titik ini (biasanya laut atau pulau kecil). Pilih titik lain di daratan.");
    say("Menghitung kebiasaan debit sungai ini dari data 2012–2019…");
    const a = meta.study_start, b = meta.info.split.train[1], h = await get(FLOOD, { latitude: c.lat, longitude: c.lon, daily: "river_discharge", start_date: a, end_date: b, cell_selection: "nearest" });
    const q = h.daily.river_discharge.filter(v => v != null), l = q.map(Math.log1p), mu = l.reduce((a, b) => a + b) / l.length, sd = Math.max(Math.sqrt(l.reduce((s, v) => s + (v - mu) ** 2, 0) / (l.length - 1)), 1e-3); q.sort((a, b) => a - b);
    base = { lat: c.lat, lon: c.lon, q_level: mu, q_spread: sd, ...Object.fromEntries([50, 80, 90, 95, 99].map(p => ["q" + p, quant(q, p / 100)])) }; try { localStorage.setItem(key, JSON.stringify(base)); } catch {}
  }
  say("Mengambil cuaca terkini dan menjalankan model…");
  const loc = { latitude: base.lat, longitude: base.lon };
  const [w, f, n, el] = await Promise.all([get(FC, { ...loc, daily: Object.keys(W).join() + ",weather_code", models: "ecmwf_ifs025", past_days: 92, forecast_days: 8, timezone: "Asia/Jakarta" }), get(FLOOD, { ...loc, daily: "river_discharge", past_days: 92, forecast_days: 8, cell_selection: "nearest" }),
    get(FC, { ...loc, current: "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m,surface_pressure", timezone: "Asia/Jakarta" }), get("https://api.open-meteo.com/v1/elevation", { latitude: [0, .005, -.005, 0, 0].map(x => (lat + x).toFixed(4)).join(), longitude: [0, 0, 0, .005, -.005].map(x => (lon + x).toFixed(4)).join() })]);
  const d = { time: w.daily.time }; for (const [k, v] of Object.entries(W)) d[v] = w.daily[k]; const m = new Map(f.daily.time.map((t, i) => [t, f.daily.river_discharge[i]])); d.discharge = d.time.map(t => m.get(t) ?? null);
  for (const k of Object.keys(d)) if (k !== "time") for (let i = 1; i < d[k].length; i++) if (d[k][i] == null) d[k][i] = d[k][i - 1];
  const t = { ...base, r3_90: near.r3_90, r3_95: near.r3_95, sm90: near.sm90 }, today = todayWIB(), e = d.time.indexOf(today), pred = runModels(d, today, t.q_level, t.q_spread, bundle), z = el.elevation;
  const cut = k => d[k].slice(Math.max(e - 59, 0), e + 8), now = Object.fromEntries(["rain", "temp", "rh", "pressure", "wind_speed", "wind_dir", "sm_top", "discharge"].map(k => [k, d[k][e]]));
  return { meta: { site: "titik", river: "Sungai terdekat", city: name, region: "Titik pilihan", role: "custom", elevation: z[0], slope: Math.atan(Math.hypot((z[1] - z[2]) / 1112, (z[3] - z[4]) / (1112 * Math.cos(lat * Math.PI / 180)))) * 180 / Math.PI, ...t, near: near.river + ", " + near.city },
    live: { now, pred, current: n.current, indicator: pred.discharge == null ? null : indicator(now.discharge, pred.discharge, d.rain[e] + d.rain[e - 1] + (pred.rainfall || 0), now.sm_top, t), series: { start: d.time[Math.max(e - 59, 0)], today, rain: cut("rain"), q: cut("discharge"), temp: cut("temp"), rh: cut("rh") } } };
}
