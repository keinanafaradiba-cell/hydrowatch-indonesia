// Uji alur "cari kota" tanpa internet: Open-Meteo digantikan respons asli yang tersimpan. node tests/live_mock.mjs frontend data/raw/hydrowatch_raw.json.gz
import { readFileSync } from "fs"; import { gunzipSync } from "zlib"; import { pathToFileURL } from "url"; import { resolve } from "path";
const [root, rawf] = process.argv.slice(2), J = f => JSON.parse(readFileSync(f)), raw = JSON.parse(gunzipSync(readFileSync(rawf))), m = JSON.parse(raw.meta), meta = J(root + "/data/meta.json"), live = J(root + "/data/live.json"), B = J(root + "/data/model.json");
const store = {}; globalThis.localStorage = { getItem: k => store[k] ?? null, setItem: (k, v) => store[k] = v }; const RD = Date; globalThis.Date = class extends RD { constructor(...a) { a.length ? super(...a) : super("2026-12-17T05:00:00Z"); } static now() { return RD.parse("2026-12-17T05:00:00Z"); } };
let site; globalThis.fetch = async u => { const q = new URL(u).searchParams, j = m.order.indexOf(site); let r;
  if (u.includes("elevation")) r = { elevation: [10, 12, 9, 11, 10] }; else if (q.has("current")) r = JSON.parse(raw["live:cur"])[j]; else if (u.includes("/forecast")) r = JSON.parse(raw["live:wx"])[j];
  else if (q.has("start_date")) { const L = raw["flood:" + site].trim().split("\n"), h = L.findIndex(x => x.startsWith("time")); const d = L.slice(h + 1).map(x => x.split(",")).filter(x => x[0] >= q.get("start_date") && x[0] <= q.get("end_date")); r = { daily: { time: d.map(x => x[0]), river_discharge: d.map(x => x[1] === "" ? null : +x[1]) } }; }
  else if (q.get("latitude").includes(",")) { const b = m.best[site]; r = q.get("latitude").split(",").map((a, i) => ({ latitude: i === 7 ? b[3] : +a, longitude: i === 7 ? b[4] : 100, daily: { river_discharge: [i === 7 ? 99 : 1, null] } })); } else r = JSON.parse(raw["live:flood"])[j];
  return { ok: true, json: async () => r }; };
const { analyze } = await import(pathToFileURL(resolve(root, "js/live.js"))); let worst = 0;
for (const s of meta.sites) { site = s.site; const x = await analyze(s.lat, s.lon, s.city, meta, B), a = x.live.pred, b = live.sites[s.site].pred; for (const k in a) worst = Math.max(worst, Math.abs(a[k] - b[k]) / Math.max(b[k], 1)); }
console.log(`${meta.sites.length} lokasi lewat alur pencarian, selisih terbesar terhadap pembaruan harian ${worst.toExponential(2)}`); if (worst > .01) process.exit(1);
