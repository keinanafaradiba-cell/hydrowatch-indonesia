// Mesin model HydroWatch di browser. Padanan persis src/models/engine.py, features.py, dan indicator.py.
const sig = x => 1 / (1 + Math.exp(-x));
const vecMat = (v, M) => { const n = M[0].length, o = new Float64Array(n); for (let i = 0; i < v.length; i++) { const a = v[i], r = M[i]; if (a) for (let j = 0; j < n; j++) o[j] += a * r[j]; } return o; };
const add = (...a) => a[0].map((x, i) => a.reduce((s, v) => s + v[i], 0));
const CELL = {
  SimpleRNN(x, [k, r, b], seq) { let h = new Float64Array(b.length); const H = []; for (const v of x) { h = add(vecMat(v, k), vecMat(h, r), b).map(Math.tanh); H.push(h); } return seq ? H : h; },
  LSTM(x, [k, r, b], seq) { const u = r.length; let h = new Float64Array(u), c = new Float64Array(u); const H = [];
    for (const v of x) { const g = add(vecMat(v, k), vecMat(h, r), b); c = c.map((q, i) => sig(g[u + i]) * q + sig(g[i]) * Math.tanh(g[2 * u + i])); h = c.map((q, i) => sig(g[3 * u + i]) * Math.tanh(q)); H.push(h); } return seq ? H : h; },
  GRU(x, [k, r, b], seq) { const u = r.length; let h = new Float64Array(u); const H = [];
    for (const v of x) { const a = add(vecMat(v, k), b[0]), d = add(vecMat(h, r), b[1]); h = h.map((p, i) => { const z = sig(a[i] + d[i]), q = sig(a[u + i] + d[u + i]); return z * p + (1 - z) * Math.tanh(a[2 * u + i] + q * d[2 * u + i]); }); H.push(h); } return seq ? H : h; }
};
export function forward(layers, x) {
  for (const l of layers) { const w = l.w, t = l.type;
    if (t === "Dense") x = add(vecMat(x, w[0]), w[1]);
    else if (t === "Conv1D") { const K = w[0].length, s = x; x = s.map((_, t) => { let o = Float64Array.from(w[1]); for (let j = 0; j < K; j++) { const q = t - K + 1 + j; if (q >= 0) o = add(o, vecMat(s[q], w[0][j])); } return o.map(v => Math.max(v, 0)); }); }
    else if (t === "MaxPool") { const s = x, n = s.length >> 1; x = Array.from({ length: n }, (_, i) => s[2 * i].map((v, j) => Math.max(v, s[2 * i + 1][j]))); }
    else if (t.startsWith("Bi")) { const f = CELL[t.slice(2)], a = f(x, w.slice(0, 3), l.seq), b = f([...x].reverse(), w.slice(3), l.seq); x = l.seq ? a.map((v, i) => [...v, ...b[b.length - 1 - i]]) : [...a, ...b]; }
    else x = CELL[t](x, w, l.seq); }
  return x[0];
}
const LOG = new Set(["rain", "rain_sum_3", "rain_sum_7", "rain_sum_30", "api"]);
const sum = (a, t, n) => { let s = 0; for (let i = t - n + 1; i <= t; i++) s += a[i]; return s; };
const std = (a, t, n) => { const m = sum(a, t, n) / n; let s = 0; for (let i = t - n + 1; i <= t; i++) s += (a[i] - m) ** 2; return Math.sqrt(s / (n - 1)); };
export const dayOfYear = iso => { const d = new Date(iso + "T00:00Z"); return Math.round((d - Date.UTC(d.getUTCFullYear(), 0, 0)) / 864e5); };
// d: {time, rain, temp, rh, pressure, wind_speed, wind_dir, et0, sm_top, discharge}; t: indeks hari
export function featureRow(d, z, t, mu, sd) {
  const th = d.wind_dir[t] * Math.PI / 180, a = 2 * Math.PI * dayOfYear(d.time[t]) / 365.25; let api = 0; for (let i = 0; i < 30; i++) api += 0.9 ** i * d.rain[t - i];
  return { rain: d.rain[t], rain_sum_3: sum(d.rain, t, 3), rain_sum_7: sum(d.rain, t, 7), rain_sum_30: sum(d.rain, t, 30), api, temp: d.temp[t], rh: d.rh[t],
    pressure_anom: d.pressure[t] - sum(d.pressure, t, 30) / 30, wind_speed: d.wind_speed[t], wind_u: -d.wind_speed[t] * Math.sin(th), wind_v: -d.wind_speed[t] * Math.cos(th),
    et0: d.et0[t], sm_top: d.sm_top[t], q_z: z[t], q_mean_7: sum(z, t, 7) / 7, q_std_7: std(z, t, 7), q_diff_1: z[t] - z[t - 1], q_diff_3: z[t] - z[t - 3],
    doy_sin: Math.sin(a), doy_cos: Math.cos(a), q_level: mu, q_spread: sd };
}
const interp = (v, [x, y]) => { if (v <= x[0]) return y[0]; for (let i = 1; i < x.length; i++) if (v <= x[i]) return y[i - 1] + (y[i] - y[i - 1]) * (v - x[i - 1]) / (x[i] - x[i - 1]); return y.at(-1); };
export function runModels(d, today, mu, sd, bundle) {
  const e = d.time.indexOf(today), z = d.discharge.map(q => (Math.log1p(q) - mu) / sd), out = {};
  for (const [key, b] of Object.entries(bundle)) {
    const X = []; for (let t = e - b.window + 1; t <= e; t++) { const f = featureRow(d, z, t, mu, sd); X.push(b.features.map((c, j) => ((LOG.has(c) ? Math.log1p(Math.max(f[c], 0)) : f[c]) - b.x_mean[j]) / b.x_scale[j])); }
    if (X.flat().some(v => !Number.isFinite(v))) { out[key] = null; continue; }
    let v = forward(b.layers, X) + (b.residual ? z[e] : 0); if (key.startsWith("discharge")) v = z[e] + (b.live_factor ?? 1) * (v - z[e]);
    v = key.startsWith("discharge") ? Math.expm1(v * sd + mu) : interp(v, b.calib); out[key] = Math.max(v, 0);
  } return out;
}
export const LEVELS = ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"];
export function indicator(qNow, qPred, rain3, sm, t) {
  const q = Math.max(qNow, qPred), why = []; let s = ["q80", "q90", "q95", "q99"].filter(k => q >= t[k]).length;
  if (s) why.push(`debit di atas persentil ${[80, 90, 95, 99][s - 1]}`);
  const r = (rain3 >= t.r3_90) + (rain3 >= t.r3_95); if (r) { s += r; why.push(`hujan 3 hari di atas persentil ${r === 1 ? 90 : 95}`); }
  if (sm != null && sm >= t.sm90) { s++; why.push("tanah sangat basah"); }
  if (q >= t.q80 && qPred > 1.25 * qNow) { s++; why.push("debit diprediksi naik lebih dari 25%"); }
  return { score: s, level: LEVELS[s < 2 ? 0 : s < 4 ? 1 : s < 6 ? 2 : 3], reasons: why };
}
