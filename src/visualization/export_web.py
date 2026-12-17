"""Susun semua data website dari hasil eksperimen asli (tidak ada angka yang ditulis tangan).
   python -m src.visualization.export_web"""
import gzip, json, shutil
import numpy as np, pandas as pd
from src import config as C
from src.feature_engineering.features import FEATURES

OUT = C.ROOT / "frontend/data"


def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(f"{o:.6g}")
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
def save(name, o):
    p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(clean(o), separators=(",", ":"), allow_nan=False)); print(name, p.stat().st_size // 1024, "KB")
def rec(f, **k): return pd.read_csv(C.MET / f, **k).to_dict("records")
def arr(s, d=3): return [None if pd.isna(v) else round(float(v), d) for v in s]


def main():
    info = json.load(open(C.PROC / "dataset_info.json")); sites = pd.read_csv(C.PROC / "sites.csv")
    p = pd.read_parquet(C.PROC / "panel.parquet"); daily = pd.read_parquet(C.PROC / "clean_daily.parquet")
    save("meta.json", dict(study_start=C.STUDY_START, operational=rec("operational.csv"), info=info, sites=sites.to_dict("records"), qc_before=rec("qc_before.csv"), qc_after=rec("qc_after.csv"),
        selection=rec("feature_selection.csv"), selected=json.load(open(C.MET / "selected.json"))))
    shutil.copy(C.MODELS / "web_bundle.json", OUT / "model.json")
    S = pd.read_csv(C.ROOT / "experiment_summary.csv"); rows = []
    for r in S.to_dict("records"):
        h = pd.read_csv(C.EXP / f"trial_{r['trial'][1:].zfill(2)}" / r["target"] / f"seed_{r['seed']}" / "history.csv"); rows.append({**r, "loss": arr(h.loss, 5), "val_loss": arr(h.val_loss, 5)})
    save("trials.json", dict(rows=rows, ranking=rec("ranking_validation.csv"), baseline=rec("baseline_validation.csv"), tuning=rec("tuning.csv")))
    R = pd.read_csv(C.MET / "test_per_river.csv"); hist, scat = {}, {}
    for t in C.TARGETS:
        for sub in ("test", "unseen"):
            f = C.RES / "predictions" / f"{t}_{sub}.csv"; d = pd.read_csv(f)
            e = np.log1p(d.predicted) - np.log1p(d.observed) if t == "discharge" else d.residual
            q = np.quantile(np.abs(e), .995); c, b = np.histogram(e[np.abs(e) <= q], 50); hist[f"{t}_{sub}"] = dict(count=c.tolist(), edge=b.tolist())
            z = d.sample(min(1500, len(d)), random_state=42); scat[f"{t}_{sub}"] = dict(o=z.observed.tolist(), p=z.predicted.tolist(), s=z.site.tolist())
    save("evaluation.json", dict(metrics=rec("test_metrics.csv"), rivers=R.to_dict("records"), residual=hist, scatter=scat))
    a, b = info["split"]["train"]; tr = p[(p.date <= b) & ~p.site.isin(C.HOLDOUT)]; cols = info["features"] + ["y_discharge", "y_rainfall"]
    m = daily.assign(month=daily.time.dt.month); clim = {}
    for s, g in m.groupby("site"):
        y = g.dropna(subset=["rain"]); ny = len(y) / 365.25
        clim[s] = dict(rain=arr(y.groupby("month").rain.sum().reindex(range(1, 13)) / ny, 1), q=arr(g.groupby("month").discharge.mean().reindex(range(1, 13)), 1))
    dist = {}
    for t, c in (("discharge", "q_z"), ("rainfall", "rain")):
        edge = np.linspace(-3.5, 4, 46) if t == "discharge" else np.r_[0, .1, 1, 2, 5, 10, 20, 50, 100, 600]
        dist[t] = dict(edge=edge, **{k: np.histogram(p[(p.date >= x) & (p.date <= y) & ~p.site.isin(C.HOLDOUT)][c].dropna(), edge)[0].tolist() for k, (x, y) in info["split"].items()})
    dist = {t: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in d.items()} for t, d in dist.items()}
    save("eda.json", dict(corr=dict(cols=cols, z=tr[cols].corr(method="spearman").round(3).values.tolist()), climatology=clim, distribution=dist, features=FEATURES))
    for s, g in daily.groupby("site"):
        pr = {}
        for t in C.TARGETS:
            for sub in ("test", "unseen"):
                d = pd.read_csv(C.RES / "predictions" / f"{t}_{sub}.csv"); d = d[d.site == s]
                if len(d): pr[t] = dict(date=d.date.str[:10].tolist(), o=arr(d.observed, 2), p=arr(d.predicted, 2))
        save(f"river/{s}.json", dict(start=str(g.time.min().date()), rain=arr(g.rain, 1), q=arr(g.discharge, 2), temp=arr(g.temp, 1), rh=arr(g.rh, 0), pred=pr))
    dl = OUT / "download"; dl.mkdir(exist_ok=True)
    daily.merge(sites[["site", "river", "city", "region"]], on="site").to_csv(dl / "hydrowatch_harian.csv.gz", index=False, float_format="%.4g")
    for f in ("test_metrics.csv", "test_per_river.csv", "tuning.csv", "ranking_validation.csv", "baseline_validation.csv", "feature_selection.csv"): shutil.copy(C.MET / f, dl)
    shutil.copy(C.ROOT / "experiment_summary.csv", dl); sites.to_csv(dl / "daftar_sungai.csv", index=False)
    pd.concat([pd.read_csv(C.RES / "predictions" / f"{t}_{s}.csv").assign(target=t, subset=s) for t in C.TARGETS for s in ("test", "unseen")]).to_csv(dl / "prediksi_testing.csv", index=False)


if __name__ == "__main__": main()
