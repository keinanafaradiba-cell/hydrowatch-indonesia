"""PHASE 3-5: QC, integrasi, fitur, seleksi fitur, pembagian kronologis 70/20/10.
   python -m src.preprocessing.prepare"""
import hashlib, json
import pandas as pd
from src import config as C
from src.data_collection.load_raw import load_raw
from src.feature_engineering.features import build_site, flow_stats, select_features


def qc(df, cols):
    rows = []
    for c in cols:
        x, (lo, hi) = df[c], C.VALID_RANGE[c]
        g = df.groupby("site")[c]; q1, q3 = g.transform("quantile", .25), g.transform("quantile", .75)
        rows.append(dict(variable=c, records=len(x), missing=int(x.isna().sum()), out_of_range=int(((x < lo) | (x > hi)).sum()),
            iqr_outlier=int(((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum()),
            min=x.min(), mean=x.mean(), median=x.median(), max=x.max(), std=x.std(), skew=x.skew()))
    return pd.DataFrame(rows)


def calendar(df, name):
    dup = int(df.duplicated(["site", "time"]).sum())
    gap = sum(len(pd.date_range(g.time.min(), g.time.max()).difference(pd.DatetimeIndex(g.time))) for _, g in df.groupby("site"))
    return dict(dataset=name, records=len(df), sites=int(df.site.nunique()), duplicates=dup, missing_dates=gap,
                start=str(df.time.min().date()), end=str(df.time.max().date()))


def split_dates(days):
    n = len(days); a = round(n * C.SPLIT[0]); b = a + round(n * C.SPLIT[1])
    return {"train": (days[0], days[a - 1]), "validation": (days[a], days[b - 1]), "test": (days[b], days[-1])}


def main():
    for p in (C.MET, C.PROC, C.MODELS): p.mkdir(parents=True, exist_ok=True)
    sites, w, f, retrieved = load_raw()
    wcols = list(C.WEATHER.values()); inside = lambda d: d[(d.time >= C.STUDY_START) & (d.time <= C.STUDY_END)]
    cal = [calendar(w, "Cuaca (ERA5-Seamless)"), calendar(f, "Debit (GloFAS v4)")]
    before = pd.concat([qc(w, wcols), qc(inside(f), ["discharge"])])
    d = pd.merge(inside(w).drop_duplicates(["site", "time"]), inside(f).drop_duplicates(["site", "time"]), on=["site", "time"], how="outer")
    # di luar rentang fisik -> hilang. Pencilan IQR DIPERTAHANKAN: itulah kejadian ekstrem yang ingin dipelajari
    for c in wcols + ["discharge"]: d[c] = d[c].where(d[c].between(*C.VALID_RANGE[c]))
    days = pd.date_range(C.STUDY_START, C.STUDY_END); warm = days[30:]      # 30 hari awal = pemanasan fitur rolling
    s = split_dates(warm); out, clean = [], []
    for i, r in sites.iterrows():
        g = d[d.site == r.site].set_index("time").drop(columns="site").reindex(days).ffill(limit=3)   # pengisian kausal
        mu, sd = flow_stats(g.loc[:s["train"][1], "discharge"]); sites.loc[i, ["q_level", "q_spread"]] = mu, sd
        x = build_site(g, mu, sd).join(g[["discharge"]]); x["site"] = r.site
        x["y_discharge"], x["y_rainfall"] = x["q_z"].shift(-1), x["rain"].shift(-1)
        out.append(x.loc[warm]); clean.append(g.assign(site=r.site).rename_axis("time").reset_index())
        for q in (50, 80, 90, 95, 99): sites.loc[i, f"q{q}"] = g.loc[:s["train"][1], "discharge"].quantile(q / 100)
        for q in (90, 95, 99): sites.loc[i, f"r3_{q}"] = x.loc[:s["train"][1], "rain_sum_3"].quantile(q / 100)
        sites.loc[i, "sm90"] = g.loc[:s["train"][1], "sm_top"].quantile(.9)
    # sungai uji hanya punya cuaca di periode uji: ambang hujan & tanah dipinjam dari sungai training terdekat
    cols = ["r3_90", "r3_95", "r3_99", "sm90"]; ref = sites[sites.role == "train"]; sites["threshold_from"] = sites.site
    for i, r in sites[sites[cols].isna().any(axis=1)].iterrows():
        j = ((ref.lat - r.lat) ** 2 + (ref.lon - r.lon) ** 2).idxmin(); sites.loc[i, cols] = ref.loc[j, cols]; sites.loc[i, "threshold_from"] = ref.loc[j, "site"]
    p, clean = pd.concat(out).rename_axis("date").reset_index(), pd.concat(clean)
    tr = p[(p.date <= s["train"][1]) & ~p.site.isin(C.HOLDOUT)]
    keep, rep = select_features(tr)
    p.to_parquet(C.PROC / "panel.parquet"); clean.to_parquet(C.PROC / "clean_daily.parquet")
    for k, (a, b) in s.items():
        z = C.ROOT / "data" / k; z.mkdir(parents=True, exist_ok=True)
        p[(p.date >= a) & (p.date <= b) & ~p.site.isin(C.HOLDOUT)].to_csv(z / f"{k}.csv.gz", index=False, float_format="%.5g")
    p[(p.date >= s["test"][0]) & p.site.isin(C.HOLDOUT)].to_csv(C.ROOT / "data/test/test_unseen_rivers.csv.gz", index=False, float_format="%.5g")
    before.to_csv(C.MET / "qc_before.csv", index=False); qc(clean, wcols + ["discharge"]).to_csv(C.MET / "qc_after.csv", index=False)
    rep.to_csv(C.MET / "feature_selection.csv", index=False); sites.to_csv(C.PROC / "sites.csv", index=False)
    raw = C.RAW / "hydrowatch_raw.json.gz"
    json.dump(dict(features=keep, split={k: [str(x.date()) for x in v] for k, v in s.items()},
        days={k: (v[1] - v[0]).days + 1 for k, v in s.items()}, calendar=cal, retrieved=retrieved,
        sha256=hashlib.sha256(raw.read_bytes()).hexdigest(), n_sites=len(sites), n_train_sites=int((sites.role == "train").sum()),
        missing_after=int(p[keep].isna().sum().sum())), open(C.PROC / "dataset_info.json", "w"), indent=1)
    print(pd.DataFrame(cal).to_string(), "\n", before.round(3).to_string(), "\n", s, "\n", len(keep), keep)


if __name__ == "__main__": main()
