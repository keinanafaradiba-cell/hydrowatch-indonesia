"""PHASE 6-8: baseline, 8 arsitektur x 3 seed x 2 target, lalu random search.
   python -m src.training.run_experiments             semua, berurutan
   python -m src.training.run_experiments discharge   satu target saja (bisa dijalankan paralel; tutup dengan perintah tanpa argumen)"""
import json, random, sys
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from src import config as C
from src.models.architectures import DL, DEFAULT
from src.training.runner import get, train, evaluate

SPACE = dict(units=[32, 64, 128], layers=[1, 2], filters=[32, 64, 128], kernel=[2, 3, 5], dropout=[0.1, 0.2, 0.3, 0.5], lr=[1e-4, 5e-4, 1e-3, 5e-3],
             batch=[64, 128, 256], optimizer=["adam", "rmsprop"], window=[14, 30, 60], residual=[False, True])
N_TUNE = 14


def baselines(target):
    D, pipe, sites = get(target, DEFAULT["window"]); tr, va = D["train"], D["validation"]; rows = []
    flat = lambda d: d["X"][:, -7:].reshape(len(d["y"]), -1)        # 7 hari terakhir sebagai fitur lag
    out = C.MODELS / "baselines"; out.mkdir(parents=True, exist_ok=True)
    pipe.calib = None; rows.append(dict(model="Persistence", **evaluate(va, va["last"], pipe, sites)))
    for name, m in (("Linear Regression", LinearRegression()), ("Random Forest", RandomForestRegressor(200, min_samples_leaf=5, max_features=.33, n_jobs=-1, random_state=42))):
        m.fit(flat(tr), tr["y"])
        if target == "rainfall": pipe.calibrate(cross_val_predict(m, flat(tr), tr["y"], cv=KFold(5)) if "Forest" in name else m.predict(flat(tr)), tr["y"])
        rows.append(dict(model=name, **evaluate(va, m.predict(flat(va)), pipe, sites)))
        joblib.dump(dict(model=m, calib=pipe.calib), out / f"{target}_{name.replace(' ', '_')}.joblib", compress=3)
    r = pd.DataFrame(rows).assign(target=target); print(r.round(4).to_string(), flush=True); return r


def main(only=None):
    C.MET.mkdir(parents=True, exist_ok=True); rows = []; targets = [only] if only else list(C.TARGETS)
    if not only: pd.concat([baselines(t) for t in targets]).to_csv(C.MET / "baseline_validation.csv", index=False)
    for t in targets:
        for i, a in enumerate(DL, 1):
            for s in C.SEEDS: rows.append(train(f"T{i}", a, t, s))
    S = pd.DataFrame(rows); tune = []
    for t in targets:         # tuning pada DUA arsitektur terbaik menurut rerata validation loss 3 seed
        rng = random.Random(42); top = S[S.target == t].groupby("architecture").best_val_loss.mean().nsmallest(2).index.tolist(); seen = set()
        while len(seen) < N_TUNE:
            a = top[len(seen) % 2]; p = {k: rng.choice(v) for k, v in SPACE.items()}
            if t == "rainfall": p["residual"] = False
            if not a.startswith("CNN"): p["filters"], p["kernel"] = DEFAULT["filters"], DEFAULT["kernel"]
            key = (a, *p.values())
            if key in seen: continue
            seen.add(key); n = len(seen)
            tune.append(dict(config=f"C{n}", **train(f"T9", a, t, folder=C.EXP / "tuning" / t / f"C{n:02d}", **p)))
        best = min([x for x in tune if x["target"] == t], key=lambda x: x["best_val_loss"])
        p = {k: best[k] for k in DEFAULT}
        for s in C.SEEDS: rows.append(train("T9", best["architecture"], t, s, **p))
    S = pd.DataFrame(rows).drop(columns="calib")
    if not only: S.to_csv(C.ROOT / "experiment_summary.csv", index=False); pd.DataFrame(tune).to_csv(C.MET / "tuning.csv", index=False)
    g = S.groupby(["target", "trial", "architecture"]).agg(val_loss_mean=("best_val_loss", "mean"), val_loss_std=("best_val_loss", "std"),
        params=("params", "first"), seconds=("seconds", "mean"), val_MAE=("val_MAE", "mean"), val_RMSE=("val_RMSE", "mean"), val_R2=("val_R2", "mean"),
        val_median_NSE=("val_median_NSE", "mean")).reset_index().sort_values(["target", "val_loss_mean"])
    g["rank"] = g.groupby("target").val_loss_mean.rank().astype(int)
    if not only: g.to_csv(C.MET / "ranking_validation.csv", index=False)
    sel = {}                  # model final = trial dengan rerata validation loss terendah; seed terbaiknya yang dipasang
    for t in targets:
        tid = g[g.target == t].iloc[0].trial; x = S[(S.target == t) & (S.trial == tid)].sort_values("best_val_loss").iloc[0]
        sel[t] = next(r for r in rows if (r["target"], r["trial"], r["seed"]) == (t, tid, x.seed))
        for h in (3, 7): sel[f"{t}_h{h}"] = train("H%d" % h, x.architecture, t, int(x.seed), h, folder=C.EXP / "horizon" / f"{t}_h{h}", **{k: sel[t][k] for k in DEFAULT})
    if not only: json.dump(sel, open(C.MET / "selected.json", "w"), indent=1)
    print(g.round(5).to_string())


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else None)
