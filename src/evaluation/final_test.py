"""PHASE 10: evaluasi akhir pada testing set (dibuka satu kali, setelah model dipilih lewat validation).
   python -m src.evaluation.final_test"""
import json
import joblib, keras, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import config as C
from src.models.engine import export
from src.training.runner import get, predict, evaluate
from src.evaluation.metrics import physical, truth, per_site
import src.models.architectures  # noqa: registrasi lapisan

BLUE, ORANGE = "#0081A7", "#CC5A1E"


def folder(s, key):
    if s["trial"].startswith("H"): return C.EXP / "horizon" / key / f"seed_{s['seed']}"
    return C.EXP / f"trial_{s['trial'][1:].zfill(2)}" / s["target"] / f"seed_{s['seed']}"


def main():
    sel = json.load(open(C.MET / "selected.json")); table, sitewise, bundle = [], [], {}
    (C.RES / "predictions").mkdir(parents=True, exist_ok=True); (C.RES / "plots").mkdir(exist_ok=True)
    for key, s in sel.items():
        t, h = s["target"], s["horizon"]; D, pipe, sites = get(t, s["window"], h); pipe.calib = s["calib"]
        m = keras.models.load_model(folder(s, key) / "best_model.keras")
        bundle[key] = dict(layers=export(m), window=s["window"], residual=bool(s["residual"]), horizon=h, architecture=s["architecture"], trial=s["trial"],
            calib=s["calib"], ym=float(pipe.ym), yd=float(pipe.yd), x_mean=pipe.xs.mean_.round(8).tolist(), x_scale=pipe.xs.scale_.round(8).tolist(), features=pipe.features)
        for sub in ("test", "unseen"):
            d = D[sub]; z = predict(m, d, s["residual"]); o, p = truth(d, pipe, sites), physical(d, z, pipe, sites)
            # persistence pada horizon h: nilai hari terakhir
            cand = {f"{s['architecture']} ({s['trial']})": (z, s["calib"]), "Persistence": (d["last"], None)}
            if h == 1:
                for n in ("Linear_Regression", "Random_Forest"):
                    b = joblib.load(C.MODELS / "baselines" / f"{t}_{n}.joblib"); from src.models.architectures import DEFAULT
                    Db = get(t, DEFAULT["window"], 1)[0][sub]; same = len(Db["y"]) == len(d["y"]); assert same
                    cand[n.replace("_", " ")] = (b["model"].predict(Db["X"][:, -7:].reshape(len(Db["y"]), -1)), b["calib"])
            for n, (zz, sm) in cand.items():
                pipe.calib = sm; table.append(dict(target=t, horizon=h, subset=sub, model=n, n=len(d["y"]), **evaluate(d, zz, pipe, sites)))
            pipe.calib = s["calib"]
            ps = per_site(d, o, p).assign(target=t, horizon=h, subset=sub); pers = per_site(d, o, physical(d, d["last"], pipe, sites) if t == "discharge" else np.clip(np.exp(d["last"] * pipe.yd + pipe.ym) - 1, 0, None))
            sitewise.append(ps.assign(R2_persistence=pers.R2.values))
            pd.DataFrame(dict(site=d["site"], date=d["date"], observed=o, predicted=p, residual=p - o)).to_csv(C.RES / "predictions" / f"{key}_{sub}.csv", index=False, float_format="%.4f")
            if h == 1 and sub == "test": plots(t, o, p)
        keras.Model.save(m, C.MODELS / f"final_{key}.keras")
    T = pd.DataFrame(table); T.to_csv(C.MET / "test_metrics.csv", index=False)
    pd.concat(sitewise).merge(sites.reset_index()[["site", "river", "city", "region"]], on="site").to_csv(C.MET / "test_per_river.csv", index=False)
    json.dump(bundle, open(C.MODELS / "web_bundle.json", "w"), separators=(",", ":")); joblib.dump({k: get(v["target"], v["window"], v["horizon"])[1] for k, v in sel.items()}, C.MODELS / "pipelines.joblib")
    print(T.drop(columns=["MSE"]).round(4).to_string())


def plots(t, o, p):
    u = C.TARGETS[t]["unit"]; fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150); e = p - o; lo = max(min(o.min(), p.min()), .1)
    ax[0].scatter(o, p, s=3, alpha=.25, color=BLUE, lw=0); ax[0].plot([lo, o.max()], [lo, o.max()], color="#333", lw=1)
    ax[0].set(xlabel=f"Aktual ({u})", ylabel=f"Prediksi ({u})", title="Aktual vs prediksi"); ax[1].scatter(p, e, s=3, alpha=.25, color=ORANGE, lw=0); ax[1].axhline(0, color="#333", lw=1)
    ax[1].set(xlabel=f"Prediksi ({u})", ylabel=f"Residual ({u})", title="Residual"); q = np.quantile(np.abs(e), .99); ax[2].hist(e[np.abs(e) < q], bins=60, color=BLUE)
    ax[2].set(xlabel=f"Residual ({u}), 99% tengah", ylabel="Jumlah", title="Distribusi galat")
    if t == "discharge": ax[0].set(xscale="log", yscale="log"); ax[1].set(xscale="log"); ax[1].set_yscale("symlog", linthresh=10)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.RES / "plots" / f"test_{t}.png"); plt.close(fig)


if __name__ == "__main__": main()
