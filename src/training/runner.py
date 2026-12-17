"""Satu fungsi pelatihan untuk semua eksperimen: early stopping, checkpoint, histori, konfigurasi."""
import json, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import config as C
from src.models.architectures import build, DEFAULT
from src.preprocessing.windows import datasets
from src.evaluation.metrics import scores, physical, truth, per_site
import keras

_cache = {}
def get(target, window, horizon=1):
    k = (target, window, horizon)
    if k not in _cache:
        if len(_cache) > 2: _cache.pop(next(iter(_cache)))
        _cache[k] = datasets(*k)
    return _cache[k]


class Net(keras.Model): pass


def predict(m, d, residual):
    z = m.predict(d["X"], batch_size=2048, verbose=0).ravel()
    return z + d["last"] if residual else z


def evaluate(d, z, pipe, sites):
    o, p = truth(d, pipe, sites), physical(d, z, pipe, sites); s = per_site(d, o, p)
    return {**scores(o, p), "loss": float(np.mean((z - d["y"]) ** 2)), "R2_std": scores(d["y"], z)["R2"],
            "median_NSE": float(s.R2.median()), "median_KGE": float(s.KGE.median())}


def plot_loss(h, best, title, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ax.plot(h.epoch, h.loss, color="#1f6f8b", lw=2, label="Training loss"); ax.plot(h.epoch, h.val_loss, color="#d1495b", lw=2, label="Validation loss")
    ax.axvline(best, color="#555", ls=":", lw=1); ax.plot(best, h.val_loss[best - 1], "o", color="#d1495b", mec="w", ms=8, label=f"Terbaik: epoch {best} ({h.val_loss[best-1]:.4f})")
    ax.set(xlabel="Epoch", ylabel="Loss (MSE, skala standar)", title=title); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def train(tid, arch, target, seed=C.SEEDS[0], horizon=1, folder=None, **over):
    """Testing set TIDAK disentuh di sini; hanya metrik training/validation yang dicatat."""
    p = {**DEFAULT, **over}; D, pipe, sites = get(target, p["window"], horizon); tr, va = D["train"], D["validation"]
    out = (folder or C.EXP / f"trial_{tid[1:].zfill(2)}" / target) / f"seed_{seed}"; out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists(): return json.load(open(out / "summary.json"))
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    m = build(arch, tr["X"].shape[1:], p); off = lambda d: d["y"] - d["last"] if p["residual"] else d["y"]
    cb = [keras.callbacks.EarlyStopping(patience=p["patience"], restore_best_weights=True),
          keras.callbacks.ModelCheckpoint(out / "best_model.keras", save_best_only=True)]
    t = time.time()      # pengacakan hanya urutan batch di dalam training, sesudah pembagian kronologis
    h = m.fit(tr["X"], off(tr), validation_data=(va["X"], off(va)), epochs=p["epochs"], batch_size=p["batch"], callbacks=cb, verbose=0, shuffle=True)
    h = pd.DataFrame(h.history); h.insert(0, "epoch", range(1, len(h) + 1)); best = int(h.val_loss.idxmin()) + 1
    secs = time.time() - t
    if target == "rainfall": pipe.calibrate(predict(m, tr, p["residual"]), tr["y"])      # konversi ke mm, dari training saja
    ev = evaluate(va, predict(m, va, p["residual"]), pipe, sites)
    s = dict(trial=tid, architecture=arch, target=target, seed=seed, horizon=horizon, n_features=tr["X"].shape[2], **{k: p[k] for k in DEFAULT},
             params=int(m.count_params()), n_train=len(tr["y"]), n_val=len(va["y"]), epochs_run=len(h), best_epoch=best,
             early_stopped=len(h) < p["epochs"], best_train_loss=float(h.loss.min()), best_val_loss=float(h.val_loss.min()),
             final_train_loss=float(h.loss.iloc[-1]), final_val_loss=float(h.val_loss.iloc[-1]), seconds=round(secs, 1), calib=pipe.calib,
             **{f"val_{k}": v for k, v in ev.items()})
    h.to_csv(out / "history.csv", index=False); json.dump(s, open(out / "summary.json", "w"), indent=1)
    plot_loss(h, best, f"{tid} {arch}: {C.TARGETS[target]['label']} H+{horizon} (seed {seed})", out / "loss_curve.png")
    print(f"{tid} {arch:20s} {target:9s} H+{horizon} seed{seed} val={s['best_val_loss']:.5f} ep={best}/{len(h)} {secs:.0f}s", flush=True)
    return s
