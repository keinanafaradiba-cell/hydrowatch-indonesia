"""Ketepatan pada debit tinggi (>= persentil 95 tiap sungai) di data uji. python -m src.evaluation.high_flow"""
import pandas as pd
from src import config as C


def main():
    s = pd.read_csv(C.PROC / "sites.csv").set_index("site"); out = []
    for sub in ("test", "unseen"):
        d = pd.read_csv(C.RES / f"predictions/discharge_{sub}.csv"); d["q95"] = d.site.map(s.q95); d["prev"] = d.groupby("site")["observed"].shift(1); d = d.dropna(); O = d.observed >= d.q95; on = O & (d.prev < d.q95); rel = (d.predicted - d.observed) / d.observed
        for m, c in (("Model terpilih", "predicted"), ("Persistence", "prev")): P = d[c] >= d.q95; out.append(dict(subset=sub, model=m, n_high=int(O.sum()), detected=(P & O).sum() / O.sum(), false_alarm=1 - (P & O).sum() / P.sum(), n_onset=int(on.sum()), onset_detected=(P & on).sum() / on.sum(), median_rel_error_high=(rel if c == "predicted" else (d.prev - d.observed) / d.observed)[O].median()))
    o = pd.DataFrame(out); o.to_csv(C.MET / "high_flow.csv", index=False); print(o.round(3).to_string())


if __name__ == "__main__": main()
