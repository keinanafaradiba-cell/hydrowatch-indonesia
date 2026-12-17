"""Nilai aktual yang dipakai menghitung metrik harus sama dengan data mentah. pytest tests/"""
import numpy as np, pandas as pd, pytest
from src import config as C
from src.preprocessing.windows import datasets, load
from src.evaluation.metrics import truth


@pytest.mark.parametrize("target,col", [("rainfall", "rain"), ("discharge", "discharge")])
@pytest.mark.parametrize("h", [1, 3])
def test_truth_equals_raw(target, col, h):
    D, pipe, sites = datasets(target, 30, h); p = load()[0].set_index(["site", "date"])[col]; pipe.calib = [[-1, 1], [5, 6]]      # kalibrasi sembarang tidak boleh memengaruhi nilai aktual
    for k, d in D.items(): raw = p.loc[list(zip(d["site"], pd.to_datetime(d["date"])))].to_numpy(); assert np.allclose(truth(d, pipe, sites), raw, rtol=1e-3, atol=2e-2), k


def test_no_leakage():
    D, _, _ = datasets("discharge", 60); _, i, _ = load(); s = {k: [pd.Timestamp(x) for x in v] for k, v in i["split"].items()}
    for k in ("train", "validation", "test"): t = pd.to_datetime(D[k]["date"]); assert t.min() - pd.Timedelta(days=60) >= s[k][0] and t.max() <= s[k][1]
    assert not set(D["train"]["site"]) & set(C.HOLDOUT) and not set(D["validation"]["site"]) & set(C.HOLDOUT) and set(D["unseen"]["site"]) == set(C.HOLDOUT)


def test_indicator_counts_both_rain_thresholds():
    from src.evaluation.indicator import indicator
    t = {k: np.float64(v) for k, v in dict(q80=10, q90=20, q95=30, q99=40, r3_90=50, r3_95=60, sm90=.4).items()}
    assert indicator(np.float64(5), 5, np.float64(70), .3, t)["score"] == 2 and indicator(np.float64(45), 45, np.float64(70), .5, t)["score"] == 7 and indicator(1, 1, 0, .1, t)["level"] == "Rendah"
