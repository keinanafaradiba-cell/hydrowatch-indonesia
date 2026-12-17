"""Fitur turunan per lokasi. Semuanya kausal (hari t hanya memakai data <= t) dan tidak bergantung
pada satuan absolut sungai, sehingga model yang sama dapat dipakai di lokasi mana pun di Indonesia."""
import numpy as np, pandas as pd

LOG = ("rain", "rain_sum_3", "rain_sum_7", "rain_sum_30", "api")     # miring kanan -> log1p
FEATURES = {   # fitur: alasan ilmiah
 "rain": "Masukan air harian dan intensitas hujan", "rain_sum_3": "Hujan kumulatif pembentuk limpasan kejadian",
 "rain_sum_7": "Hujan kumulatif mingguan", "rain_sum_30": "Kebasahan musiman",
 "api": "Antecedent Precipitation Index (k=0,9): kondisi basah awal DAS",
 "temp": "Keadaan termal dan konveksi", "rh": "Ketersediaan uap air untuk hujan",
 "pressure_anom": "Anomali tekanan terhadap rata-rata 30 hari: gangguan sinoptik",
 "wind_speed": "Kekuatan aliran permukaan", "wind_u": "Komponen zonal: monsun barat/timur", "wind_v": "Komponen meridional",
 "et0": "Kehilangan air ke atmosfer", "sm_top": "Kapasitas infiltrasi tersisa",
 "q_z": "Debit sebelumnya (memori aliran), distandardisasi per sungai", "q_mean_7": "Aliran dasar mingguan",
 "q_std_7": "Variabilitas debit mingguan", "q_diff_1": "Arah hidrograf: naik atau resesi", "q_diff_3": "Tren debit 3 hari",
 "doy_sin": "Siklus musiman", "doy_cos": "Siklus musiman",
 "q_level": "Ukuran sungai (rerata log debit): sungai besar merespons lebih lambat",
 "q_spread": "Sifat flashy sungai (simpangan log debit)"}


def flow_stats(q_train):
    """Rerata & simpangan log debit satu sungai. Dihitung dari periode training saja."""
    l = np.log1p(q_train.dropna()); return float(l.mean()), float(max(l.std(), 1e-3))


def build_site(d, mu, sd, k=0.9):
    """d: DataFrame berindeks tanggal dengan kolom cuaca + discharge untuk satu lokasi."""
    f = pd.DataFrame(index=d.index); r = d["rain"]
    f["rain"] = r
    for n in (3, 7, 30): f[f"rain_sum_{n}"] = r.rolling(n).sum()
    w = k ** np.arange(30); f["api"] = sum(w[i] * r.shift(i) for i in range(30))
    f["temp"], f["rh"] = d["temp"], d["rh"]
    f["pressure_anom"] = d["pressure"] - d["pressure"].rolling(30).mean()
    th = np.deg2rad(d["wind_dir"]); f["wind_speed"] = d["wind_speed"]
    f["wind_u"], f["wind_v"] = -d["wind_speed"] * np.sin(th), -d["wind_speed"] * np.cos(th)
    f["et0"], f["sm_top"] = d["et0"], d["sm_top"]
    z = (np.log1p(d["discharge"]) - mu) / sd
    f["q_z"], f["q_mean_7"], f["q_std_7"] = z, z.rolling(7).mean(), z.rolling(7).std()
    f["q_diff_1"], f["q_diff_3"] = z.diff(), z.diff(3)
    a = 2 * np.pi * d.index.dayofyear.to_numpy() / 365.25
    f["doy_sin"], f["doy_cos"] = np.sin(a), np.cos(a)
    f["q_level"], f["q_spread"] = mu, sd
    return f


def select_features(train, limit=0.97, protect=("q_z", "rain", "doy_sin", "doy_cos", "q_level", "q_spread")):
    """Buang fitur redundan (|Spearman| > limit), dihitung pada data TRAINING saja."""
    corr = train[list(FEATURES)].corr(method="spearman").abs(); keep, rows = [], []
    for c in list(protect) + [x for x in FEATURES if x not in protect]:
        rival = corr.loc[c, keep].idxmax() if keep else None
        rho = corr.loc[c, rival] if rival else np.nan; bad = rival is not None and rho > limit and c not in protect
        rows.append(dict(feature=c, kept=not bad, closest=rival or "", rho_closest=rho,
                         rho_discharge_next=train[c].corr(train["y_discharge"], method="spearman"),
                         rho_rain_next=train[c].corr(train["y_rainfall"], method="spearman"), reason=FEATURES[c]))
        if not bad: keep.append(c)
    return keep, pd.DataFrame(rows)
