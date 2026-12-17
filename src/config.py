"""Konfigurasi tunggal HydroWatch Indonesia. Semua skrip membaca nilai dari sini."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("HW_ROOT", Path(__file__).resolve().parents[1]))
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
EXP, MODELS, RES = ROOT / "experiments", ROOT / "models", ROOT / "results"
MET = RES / "metrics"

SEEDS = [42, 7, 2024]                 # seed pertama = run utama (kurva loss & checkpoint)
SPLIT = (0.70, 0.20, 0.10)
# GloFAS v4 reanalisis berakhir Juli 2022. Sesudahnya sumbernya prakiraan, jadi
# seluruh eksperimen memakai 10 tahun periode reanalisis yang homogen.
STUDY_START, STUDY_END = "2012-08-01", "2022-07-31"
TRAIN_STRIDE = 3                      # tiap sungai training diambil 1 dari 3 jendela (data berurutan sangat mirip)

EVAL_SKIP = 60                        # val/test selalu mulai di hari ke-60 agar semua ukuran window dinilai pada tanggal yang sama

# Sungai uji spasial: ditetapkan SEBELUM eksperimen, satu per wilayah, tidak pernah dipakai melatih/memilih model.
HOLDOUT = [3, 15, 22, 30, 35, 37, 41]  # Asahan, Serayu, Kahayan, Konaweha, Benanain, Wae Apu, Maro

WEATHER = {"precipitation_sum": "rain", "temperature_2m_mean": "temp", "relative_humidity_2m_mean": "rh",
           "surface_pressure_mean": "pressure", "wind_speed_10m_max": "wind_speed",
           "wind_direction_10m_dominant": "wind_dir", "et0_fao_evapotranspiration": "et0",
           "soil_moisture_0_to_7cm_mean": "sm_top"}
VALID_RANGE = {"rain": (0, 600), "temp": (5, 40), "rh": (10, 100), "pressure": (700, 1030), "wind_speed": (0, 200),
               "wind_dir": (0, 360), "et0": (0, 15), "sm_top": (0, 0.8), "discharge": (0, 50000)}
TARGETS = {"discharge": dict(unit="m³/s", label="Debit sungai"), "rainfall": dict(unit="mm/hari", label="Curah hujan")}
