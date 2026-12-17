# HydroWatch Indonesia

Pemantauan cuaca, prediksi curah hujan dan debit sungai (H+1, H+3, H+7), serta indikator potensi banjir untuk seluruh Indonesia. Satu model deep learning regional dilatih pada banyak sungai, lalu dijalankan di situs statis.

> Debit berasal dari **simulasi GloFAS v4**, bukan pengukuran lapangan. Indikator potensi banjir **belum divalidasi** dengan kejadian banjir dan bukan peringatan resmi.

## Cara kerja singkat

```
Open-Meteo (ERA5, GloFAS) -> data/raw -> prepare -> run_experiments -> final_test -> export_web -> frontend/
                                                                                 update_live (tiap hari, GitHub Actions) -> frontend/data/live.json
```

| Folder | Isi |
|---|---|
| `data/raw` | Respons asli Open-Meteo, tidak diubah (`hydrowatch_raw.json.gz`) |
| `data/train`, `validation`, `test` | Hasil pembagian kronologis 70/20/10 dan sungai uji lokasi baru |
| `src` | Pipeline penelitian |
| `experiments` | Histori, konfigurasi, dan kurva loss tiap trial, tuning, dan horizon |
| `results` | Metrik, prediksi, dan grafik |
| `models` | Model final (`.keras`), scaler, dan bobot untuk web |
| `frontend` | Situs (HTML, CSS, JavaScript tanpa proses build) |
| `backend` | Pembaruan harian dan API opsional |
| `experiment_summary.csv` | Semua run trial |

## Menjalankan situs di komputer sendiri (Windows)

```bat
cd HydroWatch
python -m http.server 8080 --directory frontend
```

Buka http://localhost:8080. Jangan membuka `index.html` dengan klik ganda, karena browser memblokir pemuatan data dari `file://`.

## Mengulang penelitian dari awal

Butuh Python 3.13. Pelatihan lengkap (86 model) memakan sekitar 5 jam di satu inti CPU. Dua target bisa dilatih bersamaan di dua jendela terminal dengan menambahkan `discharge` atau `rainfall` di belakang perintahnya, lalu tutup dengan perintah tanpa argumen.

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.preprocessing.prepare
python -m src.training.run_experiments
python -m src.evaluation.final_test
python -m src.evaluation.high_flow
python -m src.evaluation.operational_check
python -m src.visualization.export_web
python -m backend.update_live
python -m src.visualization.report_figures
```

Trial yang sudah punya `summary.json` dilewati. Hapus folder trial itu untuk melatih ulang.
Seed: 42, 7, 2024. Hasil dapat berbeda di desimal akhir antarprosesor.

## Menerbitkan ke internet (gratis, GitHub Pages)

1. Buat repositori **publik** kosong di https://github.com/new, misalnya `hydrowatch-indonesia`.
2. Jalankan:
   ```bat
   git init -b main
   git add .
   git commit -m "HydroWatch Indonesia"
   git remote add origin https://github.com/NAMA_ANDA/hydrowatch-indonesia.git
   git push -u origin main
   ```
3. Di repositori, buka **Settings > Pages** dan pilih **Source: GitHub Actions**.
4. Buka tab **Actions**, pilih *Perbarui data dan terbitkan situs*, lalu **Run workflow**.
5. Situs terbit di `https://NAMA_ANDA.github.io/hydrowatch-indonesia/`.

Data diperbarui otomatis pukul 06.20 dan 15.20 WIB. Tidak ada API key yang dipakai.

## Memeriksa hasil penerbitan

- Buka alamatnya dari ponsel dengan data seluler. Halaman Ringkasan harus menampilkan tanggal hari ini.
- Cari satu kota yang bukan sungai pantauan. Model berjalan di browser dalam beberapa detik.

## API opsional

`uvicorn backend.api:app --host 0.0.0.0 --port 8000`, lalu `/api/health`, `/api/rivers`, `/api/rivers/{id}`, dan dokumentasi di `/docs`.

## Masalah umum

| Gejala | Penyebab dan solusi |
|---|---|
| "Batas permintaan Open-Meteo tercapai" | Kuota gratis 600 per menit. Tunggu satu menit. |
| Halaman hanya bertuliskan "Memuat data" | `index.html` dibuka langsung. Pakai perintah `http.server` di atas. |
| Actions gagal di langkah Pages | Source di Settings > Pages belum diset ke GitHub Actions. |
| Tanggal di Ringkasan lama | Pembaruan terjadwal gagal. Lihat log Actions, lalu Run workflow. GitHub juga menonaktifkan jadwal setelah 60 hari tanpa aktivitas repositori. |

## Pengujian

```
python -m pytest tests    metrik, kebocoran data, dan aturan indikator
python tests/make_synthetic.py <folder sementara>    data sintetis, hanya untuk uji kode
node tests/live_mock.mjs frontend data/raw/hydrowatch_raw.json.gz    alur pencarian kota
node tests/parity.mjs frontend data/raw/hydrowatch_raw.json.gz    JavaScript = Python
python tests/shoot.py frontend <folder>    buka semua halaman di Chromium
```

## Hasil utama

| | Debit H+1 (NSE median) | Hujan H+1 (R²) |
|---|---|---|
| Model terpilih, tahun uji | 0,966 | 0,21 |
| Mengulang nilai hari ini | 0,934 | −0,33 |
| Model terpilih, sungai baru | 0,972 | 0,17 |

Dengan masukan langsung, debit H+1 hanya setara dengan mengulang nilai hari ini. Keunggulannya ada pada H+3 (16%) dan H+7 (20%). Lihat `results/metrics/operational.csv`.

Laporan penelitian (BAB I–V) tidak disertakan di repositori ini.

## Lisensi data

Open-Meteo (CC BY 4.0), ERA5 dan GloFAS (Copernicus), batas provinsi Natural Earth (domain publik), peta OpenStreetMap.
