---
title: Dashboard Keuangan Saham IDX
emoji: 📊
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
---

# Dashboard Keuangan dengan Gradio

Dashboard interaktif untuk saham IDX (data lokal: **BBCA** dan **GOTO**): KPI keuangan, candlestick, prediksi arah harga hari berikutnya dengan **Logistic Regression, KNN, dan Random Forest**, perbandingan dengan baseline, simulasi backtest, dan faktor penting. Dibuat untuk UAS Lab Teknologi Keuangan (Universitas Diponegoro).

![KPI](screenshots/01_kpi_bbca.png)

## Fitur (7 tab)
| Tab | Isi |
|---|---|
| Ringkasan KPI | Kartu KPI (return, volatilitas, drawdown, volume), candlestick + MA, volume, drawdown |
| Prediksi | Arah harga hari berikutnya, probabilitas tiap model, catatan vs baseline |
| Perbandingan Model | Akurasi, precision, recall, F1, confusion matrix |
| Simulasi (Backtest) | Strategi model vs beli & tahan (tanpa biaya broker) |
| Faktor Penting | Feature importance Random Forest, koefisien Logistic Regression |
| Data | Data harga bersih yang dipakai |
| Tentang | Penjelasan metode dan cara membaca hasil |

## Menjalankan
Butuh Python 3.10+.
```bash
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:7860.

- **Data lokal** (`data/BBCA.csv`, `data/GOTO.csv`, Yahoo Finance 1 Sep 2025 – 31 Agu 2026) dipakai secara default.
- Sumber **Yahoo Finance (online)** memakai `yfinance` dan butuh internet (belum diuji ulang pada versi ini).
- Bisa juga **upload CSV** sendiri dengan kolom `Date, Open, High, Low, Close, Volume` (opsional `Adj Close`).
- Tautan publik sementara: ubah `launch(...)` di akhir `app.py` menjadi `launch(theme=TEMA, css=CSS, share=True)`.

## Struktur
```
app.py            aplikasi (data, KPI, fitur, model, UI)
data/             BBCA.csv, GOTO.csv
screenshots/      tangkapan layar dashboard
diagram/          diagram alur kerja dan arsitektur
requirements.txt
```

## Hasil singkat
- KPI divalidasi dengan perhitungan manual dari berkas Excel asli (identik).
- BBCA: akurasi uji Logistic Regression 56,8%, KNN dan Random Forest 54,0%, baseline 54,0% (37 hari uji) — keunggulan tidak bermakna.
- GOTO: harga bertahan di Rp50 sehingga semua model dan baseline 100% (tidak informatif).

> Proyek pembelajaran, **bukan rekomendasi investasi**.
