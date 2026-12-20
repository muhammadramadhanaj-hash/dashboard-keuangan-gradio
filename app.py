"""
Dashboard Keuangan dengan Gradio
Prediksi arah harga saham IDX (Logistic Regression, KNN, Random Forest) + KPI keuangan.

Dikembangkan dari notebook dashboard_saham_gradio.ipynb.
Sumber data default: CSV lokal hasil data hunting (folder data/), cadangan: Yahoo Finance.
Jalankan:  python app.py
"""
import os
import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

FOLDER = os.path.dirname(os.path.abspath(__file__))
HARI_BURSA_SETAHUN = 245          # kira-kira jumlah hari bursa IDX per tahun

# ----------------------------------------------------------------- 1. Pengaturan
SAHAM = {
    "BBCA.JK": "Bank Central Asia", "BBRI.JK": "Bank Rakyat Indonesia",
    "BMRI.JK": "Bank Mandiri", "BBNI.JK": "Bank Negara Indonesia",
    "TLKM.JK": "Telkom Indonesia", "ASII.JK": "Astra International",
    "UNVR.JK": "Unilever Indonesia", "ICBP.JK": "Indofood CBP",
    "ANTM.JK": "Aneka Tambang", "ADRO.JK": "Alamtri Resources (Adaro)",
    "GOTO.JK": "GoTo Gojek Tokopedia", "BRIS.JK": "Bank Syariah Indonesia",
}
PILIHAN_SAHAM = [(f"{k.replace('.JK', '')} – {v}", k) for k, v in SAHAM.items()]
SUMBER = [("Data lokal (CSV hasil data hunting, Sep 2025 – Agu 2026)", "lokal"),
          ("Yahoo Finance (online)", "yahoo")]
PERIODE = [("2 tahun", "2y"), ("3 tahun", "3y"), ("5 tahun", "5y"), ("10 tahun", "10y")]
WARNA = {"Logistic Regression": "#4F46E5", "KNN": "#F59E0B", "Random Forest": "#10B981"}
UNGU, HIJAU, MERAH, ABU = "#4F46E5", "#10B981", "#EF4444", "#94A3B8"


def rupiah(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------- 2. Ambil data
def baca_csv_harga(path):
    """Baca CSV harga (format Yahoo Finance). Memakai Adj Close bila ada."""
    df = pd.read_csv(path)
    df.columns = [c.strip().capitalize() for c in df.columns]
    if "Adj close" in df.columns:
        df["Close"] = df["Adj close"]          # harga disesuaikan dividen/split
    wajib = ["Date", "Open", "High", "Low", "Close", "Volume"]
    kurang = [c for c in wajib if c not in df.columns]
    if kurang:
        raise gr.Error(f"CSV harus punya kolom {wajib}. Yang tidak ada: {kurang}")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def ambil_data(ticker, sumber, periode, file_csv=None):
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise gr.Error("Pilih atau ketik kode saham dulu.")
    if not ticker.endswith(".JK"):
        ticker += ".JK"
    kode = ticker.replace(".JK", "")

    if file_csv is not None:
        path = file_csv if isinstance(file_csv, str) else file_csv.name
        df, nama = baca_csv_harga(path), os.path.basename(path)
    elif sumber == "lokal":
        path = os.path.join(FOLDER, "data", f"{kode}.csv")
        if not os.path.exists(path):
            raise gr.Error(f"Data lokal untuk {kode} tidak ada (hanya BBCA dan GOTO). "
                           "Pilih sumber Yahoo Finance atau upload CSV.")
        df = baca_csv_harga(path)
        nama = f"{kode} – {SAHAM.get(ticker, 'Saham IDX')}"
    else:
        import yfinance as yf
        try:
            df = yf.Ticker(ticker).history(period=periode, auto_adjust=True)
        except Exception as e:
            raise gr.Error(f"Gagal mengambil data {ticker} dari Yahoo Finance: {e}")
        if df is None or df.empty:
            raise gr.Error(f"Data {ticker} kosong. Cek kode saham, atau upload CSV.")
        df.index = df.index.tz_localize(None)
        nama = f"{kode} – {SAHAM.get(ticker, 'Saham IDX')}"

    # Pembersihan: buang baris dividen (tanpa OHLC) dan hari tanpa transaksi (volume kosong/0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    df = df.dropna()
    df = df[df["Volume"] > 0]
    df = df[~df.index.duplicated(keep="last")]
    if len(df) < 200:
        raise gr.Error(f"Data hanya {len(df)} hari. Butuh minimal 200 hari perdagangan.")
    return df, nama


# ----------------------------------------------------------------- 3. KPI keuangan
def hitung_kpi(df):
    r = df["Close"].pct_change().dropna()
    puncak = df["Close"].cummax()
    dd = df["Close"] / puncak - 1
    hari_buruk = r.idxmin()
    vol = df["Volume"]
    return {
        "awal": df.index[0], "akhir": df.index[-1], "n_hari": len(df),
        "harga_akhir": df["Close"].iloc[-1],
        "return_total": df["Close"].iloc[-1] / df["Close"].iloc[0] - 1,
        "return_harian": r.mean(),
        "vol_harian": r.std(),
        "vol_tahunan": r.std() * np.sqrt(HARI_BURSA_SETAHUN),
        "max_dd": dd.min(), "tgl_max_dd": dd.idxmin(),
        "tertinggi": df["High"].max(), "terendah": df["Low"].min(),
        "vol_rata": vol.mean(),
        "hari_buruk": hari_buruk, "ret_buruk": r.min(),
        "vol_buruk": vol.loc[hari_buruk], "rasio_vol_buruk": vol.loc[hari_buruk] / vol.mean(),
        "hari_terbaik": r.idxmax(), "ret_terbaik": r.max(),
    }, dd


# ----------------------------------------------------------------- 4. Fitur & target
FITUR = ["ret_1", "ret_2", "ret_3", "ret_4", "ret_5", "ma5_ma20", "ma20_ma50",
         "close_ma20", "rsi14", "volatilitas10", "rentang_hl", "volume_rasio"]


def buat_fitur(df):
    d = df.copy()
    r = d["Close"].pct_change()
    for i in range(1, 6):
        d[f"ret_{i}"] = r.shift(i - 1)
    d["MA5"] = d["Close"].rolling(5).mean()
    d["MA20"] = d["Close"].rolling(20).mean()
    d["MA50"] = d["Close"].rolling(50).mean()
    d["ma5_ma20"] = d["MA5"] / d["MA20"] - 1
    d["ma20_ma50"] = d["MA20"] / d["MA50"] - 1
    d["close_ma20"] = d["Close"] / d["MA20"] - 1
    naik = r.clip(lower=0).rolling(14).mean()
    turun = (-r.clip(upper=0)).rolling(14).mean()
    d["rsi14"] = 100 - 100 / (1 + naik / turun.replace(0, np.nan))
    d.loc[(naik == 0) & (turun == 0), "rsi14"] = 50      # harga tidak bergerak 14 hari -> netral
    d.loc[(turun == 0) & (naik > 0), "rsi14"] = 100      # hanya naik -> RSI maksimum
    d["volatilitas10"] = r.rolling(10).std()
    d["rentang_hl"] = (d["High"] - d["Low"]) / d["Close"]
    d["volume_rasio"] = d["Volume"] / d["Volume"].rolling(20).mean()
    d["return_besok"] = d["Close"].shift(-1) / d["Close"] - 1
    d["target"] = (d["return_besok"] > 0).astype(int)
    d[FITUR] = d[FITUR].replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=FITUR)
    hari_ini = d.iloc[[-1]]              # baris terakhir: harga besok belum diketahui
    latih = d.iloc[:-1]
    return latih, hari_ini


# ----------------------------------------------------------------- 5. Model
def buat_model():
    return {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=1000))]),
        "KNN": Pipeline([("scaler", StandardScaler()),
                         ("clf", KNeighborsClassifier(n_neighbors=25))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5,
                                                min_samples_leaf=20, random_state=42),
    }


def latih_semua(latih, porsi_uji=0.2):
    n_uji = int(len(latih) * porsi_uji)
    tr, te = latih.iloc[:-n_uji], latih.iloc[-n_uji:]
    X_tr, y_tr, X_te, y_te = tr[FITUR], tr["target"], te[FITUR], te["target"]
    models, pred, metrik = buat_model(), {}, []
    for nama, m in models.items():
        m.fit(X_tr, y_tr)
        pred[nama] = m.predict(X_te)
        metrik.append({
            "Model": nama,
            "Akurasi": accuracy_score(y_te, pred[nama]),
            "Precision (naik)": precision_score(y_te, pred[nama], zero_division=0),
            "Recall (naik)": recall_score(y_te, pred[nama], zero_division=0),
            "F1 (naik)": f1_score(y_te, pred[nama], zero_division=0),
        })
    mayoritas = int(y_tr.mode()[0])
    metrik.append({"Model": f"Baseline (selalu '{'naik' if mayoritas else 'turun'}')",
                   "Akurasi": accuracy_score(y_te, np.full(len(y_te), mayoritas)),
                   "Precision (naik)": np.nan, "Recall (naik)": np.nan, "F1 (naik)": np.nan})
    return models, pred, pd.DataFrame(metrik).round(4), tr, te



# ----------------------------------------------------------------- 6. Tampilan KPI (kartu HTML)
def pct(x, tanda=True):
    return f"{x:+.2%}" if tanda else f"{x:.2%}"


def kartu(judul, nilai, sub="", warna=""):
    return (f'<div class="kpi"><div class="kpi-t">{judul}</div>'
            f'<div class="kpi-v {warna}">{nilai}</div><div class="kpi-s">{sub}</div></div>')


def kpi_html(k, nama):
    ret_cls = "pos" if k["return_total"] >= 0 else "neg"
    angka = lambda v: f"{v:,.0f}".replace(",", ".")
    kartu_list = [
        kartu("Harga penutupan terakhir", rupiah(k["harga_akhir"]), f"{k['akhir']:%d %b %Y}"),
        kartu("Return total periode", pct(k["return_total"]), f"{k['n_hari']} hari bursa", ret_cls),
        kartu("Volatilitas tahunan", pct(k["vol_tahunan"], False), f"harian {pct(k['vol_harian'], False)}"),
        kartu("Maximum drawdown", pct(k["max_dd"], False), f"terdalam {k['tgl_max_dd']:%d %b %Y}", "neg"),
        kartu("Hari turun tertajam", pct(k["ret_buruk"]), f"{k['hari_buruk']:%d %b %Y} · volume {k['rasio_vol_buruk']:.1f}× rata-rata", "neg"),
        kartu("Hari naik tertajam", pct(k["ret_terbaik"]), f"{k['hari_terbaik']:%d %b %Y}", "pos"),
        kartu("Harga tertinggi / terendah", f"{rupiah(k['tertinggi'])} / {rupiah(k['terendah'])}", "dalam periode data"),
        kartu("Rata-rata volume harian", angka(k["vol_rata"]), "lembar saham"),
    ]
    return (f'<div class="judul-saham">{nama}'
            f'<span>{k["awal"]:%d %b %Y} – {k["akhir"]:%d %b %Y}</span></div>'
            f'<div class="kpi-grid">{"".join(kartu_list)}</div>')


def tabel_kpi(k):
    baris = [
        ("Periode data", f"{k['awal']:%d %b %Y} – {k['akhir']:%d %b %Y} ({k['n_hari']} hari bursa)"),
        ("Harga penutupan terakhir", rupiah(k["harga_akhir"])),
        ("Return total periode", pct(k["return_total"])),
        ("Rata-rata return harian", f"{k['return_harian']:+.3%}"),
        ("Volatilitas harian (std return)", pct(k["vol_harian"], False)),
        ("Volatilitas tahunan (× √245)", pct(k["vol_tahunan"], False)),
        ("Maximum drawdown", f"{pct(k['max_dd'], False)} (terdalam {k['tgl_max_dd']:%d %b %Y})"),
        ("Harga tertinggi / terendah", f"{rupiah(k['tertinggi'])} / {rupiah(k['terendah'])}"),
        ("Rata-rata volume harian", f"{k['vol_rata']:,.0f} lembar".replace(",", ".")),
        ("Hari turun paling tajam", f"{k['hari_buruk']:%d %b %Y}: {pct(k['ret_buruk'])}"),
        ("Volume pada hari itu", f"{k['vol_buruk']:,.0f} lembar ({k['rasio_vol_buruk']:.1f}× rata-rata)".replace(",", ".")),
        ("Hari naik paling tajam", f"{k['hari_terbaik']:%d %b %Y}: {pct(k['ret_terbaik'])}"),
    ]
    return pd.DataFrame(baris, columns=["Indikator", "Nilai"])


# ----------------------------------------------------------------- 7. Grafik (Plotly, interaktif)
def _gaya(fig, tinggi, judul=None):
    fig.update_layout(template="plotly_white", height=tinggi, title=judul,
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12),
                      margin=dict(l=60, r=20, t=50 if judul else 20, b=40),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
    return fig


def _tanpa_akhir_pekan(fig):
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])


def grafik_kpi(df, dd, k):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.56, 0.2, 0.24],
                        subplot_titles=("Harga (candlestick) dan rata-rata bergerak", "Volume (juta lembar)",
                                        "Drawdown dari puncak (%)"))
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
                                 close=df["Close"], name="Harga",
                                 increasing_line_color=HIJAU, decreasing_line_color=MERAH), 1, 1)
    for n, w in ((20, "#F59E0B"), (50, UNGU)):
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(n).mean(), name=f"MA{n}",
                                 line=dict(color=w, width=1.4)), 1, 1)
    fig.add_trace(go.Scatter(x=[k["hari_buruk"]], y=[df.loc[k["hari_buruk"], "High"] * 1.02],
                             mode="markers+text", text=[f"{k['ret_buruk']:.2%}"], textposition="top center",
                             marker=dict(color=MERAH, size=9, symbol="triangle-down"),
                             name="Hari turun tertajam"), 1, 1)
    warna = np.where(df["Close"].pct_change() >= 0, HIJAU, MERAH)
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"] / 1e6, marker_color=warna, name="Volume",
                         showlegend=False), 2, 1)
    fig.add_hline(y=k["vol_rata"] / 1e6, line_dash="dash", line_color=ABU, row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=dd * 100, fill="tozeroy", name="Drawdown",
                             line=dict(color=MERAH, width=1), fillcolor="rgba(239,68,68,.25)",
                             showlegend=False), 3, 1)
    _tanpa_akhir_pekan(fig)
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_yaxes(tickformat=",.0f", row=1, col=1)
    return _gaya(fig, 720)


def grafik_harga(df, nama, awal_uji):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Harga penutupan", line=dict(color="#1E293B", width=2)))
    for n, w in ((20, "#F59E0B"), (50, UNGU)):
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(n).mean(), name=f"MA{n}",
                                 line=dict(color=w, width=1.2)))
    fig.add_vrect(x0=awal_uji, x1=df.index[-1], fillcolor=HIJAU, opacity=0.08, line_width=0,
                  annotation_text="Periode data uji", annotation_position="top left")
    _tanpa_akhir_pekan(fig)
    fig.update_yaxes(tickformat=",.0f", tickprefix="Rp")
    return _gaya(fig, 400, f"Harga {nama}")


def grafik_perbandingan(tabel):
    fig = go.Figure(go.Bar(x=tabel["Model"], y=tabel["Akurasi"] * 100,
                           marker_color=[WARNA.get(m, ABU) for m in tabel["Model"]],
                           text=[f"{v:.1%}" for v in tabel["Akurasi"]], textposition="outside"))
    fig.add_hline(y=50, line_dash="dash", line_color=ABU, annotation_text="tebak acak 50%")
    fig.update_yaxes(range=[0, max(75, tabel["Akurasi"].max() * 100 + 12)], title="Akurasi (%)")
    fig.update_layout(hovermode="closest")
    return _gaya(fig, 380, "Akurasi pada data uji")


def grafik_backtest(te, pred):
    """Simulasi: beli saat model bilang 'naik', jual keesokan harinya (tanpa biaya)."""
    r = te["return_besok"]
    hasil = {"Beli & tahan (buy and hold)": (1 + r).cumprod()}
    for nama, p in pred.items():
        hasil[nama] = (1 + r * p).cumprod()
    fig, ringkas = go.Figure(), []
    for nama, kurva in hasil.items():
        fig.add_trace(go.Scatter(x=te.index, y=(kurva - 1) * 100, name=nama,
                                 line=dict(color=WARNA.get(nama, "#1E293B"), width=2.5 if nama not in pred else 1.8,
                                           dash="dash" if nama not in pred else "solid")))
        ringkas.append({"Strategi": nama, "Total return": f"{kurva.iloc[-1] - 1:+.1%}",
                        "Hari masuk pasar": int(pred[nama].sum()) if nama in pred else len(te)})
    fig.update_yaxes(title="Return kumulatif (%)")
    _tanpa_akhir_pekan(fig)
    return _gaya(fig, 400, "Simulasi strategi pada periode data uji"), pd.DataFrame(ringkas)


def grafik_confusion(te, pred):
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(pred.keys()))
    for i, (nama, p) in enumerate(pred.items(), 1):
        cm = confusion_matrix(te["target"], p, labels=[0, 1])
        fig.add_trace(go.Heatmap(z=cm, x=["Turun", "Naik"], y=["Turun", "Naik"], text=cm, texttemplate="%{text}",
                                 colorscale="Blues", showscale=False, textfont=dict(size=18)), 1, i)
        fig.update_xaxes(title_text="Prediksi", row=1, col=i)
        fig.update_yaxes(title_text="Aktual" if i == 1 else None, autorange="reversed", row=1, col=i)
    fig.update_layout(hovermode="closest")
    return _gaya(fig, 340)


def grafik_faktor(models):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Feature importance – Random Forest",
                                                        "Koefisien – Logistic Regression (hijau = mendorong naik)"))
    imp = pd.Series(models["Random Forest"].feature_importances_, index=FITUR).sort_values()
    fig.add_trace(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=WARNA["Random Forest"]), 1, 1)
    coef = pd.Series(models["Logistic Regression"].named_steps["clf"].coef_[0], index=FITUR).sort_values()
    fig.add_trace(go.Bar(x=coef.values, y=coef.index, orientation="h",
                         marker_color=[MERAH if v < 0 else HIJAU for v in coef]), 1, 2)
    fig.update_layout(showlegend=False, hovermode="closest")
    return _gaya(fig, 420)


# ----------------------------------------------------------------- 8. Fungsi utama
def kartu_prediksi(nama, tanggal, harga, perubahan, prob, tabel, tr, te, df):
    n_naik = sum(p >= 0.5 for p in prob.values())
    naik = n_naik >= 2
    terbaik = tabel.iloc[:3].sort_values("Akurasi", ascending=False).iloc[0]
    baseline = tabel.iloc[3]["Akurasi"]
    unggul = terbaik["Akurasi"] > baseline + 1e-9
    catatan = ("Model terbaik <b>melampaui</b> baseline, tetapi selisih pada data uji sekecil ini mudah terjadi karena kebetulan."
               if unggul else "Model terbaik <b>tidak mengalahkan</b> baseline, jadi prediksi ini belum bisa diandalkan.")
    return (f'<div class="verdict {"naik" if naik else "turun"}">'
            f'<div class="v-label">Prediksi hari bursa berikutnya</div>'
            f'<div class="v-arah">{"📈 NAIK" if naik else "📉 TURUN"}</div>'
            f'<div class="v-sub">{n_naik} dari 3 model memprediksi naik · harga terakhir {rupiah(harga)} '
            f'({perubahan:+.2%}) pada {tanggal}</div></div>'
            f'<div class="catatan">Akurasi uji tertinggi: <b>{terbaik["Model"]} ({terbaik["Akurasi"]:.1%})</b> '
            f'vs baseline {baseline:.1%}. {catatan}<br>'
            f'Data {len(df)} hari ({df.index[0]:%d %b %Y} – {df.index[-1]:%d %b %Y}); latih {len(tr)} hari, uji {len(te)} hari. '
            f'<i>Bukan rekomendasi investasi.</i></div>')


def analisis(ticker, sumber, periode, file_csv):
    df, nama = ambil_data(ticker, sumber, periode, file_csv)
    k, dd = hitung_kpi(df)
    latih, hari_ini = buat_fitur(df)
    models, pred, tabel, tr, te = latih_semua(latih)

    prob = {n: float(m.predict_proba(hari_ini[FITUR])[0][1]) for n, m in models.items()}
    kartu_p = kartu_prediksi(nama, hari_ini.index[-1].strftime("%d %b %Y"), hari_ini["Close"].iloc[-1],
                             hari_ini["ret_1"].iloc[-1], prob, tabel, tr, te, df)

    tabel_tampil = tabel.copy()
    for c in tabel_tampil.columns[1:]:
        tabel_tampil[c] = tabel_tampil[c].map(lambda v: "–" if pd.isna(v) else f"{v:.1%}")

    fig_bt, tabel_bt = grafik_backtest(te, pred)
    data_bersih = df.reset_index().round(2)
    data_bersih["Date"] = data_bersih["Date"].dt.strftime("%Y-%m-%d")
    data_bersih = data_bersih.iloc[::-1]
    return (kpi_html(k, nama), grafik_kpi(df, dd, k), tabel_kpi(k),
            kartu_p, prob, grafik_harga(df, nama, te.index[0]),
            tabel_tampil, grafik_perbandingan(tabel), grafik_confusion(te, pred),
            fig_bt, tabel_bt, grafik_faktor(models), data_bersih)


# ----------------------------------------------------------------- 9. Tampilan
CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
.hero {background: linear-gradient(135deg,#312E81 0%,#4F46E5 55%,#06B6D4 100%); color:#fff; border-radius:16px;
  padding:26px 30px; margin-bottom:6px;}
.hero h1 {margin:0 0 6px 0; font-size:28px; color:#fff;}
.hero p {margin:0; opacity:.92; font-size:15px;}
.chips {margin-top:12px;} .chips span {display:inline-block; background:rgba(255,255,255,.18); border-radius:999px;
  padding:3px 12px; margin:0 6px 4px 0; font-size:12.5px;}
.judul-saham {font-size:22px; font-weight:700; margin:6px 0 10px; color:#1E293B;}
.judul-saham span {font-size:13px; font-weight:400; color:#64748B; margin-left:12px;}
.kpi-grid {display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:10px;}
@media (max-width:900px){.kpi-grid{grid-template-columns:repeat(2,1fr);}}
.kpi {background:#fff; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px;
  box-shadow:0 1px 3px rgba(15,23,42,.06);}
.kpi-t {font-size:12px; color:#64748B; text-transform:uppercase; letter-spacing:.04em;}
.kpi-v {font-size:22px; font-weight:700; color:#0F172A; margin:4px 0 2px;}
.kpi-v.pos {color:#059669;} .kpi-v.neg {color:#DC2626;}
.kpi-s {font-size:12px; color:#94A3B8;}
.verdict {border-radius:14px; padding:20px 24px; color:#fff;}
.verdict.naik {background:linear-gradient(135deg,#047857,#10B981);} .verdict.turun {background:linear-gradient(135deg,#B91C1C,#EF4444);}
.v-label {font-size:13px; opacity:.9; text-transform:uppercase; letter-spacing:.05em;}
.v-arah {font-size:34px; font-weight:800; margin:2px 0;} .v-sub {font-size:13.5px; opacity:.95;}
.catatan {background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:12px 14px; margin-top:10px;
  font-size:14px; color:#334155;}
.aviso {background:#FFFBEB; border:1px solid #FDE68A; border-radius:10px; padding:10px 14px; font-size:13.5px; color:#92400E;}
.hero, .hero * {color:#fff !important;}
.verdict, .verdict * {color:#fff !important;}
footer {visibility:hidden;}
"""

TEMA = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan", neutral_hue="slate",
                      font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"])

TENTANG = """
### Tentang dashboard
Dashboard ini menampilkan **KPI keuangan** saham IDX dan membandingkan tiga model machine learning untuk
memprediksi **arah harga penutupan hari berikutnya**.

**Alur data:** CSV Yahoo Finance → pembersihan (buang baris dividen & hari tanpa volume) → 12 fitur teknikal →
pembagian data berdasarkan waktu (80% latih, 20% uji) → tiga model + baseline.

**Cara membaca hasil**
- *Akurasi* harus dibandingkan dengan **baseline** (selalu menebak kelas terbanyak). Model yang tidak mengalahkan baseline belum berguna.
- Data uji yang kecil membuat selisih satu-dua hari terlihat seperti keunggulan, padahal bisa kebetulan.
- Simulasi backtest **belum memasukkan biaya broker** (±0,15% beli, ±0,25% jual).

**Fitur teknikal:** return 1–5 hari, MA5/MA20, MA20/MA50, jarak harga ke MA20, RSI 14 hari, volatilitas 10 hari,
rentang High–Low, rasio volume terhadap rata-rata 20 hari.
"""


def bangun_ui():
    with gr.Blocks(title="Dashboard Keuangan Saham IDX") as demo:
        gr.HTML('<div class="hero"><h1>📊 Dashboard Keuangan Saham IDX</h1>'
                '<p>Pantau KPI saham dan bandingkan tiga model prediksi arah harga dalam satu layar.</p>'
                '<div class="chips"><span>Gradio</span><span>Plotly</span><span>scikit-learn</span>'
                '<span>Logistic Regression · KNN · Random Forest</span></div></div>')
        with gr.Group():
            with gr.Row(equal_height=True):
                ticker = gr.Dropdown(PILIHAN_SAHAM, value="BBCA.JK", allow_custom_value=True,
                                     label="Saham (bisa ketik kode lain, mis. AMRT)", scale=3)
                sumber = gr.Radio(SUMBER, value="lokal", label="Sumber data", scale=4)
                periode = gr.Dropdown(PERIODE, value="5y", label="Periode (hanya Yahoo)", scale=1, min_width=120)
                tombol = gr.Button("🔍 Analisis", variant="primary", scale=1, min_width=140)
        with gr.Accordion("📁 Atau upload data CSV sendiri", open=False):
            gr.Markdown("CSV wajib berisi kolom `Date, Open, High, Low, Close, Volume` (opsional `Adj Close`). "
                        "Jika ada file, sumber data dan kode saham diabaikan.")
            file_csv = gr.File(label="CSV harga saham (opsional)", file_types=[".csv"])

        with gr.Tab("📈 Ringkasan KPI"):
            kpi_cards = gr.HTML()
            kpi_plot = gr.Plot(label="Harga, volume, dan drawdown")
            with gr.Accordion("Tabel indikator lengkap", open=False):
                kpi_tabel = gr.Dataframe(interactive=False, wrap=True)
        with gr.Tab("🔮 Prediksi"):
            with gr.Row():
                with gr.Column(scale=3):
                    verdict = gr.HTML()
                with gr.Column(scale=2):
                    prob_out = gr.Label(label="Probabilitas NAIK besok per model", num_top_classes=3)
            harga_out = gr.Plot()
            gr.HTML('<div class="aviso">⚠️ Proyek pembelajaran, <b>bukan rekomendasi investasi</b>. '
                    'Harga harian sangat sulit ditebak; akurasi sekitar 50–55% sudah wajar.</div>')
        with gr.Tab("📊 Perbandingan Model"):
            gr.Markdown("**Akurasi** = persentase tebakan arah yang benar. **Precision (naik)** = dari semua hari yang "
                        "diprediksi naik, berapa persen benar. **Recall (naik)** = dari semua hari yang benar-benar naik, "
                        "berapa persen tertebak.")
            tabel_out = gr.Dataframe(label="Metrik pada data uji", interactive=False)
            with gr.Row():
                banding_out = gr.Plot()
            cm_out = gr.Plot(label="Confusion matrix")
        with gr.Tab("💰 Simulasi (Backtest)"):
            gr.Markdown("**Beli** saat model memprediksi naik, **jual** keesokan harinya; saat prediksi turun uang "
                        "didiamkan. Dibandingkan dengan beli & tahan pada periode uji. *Belum memperhitungkan biaya "
                        "broker (±0,15% beli, ±0,25% jual).*")
            bt_out = gr.Plot()
            bt_tabel = gr.Dataframe(label="Ringkasan", interactive=False)
        with gr.Tab("🧠 Faktor Penting"):
            gr.Markdown("Fitur yang paling dipakai model. KNN tidak punya ukuran seperti ini karena hanya mencari "
                        "hari-hari lampau dengan pola paling mirip.")
            faktor_out = gr.Plot()
        with gr.Tab("🗂️ Data"):
            gr.Markdown("Data harga yang sudah dibersihkan dan dipakai dashboard (terbaru di atas).")
            data_out = gr.Dataframe(interactive=False, max_height=480)
        with gr.Tab("ℹ️ Tentang"):
            gr.Markdown(TENTANG)

        keluaran = [kpi_cards, kpi_plot, kpi_tabel, verdict, prob_out, harga_out, tabel_out,
                    banding_out, cm_out, bt_out, bt_tabel, faktor_out, data_out]
        masukan = [ticker, sumber, periode, file_csv]
        tombol.click(analisis, inputs=masukan, outputs=keluaran)
        demo.load(analisis, inputs=masukan, outputs=keluaran)
    return demo


if __name__ == "__main__":
    bangun_ui().launch(theme=TEMA, css=CSS)
