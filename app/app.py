"""Prototipe klasifikasi status TB/U dan skor risiko (scikit-learn, bukan Spark)."""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

DATA = Path(__file__).resolve().parents[1] / "data" / "stunting_wasting_dataset.csv"
KELAS = ["Normal", "Pendek", "Sangat Pendek"]
FITUR = ["usia_bulan", "jk", "bb_kg", "tb_cm"]
NAMA_FITUR = {"usia_bulan": "Usia", "jk": "Jenis kelamin", "bb_kg": "Berat badan", "tb_cm": "Tinggi badan"}
KOLOM_ASLI = {"Jenis Kelamin": "jenis_kelamin", "Umur (bulan)": "usia_bulan",
              "Tinggi Badan (cm)": "tb_cm", "Berat Badan (kg)": "bb_kg", "Stunting": "status_tbu"}
ANGKA = ["usia_bulan", "bb_kg", "tb_cm"]
WAJIB = ["usia_bulan", "jenis_kelamin", "bb_kg", "tb_cm"]
KOSONG, JK_SALAH, RENTANG, DUPLIKAT, IMT = (
    "Nilai kosong atau bukan angka", "jenis_kelamin bukan Laki-laki/Perempuan",
    "Usia di luar 0-24 bulan, atau berat/tinggi tidak positif",
    "Duplikat (baris sama persis)", "IMT di luar 7-30")


def seragamkan(df):
    """Terima juga nama kolom dataset asli dan kolom jk (0/1) dari stunting_bersih.csv."""
    df = df.rename(columns=KOLOM_ASLI)
    if "jenis_kelamin" not in df and "jk" in df:
        df["jenis_kelamin"] = df.jk.map({0: "Laki-laki", 1: "Perempuan"})
    return df


def periksa(df, duplikat=True, imt=True):
    """Cleansing berurutan. Mengembalikan (data bersih, baris dibuang beserta kolom alasan)."""
    d = df.copy()
    for k in ANGKA:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    jk = d.jenis_kelamin
    d["jenis_kelamin"] = jk.where(jk.isna(), jk.astype(str).str.strip().str.capitalize())
    d["alasan"] = ""
    d.loc[d[WAJIB].isna().any(axis=1), "alasan"] = KOSONG
    d.loc[(d.alasan == "") & ~d.jenis_kelamin.isin(["Laki-laki", "Perempuan"]), "alasan"] = JK_SALAH
    masuk_akal = d.usia_bulan.between(0, 24) & (d.bb_kg > 0) & (d.tb_cm > 0)
    d.loc[(d.alasan == "") & ~masuk_akal, "alasan"] = RENTANG
    if duplikat:
        sisa = d[d.alasan == ""]
        d.loc[sisa.index[sisa.drop(columns="alasan").duplicated().to_numpy()], "alasan"] = DUPLIKAT
    if imt:
        sisa = d[d.alasan == ""]
        wajar = (sisa.bb_kg / (sisa.tb_cm / 100) ** 2).between(7, 30)
        d.loc[sisa.index[~wajar.to_numpy()], "alasan"] = IMT
    return d[d.alasan == ""].drop(columns="alasan"), d[d.alasan != ""]


def langkah(dibuang, duplikat=True, imt=True):
    """Tabel pemeriksaan: mana yang dijalankan dan berapa baris yang dibuang oleh tiap pemeriksaan."""
    hitung = dibuang.alasan.value_counts()
    baris = [("Nilai kosong atau bukan angka", "Wajib", KOSONG),
             ("jenis_kelamin Laki-laki/Perempuan", "Wajib", JK_SALAH),
             ("Usia 0-24 bulan, berat dan tinggi positif", "Wajib", RENTANG),
             ("Duplikat (baris sama persis)", "Dicentang" if duplikat else "Tidak dicentang", DUPLIKAT),
             ("IMT dalam rentang 7-30", "Dicentang" if imt else "Tidak dicentang", IMT)]
    return pd.DataFrame({"Pemeriksaan": [b[0] for b in baris], "Status": [b[1] for b in baris],
                         "Baris dibuang": [int(hitung.get(b[2], 0)) for b in baris]})


def tampil_dibuang(dibuang, nama_file):
    lihat = dibuang.assign(baris_csv=dibuang.index + 2)
    lihat = lihat[["baris_csv", "alasan"] + [c for c in lihat.columns if c not in ("baris_csv", "alasan")]]
    with st.expander(f"Lihat baris yang dibuang ({len(lihat)})"):
        st.caption("baris_csv = nomor baris di file asli (baris 1 adalah judul kolom).")
        st.dataframe(lihat.head(1000), hide_index=True)
        if len(lihat) > 1000:
            st.caption(f"Hanya 1000 baris pertama yang ditampilkan dari {len(lihat)}. Unduh untuk daftar lengkap.")
        st.download_button("Unduh baris yang dibuang (CSV)", lihat.to_csv(index=False), nama_file, "text/csv")


@st.cache_data
def cleansing_latih():
    mentah = seragamkan(pd.read_csv(DATA))
    bersih, dibuang = periksa(mentah)
    return len(mentah), len(bersih), dibuang


@st.cache_data
def muat():
    d = periksa(seragamkan(pd.read_csv(DATA)))[0]
    d["jk"] = (d.jenis_kelamin == "Perempuan").astype(int)
    d["label"] = d.status_tbu.map({"Severely Stunted": 2, "Stunted": 1}).fillna(0).astype(int)
    return d


@st.cache_resource
def latih():
    d = muat()
    return RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced",
                                  random_state=42, n_jobs=-1).fit(d[FITUR], d.label)


def nilai(df):
    p = latih().predict_proba(df[FITUR])
    return df.assign(kelas=[KELAS[i] for i in p.argmax(1)], skor_risiko=(p[:, 1] + p[:, 2]).round(3))


def proses_unggahan(f, duplikat, imt):
    try:
        t = seragamkan(pd.read_csv(f))
    except UnicodeDecodeError:
        st.error("File bukan CSV UTF-8. Simpan ulang sebagai CSV UTF-8.")
        return
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error("File kosong atau format CSV rusak.")
        return
    kurang = sorted(set(WAJIB) - set(t.columns))
    if kurang:
        st.error(f"Kolom kurang: {', '.join(kurang)}")
        return
    bersih, dibuang = periksa(t, duplikat, imt)
    st.subheader("Proses cleansing")
    a, b, c = st.columns(3)
    a.metric("Baris diunggah", len(t))
    b.metric("Baris dibuang", len(dibuang))
    c.metric("Baris dinilai", len(bersih))
    st.dataframe(langkah(dibuang, duplikat, imt), hide_index=True)
    if len(dibuang):
        tampil_dibuang(dibuang, "baris_dibuang.csv")
    else:
        st.success("Tidak ada baris yang dibuang.")
    if bersih.empty:
        st.warning("Tidak ada baris yang tersisa untuk dinilai.")
        return
    st.subheader("Hasil klasifikasi")
    bersih["jk"] = (bersih.jenis_kelamin == "Perempuan").astype(int)
    hasil = nilai(bersih).drop(columns="jk").sort_values("skor_risiko", ascending=False)
    st.dataframe(hasil, hide_index=True)
    st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False), "hasil_klasifikasi.csv", "text/csv")


st.title("Klasifikasi Status TB/U Balita")
st.caption("Prototipe. Data latih sintetis; model meniru aturan antropometri. Bukan alat diagnosis.")
d = muat()
a, b, c = st.columns(3)
a.metric("Rekaman bersih", f"{len(d):,}".replace(",", "."))
b.metric("Pendek", f"{(d.label == 1).mean():.2%}")
c.metric("Sangat Pendek", f"{(d.label == 2).mean():.2%}")

satu, banyak, bersih_tab, cara, dist = st.tabs(["Satu balita", "Daftar balita (CSV)", "Cleansing data latih",
                                                 "Cara kerja kelas dan skor", "Distribusi kelas"])
with satu:
    with st.form("f"):
        usia = st.number_input("Usia (bulan)", 0, 24, 12)
        jk = st.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan"])
        bb = st.number_input("Berat badan (kg)", 1.0, 17.2, 9.0, 0.1)
        tb = st.number_input("Panjang/tinggi badan (cm)", 42.6, 97.6, 74.0, 0.1)
        kirim = st.form_submit_button("Klasifikasikan")
    if kirim:
        x = pd.DataFrame([{"usia_bulan": usia, "jk": int(jk == "Perempuan"), "bb_kg": bb, "tb_cm": tb}])
        p = latih().predict_proba(x[FITUR])[0]
        st.subheader(KELAS[p.argmax()])
        st.metric("Skor risiko (Pendek + Sangat Pendek)", f"{p[1] + p[2]:.1%}")
        st.bar_chart(pd.DataFrame({"probabilitas": p}, index=KELAS))
with banyak:
    st.write("Kolom CSV: nama, usia_bulan, jenis_kelamin, bb_kg, tb_cm")
    f = st.file_uploader("Unggah CSV", type="csv")
    st.write("Pemeriksaan cleansing yang dipakai:")
    st.checkbox("Nilai kosong, bukan angka, jenis_kelamin tidak valid, usia di luar 0-24 (wajib)", value=True, disabled=True)
    cek_dup = st.checkbox("Hapus duplikat (baris sama persis)", value=True)
    cek_imt = st.checkbox("Buang IMT di luar 7-30", value=True)
    if f:
        proses_unggahan(f, cek_dup, cek_imt)
with bersih_tab:
    n_mentah, n_bersih, dibuang_latih = cleansing_latih()
    st.write("Data latih (`data/stunting_wasting_dataset.csv`) dibersihkan dengan semua pemeriksaan sebelum model dilatih.")
    a, b, c = st.columns(3)
    a.metric("Data mentah", f"{n_mentah:,}".replace(",", "."))
    b.metric("Dibuang", f"{len(dibuang_latih):,}".replace(",", "."))
    c.metric("Data bersih", f"{n_bersih:,}".replace(",", "."))
    st.dataframe(langkah(dibuang_latih), hide_index=True)
    st.caption("IMT = berat (kg) dibagi tinggi (m) kuadrat. IMT di luar 7-30 dianggap salah ukur atau salah catat.")
    tampil_dibuang(dibuang_latih, "baris_dibuang_data_latih.csv")
with cara:
    st.subheader("Kelas")
    st.write("Kelas ditentukan model **Random Forest** (scikit-learn): 100 pohon keputusan, kedalaman maksimal 10, "
             "bobot kelas seimbang. Masukannya empat hal: usia, jenis kelamin, berat badan, dan tinggi badan. "
             "Tiap pohon memberi suara untuk Normal, Pendek, atau Sangat Pendek. Suara 100 pohon dirata-rata "
             "menjadi probabilitas tiap kelas, dan kelas dengan probabilitas tertinggi menjadi hasil.")
    st.subheader("Skor risiko")
    st.write("Skor risiko = probabilitas **Pendek** + probabilitas **Sangat Pendek**. Skornya adalah keyakinan model "
             "bahwa anak itu saat ini tidak Normal, bukan ramalan kondisi di masa depan.")
    st.subheader("Dari mana model belajar")
    st.write(f"Model dilatih dari {len(d):,} data bersih berlabel status TB/U. ".replace(",", ".") +
             "Label itu ditentukan oleh aturan antropometri (usia, jenis kelamin, tinggi badan), jadi model meniru "
             "aturan tersebut dan bukan menemukan penyebab stunting.")
    st.subheader("Seberapa besar tiap masukan dipakai model")
    penting = pd.Series(latih().feature_importances_, index=[NAMA_FITUR[k] for k in FITUR])
    st.bar_chart(penting.sort_values(ascending=False))
with dist:
    st.bar_chart(d.label.map(dict(enumerate(KELAS))).value_counts())
