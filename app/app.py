"""Prototipe klasifikasi status TB/U dan skor risiko (scikit-learn, bukan Spark)."""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

DATA = Path(__file__).resolve().parents[1] / "data" / "stunting_wasting_dataset.csv"
KELAS = ["Normal", "Pendek", "Sangat Pendek"]
FITUR = ["usia_bulan", "jk", "bb_kg", "tb_cm"]
KOLOM_ASLI = {"Jenis Kelamin": "jenis_kelamin", "Umur (bulan)": "usia_bulan",
              "Tinggi Badan (cm)": "tb_cm", "Berat Badan (kg)": "bb_kg", "Stunting": "status_tbu"}


def seragamkan(df):
    """Terima juga nama kolom dataset asli dan kolom jk (0/1) dari stunting_bersih.csv."""
    df = df.rename(columns=KOLOM_ASLI)
    if "jenis_kelamin" not in df and "jk" in df:
        df["jenis_kelamin"] = df.jk.map({0: "Laki-laki", 1: "Perempuan"})
    return df


def bersihkan(df):
    """Hapus baris yang sama persis, lalu buang IMT di luar 7-30."""
    unik = df.drop_duplicates()
    bersih = unik[(unik.bb_kg / (unik.tb_cm / 100) ** 2).between(7, 30)].copy()
    return bersih, len(df) - len(unik), len(unik) - len(bersih)


@st.cache_data
def muat():
    d = bersihkan(seragamkan(pd.read_csv(DATA)))[0]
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


st.title("Klasifikasi Status TB/U Balita")
st.caption("Prototipe. Data latih sintetis; model meniru aturan antropometri. Bukan alat diagnosis.")
d = muat()
a, b, c = st.columns(3)
a.metric("Rekaman bersih", f"{len(d):,}".replace(",", "."))
b.metric("Pendek", f"{(d.label == 1).mean():.2%}")
c.metric("Sangat Pendek", f"{(d.label == 2).mean():.2%}")

satu, banyak, dist = st.tabs(["Satu balita", "Daftar balita (CSV)", "Distribusi kelas"])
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
    pakai = st.checkbox("Bersihkan data (hapus duplikat dan IMT di luar 7-30)", value=True)
    if f:
        try:
            t = seragamkan(pd.read_csv(f))
        except UnicodeDecodeError:
            st.error("File bukan CSV UTF-8. Simpan ulang sebagai CSV UTF-8.")
            st.stop()
        perlu = ["usia_bulan", "jenis_kelamin", "bb_kg", "tb_cm"]
        kurang = sorted(set(perlu) - set(t.columns))
        if kurang:
            st.error(f"Kolom kurang: {', '.join(kurang)}")
            st.stop()
        for k in ["usia_bulan", "bb_kg", "tb_cm"]:
            t[k] = pd.to_numeric(t[k], errors="coerce")
        if t[perlu].isna().any().any() or not t.jenis_kelamin.isin(["Laki-laki", "Perempuan"]).all():
            st.error("Ada nilai kosong, bukan angka, atau jenis_kelamin selain Laki-laki/Perempuan.")
            st.stop()
        if pakai:
            n = len(t)
            t, dup, imt = bersihkan(t)
            st.info(f"{n} baris diunggah. Dibuang: {dup} duplikat, {imt} IMT di luar 7-30. Sisa: {len(t)}.")
        if t.empty:
            st.warning("Tidak ada baris yang tersisa untuk dinilai.")
        else:
            t["jk"] = (t.jenis_kelamin == "Perempuan").astype(int)
            hasil = nilai(t).drop(columns="jk").sort_values("skor_risiko", ascending=False)
            st.dataframe(hasil, hide_index=True)
            st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False), "hasil_klasifikasi.csv", "text/csv")
with dist:
    st.bar_chart(d.label.map(dict(enumerate(KELAS))).value_counts())
