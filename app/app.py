"""Prototipe klasifikasi status TB/U dan skor risiko (scikit-learn, bukan Spark)."""
import io
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.class_weight import compute_sample_weight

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


def kosong_per_kolom(df):
    """Jumlah sel kosong dan sel berisi teks yang bukan angka, per kolom wajib."""
    return pd.DataFrame({
        "Kolom": WAJIB,
        "Kosong": [int(df[k].isna().sum()) for k in WAJIB],
        "Bukan angka": [int((df[k].notna() & pd.to_numeric(df[k], errors="coerce").isna()).sum()) if k in ANGKA else 0
                        for k in WAJIB]})


def temuan(df, dibuang, duplikat=True, imt=True):
    """Ringkasan masalah per jenis. Tiap baris dihitung sekali, jadi jumlahnya sama dengan baris dibuang."""
    kosong = int(df[WAJIB].isna().any(axis=1).sum())
    hitung = dibuang.alasan.value_counts()
    n_dup, n_imt = int(hitung.get(DUPLIKAT, 0)), int(hitung.get(IMT, 0))
    return {"Data kosong": kosong, "Data tidak valid": len(dibuang) - kosong - n_dup - n_imt,
            "Duplikat": n_dup if duplikat else "Tidak dicek", "IMT tidak wajar": n_imt if imt else "Tidak dicek"}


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


# (warna teks, warna latar) kartu hasil; nama kelas tetap ditulis, jadi tidak bergantung pada warna saja
WARNA_KELAS = {"Normal": ("#0B5D3F", "#E6F4EC"), "Pendek": ("#7A4B00", "#FFF4DB"),
               "Sangat Pendek": ("#8E1C1C", "#FDEAEA")}
GAYA = """<style>
header[data-testid="stHeader"] {background:#0B5D45}
header[data-testid="stHeader"] * {color:#FFF}
header[data-testid="stHeader"]::before {content:"Klasifikasi Status TB/U Balita"; position:absolute; left:7rem;
    top:50%; transform:translateY(-50%); color:#FFF; font-weight:600; font-size:1.1rem; white-space:nowrap}
.block-container {padding-top:5rem; max-width:1200px}
.kartu {padding:1.25rem 1.5rem; border-radius:10px; margin-bottom:1rem}
.kartu b {display:block; font-size:2rem; line-height:1.3}
[data-testid="stMetric"] {border:1px solid #CFE6DA; border-radius:10px; padding:.75rem 1rem}
@media (max-width:640px) {header[data-testid="stHeader"]::before {content:"Status TB/U"}}
</style>"""
# penggaris tinggi badan
LOGO = """<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">
<rect width="40" height="40" rx="8" fill="#0F7B55"/><path stroke="#FFF" stroke-width="3" fill="none"
d="M13 6v28M13 9h14M13 15h8M13 21h14M13 27h8M13 33h14"/></svg>"""


# label pilihan: (kolom, urut naik)
URUTAN = {"Skor risiko (tertinggi)": ("skor_risiko", False),
          "Nama (A-Z)": ("nama", True), "Nama (Z-A)": ("nama", False),
          "Usia (termuda)": ("usia_bulan", True), "Usia (tertua)": ("usia_bulan", False),
          "Berat badan (teringan)": ("bb_kg", True), "Berat badan (terberat)": ("bb_kg", False),
          "Tinggi badan (terpendek)": ("tb_cm", True), "Tinggi badan (tertinggi)": ("tb_cm", False)}


def kunci_urut(kolom):
    """Nama diurutkan tanpa membedakan huruf besar, dan "Anak 2" sebelum "Anak 10"."""
    if kolom.name != "nama":
        return kolom
    teks = kolom.astype(str).str.lower().str.replace(r"\d+", lambda m: m.group().zfill(12), regex=True)
    return teks.where(kolom.notna())


def urutkan(df, pilihan):
    kolom, naik = URUTAN[pilihan]
    return df.sort_values(kolom, ascending=naik, key=kunci_urut, kind="stable")


def baca(f):
    """Baca CSV atau Excel. Mengembalikan None (dengan pesan error) bila tidak bisa dipakai."""
    if getattr(f, "name", "").lower().endswith(".xlsx"):
        try:
            t = pd.read_excel(f)
        except Exception:  # openpyxl melempar banyak jenis error untuk file rusak
            st.error("File Excel rusak atau bukan .xlsx.")
            return None
    else:
        try:
            t = pd.read_csv(f)
        except UnicodeDecodeError:
            st.error("File bukan CSV UTF-8. Simpan ulang sebagai CSV UTF-8.")
            return None
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            st.error("File kosong atau format CSV rusak.")
            return None
    t = seragamkan(t)
    kurang = sorted(set(WAJIB) - set(t.columns))
    if kurang:
        st.error(f"Kolom kurang: {', '.join(kurang)}")
        return None
    return t


def ke_excel(df):
    isi = io.BytesIO()
    df.to_excel(isi, index=False)
    return isi.getvalue()


# (nama skenario, model, pakai bobot kelas)
SKENARIO = [("A. Naive Bayes", GaussianNB, False), ("B. Naive Bayes + bobot", GaussianNB, True),
            ("C. Random Forest", RandomForestClassifier, False),
            ("D. Random Forest + bobot", RandomForestClassifier, True)]
LABEL = {"Normal": 0, "Tall": 0, "Stunted": 1, "Severely Stunted": 2}


def latih_skenario(model, berbobot, X, y):
    m = (GaussianNB() if model is GaussianNB
         else RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1))
    return m.fit(X, y, sample_weight=compute_sample_weight("balanced", y) if berbobot else None)


def bandingkan(X, y):
    """Latih empat skenario pada 80% data, nilai pada 20% sisanya. Bobot hanya dari data latih."""
    X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    baris, matriks = [], {}
    for nama, model, berbobot in SKENARIO:
        mulai = time.perf_counter()
        m = latih_skenario(model, berbobot, X_latih, y_latih)
        lama = time.perf_counter() - mulai
        tebak = m.predict(X_uji)
        recall = recall_score(y_uji, tebak, labels=[0, 1, 2], average=None, zero_division=0)
        baris.append({"Skenario": nama, "Accuracy": accuracy_score(y_uji, tebak),
                      "Macro-F1": f1_score(y_uji, tebak, labels=[0, 1, 2], average="macro", zero_division=0),
                      **{f"Recall {k}": r for k, r in zip(KELAS, recall)}, "Waktu latih (detik)": lama})
        matriks[nama] = pd.DataFrame(confusion_matrix(y_uji, tebak, labels=[0, 1, 2]),
                                     index=[f"Asli {k}" for k in KELAS], columns=[f"Tebak {k}" for k in KELAS])
    return pd.DataFrame(baris).round(4), matriks, len(y_latih), len(y_uji)


def prioritas(bersih):
    """Anak Sangat Pendek dan Pendek, paling mendesak di atas. Status asli dipakai bila ada."""
    r = nilai(bersih)
    asli = r.status_tbu.map(LABEL) if "status_tbu" in r else pd.Series(float("nan"), index=r.index)
    status = asli.map(dict(enumerate(KELAS))).fillna(r.kelas)
    nomor = pd.Series("Anak " + (r.index + 1).astype(str), index=r.index)
    d = pd.DataFrame({
        "nama": r.nama.fillna(nomor) if "nama" in r else nomor,
        "status": status, "sumber_status": asli.notna().map({True: "Status asli", False: "Tebakan model"}),
        "skor_risiko": r.skor_risiko, "usia_bulan": r.usia_bulan, "jenis_kelamin": r.jenis_kelamin,
        "bb_kg": r.bb_kg, "tb_cm": r.tb_cm, "tingkat": status.map({k: i for i, k in enumerate(KELAS)})})
    d = d[d.tingkat > 0].sort_values(["tingkat", "skor_risiko"], ascending=False, kind="stable").drop(columns="tingkat")
    d.insert(0, "urutan", range(1, len(d) + 1))
    return d


def tampil_prioritas(bersih):
    st.subheader("Anak yang perlu perhatian lebih dulu")
    d = prioritas(bersih)
    if d.empty:
        st.success("Tidak ada anak berstatus Pendek atau Sangat Pendek di file ini.")
        return
    sp = int((d.status == "Sangat Pendek").sum())
    st.write(f"{sp} Sangat Pendek dan {len(d) - sp} Pendek. Urutan: Sangat Pendek dulu, lalu skor risiko tertinggi. "
             "Saran: ukur ulang, lalu rujuk ke tenaga kesehatan.")
    st.dataframe(d.head(100), hide_index=True)
    if len(d) > 100:
        st.caption(f"Ditampilkan 100 teratas dari {len(d)} anak. Unduh untuk daftar lengkap.")
    st.download_button("Unduh daftar prioritas (Excel)", lambda data=d: ke_excel(data), "daftar_prioritas.xlsx",
                       on_click="ignore")
    st.caption("Alat bantu penyaringan, bukan diagnosis.")


def proses_banding(f):
    t = baca(f)
    if t is None:
        return
    bersih, dibuang = periksa(t)
    if len(dibuang):
        st.error(f"File belum bersih: {len(dibuang)} baris masih bermasalah. Bersihkan dulu di halaman "
                 "Daftar balita, unduh data bersih, lalu unggah di sini.")
        st.dataframe(langkah(dibuang), hide_index=True)
        return
    if bersih.empty:
        st.error("File tidak punya baris data.")
        return
    bersih["jk"] = (bersih.jenis_kelamin == "Perempuan").astype(int)
    if "status_tbu" in bersih:
        banding_berlabel(bersih)
    else:
        banding_tanpa_label(bersih)
    tampil_prioritas(bersih)


def banding_berlabel(bersih):
    y = bersih.status_tbu.map(LABEL)
    if y.isna().any():
        st.warning(f"{int(y.isna().sum())} baris dengan status_tbu kosong atau tidak dikenal tidak dipakai.")
    data = bersih[FITUR].assign(y=y).dropna(subset=["y"])
    unik = data.drop_duplicates()
    if len(unik) < len(data):
        st.info(f"{len(data) - len(unik)} baris berfitur sama dihitung sekali, supaya tidak ada di latih dan uji.")
    jumlah = unik.y.value_counts()
    if any(jumlah.get(k, 0) < 5 for k in range(3)):
        st.error("Tiap kelas (Normal, Pendek, Sangat Pendek) butuh minimal 5 baris. Jumlah sekarang: "
                 + ", ".join(f"{n} {int(jumlah.get(k, 0))}" for k, n in enumerate(KELAS)) + ".")
        return
    ringkas, matriks, n_latih, n_uji = bandingkan(unik[FITUR], unik.y.astype(int))
    st.subheader("Hasil perbandingan")
    st.write(f"Data latih {n_latih} baris, data uji {n_uji} baris (80:20 berstrata).")
    st.dataframe(ringkas, hide_index=True)
    st.bar_chart(ringkas.set_index("Skenario")[["Macro-F1", "Recall Sangat Pendek"]], stack=False, horizontal=True,
                 color=["#0F7B55", "#C47F00"])
    with st.expander("Confusion matrix tiap skenario"):
        for nama, m in matriks.items():
            st.write(nama)
            st.dataframe(m)
    st.download_button("Unduh tabel perbandingan (Excel)", ke_excel(ringkas), "perbandingan_model.xlsx",
                       on_click="ignore")


def banding_tanpa_label(bersih):
    st.warning("File tidak punya kolom status_tbu (status asli), jadi accuracy tidak bisa dihitung. "
               "Yang dibandingkan hanya tebakan tiap model, dilatih dari data latih aplikasi.")
    d = muat()
    tebakan = {nama: [KELAS[i] for i in latih_skenario(model, berbobot, d[FITUR], d.label).predict(bersih[FITUR])]
               for nama, model, berbobot in SKENARIO}
    st.subheader("Jumlah balita per kelas menurut tiap model")
    st.dataframe(pd.DataFrame({n: pd.Series(v).value_counts() for n, v in tebakan.items()})
                 .reindex(KELAS).fillna(0).astype(int))
    hasil = bersih.drop(columns="jk").assign(**tebakan)
    st.subheader("Tebakan per balita")
    st.dataframe(hasil, hide_index=True)
    st.download_button("Unduh tebakan (Excel)", ke_excel(hasil), "tebakan_model.xlsx", on_click="ignore")


def proses_unggahan(f, duplikat, imt):
    t = baca(f)
    if t is None:
        return
    bersih, dibuang = periksa(t, duplikat, imt)
    st.subheader("Proses cleansing")
    a, b, c = st.columns(3)
    a.metric("Baris diunggah", len(t))
    b.metric("Baris dibuang", len(dibuang))
    c.metric("Baris dinilai", len(bersih))
    st.subheader("Temuan pada file Anda")
    ringkas = temuan(t, dibuang, duplikat, imt)
    for kolom, (nama, jumlah) in zip(st.columns(len(ringkas)), ringkas.items()):
        kolom.metric(nama, jumlah)
    st.caption("Satuannya baris. Baris dengan lebih dari satu masalah dihitung sekali. "
               "Data tidak valid: bukan angka, jenis_kelamin salah, atau usia/berat/tinggi di luar rentang.")
    rinci = kosong_per_kolom(t)
    if rinci[["Kosong", "Bukan angka"]].to_numpy().any():
        st.write("Rincian sel bermasalah per kolom:")
        st.dataframe(rinci, hide_index=True)
    st.dataframe(langkah(dibuang, duplikat, imt), hide_index=True)
    if len(dibuang):
        tampil_dibuang(dibuang, "baris_dibuang.csv")
    else:
        st.success("Tidak ada baris yang dibuang.")
    if not bersih.empty:
        st.write("Unduh data bersih, lalu unggah di halaman **Bandingkan model**.")
        a, b = st.columns(2)
        a.download_button("Unduh data bersih (Excel)", lambda data=bersih.copy(): ke_excel(data), "data_bersih.xlsx",
                          type="primary", on_click="ignore")
        b.download_button("Unduh data bersih (CSV)", bersih.to_csv(index=False), "data_bersih.csv", "text/csv",
                          on_click="ignore")
    if bersih.empty:
        st.warning("Tidak ada baris yang tersisa untuk dinilai.")
        return
    st.subheader("Hasil klasifikasi")
    bersih["jk"] = (bersih.jenis_kelamin == "Perempuan").astype(int)
    pilihan = st.selectbox("Urutkan berdasarkan", [k for k, v in URUTAN.items() if v[0] == "skor_risiko" or v[0] in bersih])
    hasil = urutkan(nilai(bersih).drop(columns="jk"), pilihan)
    st.dataframe(hasil, hide_index=True)
    st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False), "hasil_klasifikasi.csv", "text/csv")


def halaman_satu():
    st.header("Periksa satu balita")
    kiri, kanan = st.columns(2, gap="large")
    with kiri, st.form("f"):
        a, b = st.columns(2)
        usia = a.number_input("Usia (bulan)", 0, 24, 12)
        jk = b.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan"])
        bb = a.number_input("Berat badan (kg)", 1.0, 17.2, 9.0, 0.1)
        tb = b.number_input("Panjang/tinggi badan (cm)", 42.6, 97.6, 74.0, 0.1)
        kirim = st.form_submit_button("Klasifikasikan", type="primary")
    with kanan:
        if not kirim:
            st.info("Isi data balita, lalu klik Klasifikasikan. Hasil muncul di sini.")
            return
        x = pd.DataFrame([{"usia_bulan": usia, "jk": int(jk == "Perempuan"), "bb_kg": bb, "tb_cm": tb}])
        p = latih().predict_proba(x[FITUR])[0]
        teks, latar = WARNA_KELAS[KELAS[p.argmax()]]
        st.markdown(f'<div class="kartu" style="color:{teks};background:{latar}">Hasil klasifikasi'
                    f'<b>{KELAS[p.argmax()]}</b>Skor risiko (Pendek + Sangat Pendek): {p[1] + p[2]:.1%}</div>',
                    unsafe_allow_html=True)
        st.bar_chart(pd.DataFrame({"probabilitas": p}, index=KELAS), color="#0F7B55", horizontal=True, sort=False)


def halaman_daftar():
    st.header("Periksa daftar balita")
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        f = st.file_uploader("Unggah CSV (kolom: nama, usia_bulan, jenis_kelamin, bb_kg, tb_cm)", type=["csv", "xlsx"])
    with kanan:
        st.write("Pemeriksaan cleansing yang dipakai:")
        st.checkbox("Nilai kosong, tidak valid, atau di luar rentang (wajib)",
                    value=True, disabled=True)
        cek_dup = st.checkbox("Hapus duplikat (baris sama persis)", value=True)
        cek_imt = st.checkbox("Buang IMT di luar 7-30", value=True)
    if f:
        proses_unggahan(f, cek_dup, cek_imt)


def halaman_banding():
    st.header("Bandingkan Naive Bayes dan Random Forest")
    st.write("Unggah data bersih hasil unduhan dari halaman Daftar balita. Kolom `status_tbu` (status asli) "
             "dibutuhkan untuk menghitung accuracy, macro-F1, dan recall. Model memakai scikit-learn, bukan Spark.")
    f = st.file_uploader("Unggah data bersih (Excel atau CSV)", type=["xlsx", "csv"], key="banding")
    if st.button("Hitung perbandingan", type="primary", disabled=f is None):
        with st.spinner("Melatih empat skenario model..."):
            proses_banding(f)


def halaman_cleansing():
    st.header("Cleansing data latih")
    n_mentah, n_bersih, dibuang = cleansing_latih()
    st.write("Data latih (`data/stunting_wasting_dataset.csv`) dibersihkan dengan semua pemeriksaan "
             "sebelum model dilatih.")
    a, b, c = st.columns(3)
    a.metric("Data mentah", f"{n_mentah:,}".replace(",", "."))
    b.metric("Dibuang", f"{len(dibuang):,}".replace(",", "."))
    c.metric("Data bersih", f"{n_bersih:,}".replace(",", "."))
    st.dataframe(langkah(dibuang), hide_index=True, width="stretch")
    st.caption("IMT = berat (kg) dibagi tinggi (m) kuadrat. IMT di luar 7-30 dianggap salah ukur atau salah catat.")
    tampil_dibuang(dibuang, "baris_dibuang_data_latih.csv")


def halaman_distribusi():
    st.header("Distribusi kelas data latih")
    d = muat()
    a, b, c = st.columns(3)
    a.metric("Rekaman bersih", f"{len(d):,}".replace(",", "."))
    b.metric("Pendek", f"{(d.label == 1).mean():.2%}")
    c.metric("Sangat Pendek", f"{(d.label == 2).mean():.2%}")
    st.bar_chart(d.label.map(dict(enumerate(KELAS))).value_counts(), color="#0F7B55", horizontal=True)


def halaman_cara():
    st.header("Cara kerja kelas dan skor risiko")
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader("Kelas")
        st.write("Kelas ditentukan model **Random Forest** (scikit-learn): 100 pohon keputusan, kedalaman maksimal 10, "
                 "bobot kelas seimbang. Masukannya empat hal: usia, jenis kelamin, berat badan, dan tinggi badan. "
                 "Tiap pohon memberi suara untuk Normal, Pendek, atau Sangat Pendek. Suara 100 pohon dirata-rata "
                 "menjadi probabilitas tiap kelas, dan kelas dengan probabilitas tertinggi menjadi hasil.")
        st.subheader("Skor risiko")
        st.write("Skor risiko = probabilitas **Pendek** + probabilitas **Sangat Pendek**. Skornya adalah keyakinan "
                 "model bahwa anak itu saat ini tidak Normal, bukan ramalan kondisi di masa depan.")
        st.subheader("Dari mana model belajar")
        st.write(f"Model dilatih dari {len(muat()):,} data bersih berlabel status TB/U. ".replace(",", ".") +
                 "Label itu ditentukan oleh aturan antropometri (usia, jenis kelamin, tinggi badan), jadi model meniru "
                 "aturan tersebut dan bukan menemukan penyebab stunting.")
    with kanan:
        st.subheader("Seberapa besar tiap masukan dipakai model")
        penting = pd.Series(latih().feature_importances_, index=[NAMA_FITUR[k] for k in FITUR])
        st.bar_chart(penting, color="#0F7B55", horizontal=True)


def main():
    st.set_page_config(page_title="Status TB/U Balita", page_icon=":material/child_care:", layout="wide")
    st.markdown(GAYA, unsafe_allow_html=True)
    st.logo(LOGO, size="large")
    menu = st.navigation([
        st.Page(halaman_satu, title="Satu balita", icon=":material/child_care:", default=True),
        st.Page(halaman_daftar, title="Daftar balita (CSV)", icon=":material/upload_file:"),
        st.Page(halaman_banding, title="Bandingkan model", icon=":material/compare_arrows:"),
        st.Page(halaman_cleansing, title="Cleansing data latih", icon=":material/cleaning_services:"),
        st.Page(halaman_distribusi, title="Distribusi kelas", icon=":material/bar_chart:"),
        st.Page(halaman_cara, title="Cara kerja model", icon=":material/help:"),
    ])
    st.sidebar.caption("Prototipe. Data latih sintetis; model meniru aturan antropometri. Bukan alat diagnosis.")
    menu.run()


if __name__ == "__main__":
    main()
