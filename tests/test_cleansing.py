"""Uji cleansing. Jalankan: python tests/test_cleansing.py"""
import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app


def baris(**ubah):
    return {"usia_bulan": 12, "jenis_kelamin": "Perempuan", "bb_kg": 9.0, "tb_cm": 74.0, **ubah}


def alasan(**ubah):
    """Alasan baris dibuang, atau "" bila lolos."""
    _, dibuang = app.periksa(pd.DataFrame([baris(**ubah)]))
    return dibuang.alasan.iloc[0] if len(dibuang) else ""


# positif: data wajar lolos, termasuk tepat di batas
assert alasan() == ""
assert alasan(usia_bulan=0) == ""
assert alasan(usia_bulan=24) == ""
assert alasan(bb_kg=7.0, tb_cm=100.0) == ""        # IMT tepat 7
assert alasan(bb_kg=30.0, tb_cm=100.0) == ""       # IMT tepat 30
assert alasan(jenis_kelamin=" laki-laki ") == ""   # spasi dan huruf kecil dirapikan
assert alasan(bb_kg="9.0") == ""                   # angka berbentuk teks

# negatif: setiap jenis kesalahan ditolak dengan alasan yang benar
assert alasan(bb_kg=None) == app.KOSONG
assert alasan(bb_kg="sembilan") == app.KOSONG
assert alasan(bb_kg="8,5") == app.KOSONG           # koma desimal
assert alasan(jenis_kelamin=None) == app.KOSONG
assert alasan(jenis_kelamin="Pria") == app.JK_SALAH
assert alasan(usia_bulan=-1) == app.RENTANG
assert alasan(usia_bulan=25) == app.RENTANG
assert alasan(tb_cm=-74.0) == app.RENTANG
assert alasan(tb_cm=0) == app.RENTANG
assert alasan(bb_kg=0) == app.RENTANG
assert alasan(bb_kg=6.99, tb_cm=100.0) == app.IMT
assert alasan(bb_kg=30.01, tb_cm=100.0) == app.IMT

# duplikat: satu disimpan; beda nama bukan duplikat; bisa dimatikan
dua = pd.DataFrame([baris(), baris()])
assert len(app.periksa(dua)[0]) == 1
assert len(app.periksa(dua, duplikat=False)[0]) == 2
assert len(app.periksa(pd.DataFrame([baris(nama="Ani"), baris(nama="Budi")]))[0]) == 2

# berkas tanpa baris data
kosong, dibuang = app.periksa(pd.DataFrame(columns=app.WAJIB))
assert kosong.empty and dibuang.empty

# data latih: angka harus sama dengan laporan pertemuan 1
n_mentah, n_bersih, dibuang = app.cleansing_latih()
assert (n_mentah, n_bersih) == (100000, 91170)
assert dibuang.alasan.value_counts().to_dict() == {app.DUPLIKAT: 7308, app.IMT: 1522}

# berkas rusak tidak boleh membuat aplikasi crash
for isi in [b"", b"\x83\x00\xff", b'a,b\n"1,2']:
    app.proses_unggahan(io.BytesIO(isi), True, True)

# urutan hasil
anak = pd.DataFrame({"nama": ["Anak 10", "anak 2", None, "Budi"], "usia_bulan": [3, 20, 1, 12]})
assert app.urutkan(anak, "Nama (A-Z)").usia_bulan.tolist() == [20, 3, 12, 1]   # nama kosong di akhir
assert app.urutkan(anak, "Nama (Z-A)").usia_bulan.tolist() == [12, 3, 20, 1]
assert app.urutkan(anak, "Usia (termuda)").usia_bulan.tolist() == [1, 3, 12, 20]

# temuan: tiap baris dihitung sekali dan totalnya sama dengan baris dibuang
campur = pd.DataFrame([baris(), baris(), baris(bb_kg=None), baris(bb_kg="x"), baris(usia_bulan=30),
                       baris(bb_kg=16.0, tb_cm=60.0), baris(bb_kg=None, usia_bulan=None)])
_, d_all = app.periksa(campur)
assert app.temuan(campur, d_all) == {"Data kosong": 2, "Data tidak valid": 2, "Duplikat": 1, "IMT tidak wajar": 1}
assert sum(app.temuan(campur, d_all).values()) == len(d_all)
_, d_min = app.periksa(campur, duplikat=False, imt=False)
assert app.temuan(campur, d_min, False, False)["Duplikat"] == "Tidak dicek"
rinci = app.kosong_per_kolom(campur).set_index("Kolom")
assert (rinci.loc["bb_kg", "Kosong"], rinci.loc["bb_kg", "Bukan angka"], rinci.loc["usia_bulan", "Kosong"]) == (2, 1, 1)
bersih_semua = pd.DataFrame([baris()])
assert sum(app.temuan(bersih_semua, app.periksa(bersih_semua)[1]).values()) == 0

# perbandingan empat skenario
d = app.muat().sample(3000, random_state=1)
ringkas, matriks, n_latih, n_uji = app.bandingkan(d[app.FITUR], d.label)
assert len(ringkas) == 4 and (n_latih, n_uji) == (2400, 600)
assert all(m.to_numpy().sum() == 600 for m in matriks.values())
assert ringkas[["Accuracy", "Macro-F1"]].apply(lambda k: k.between(0, 1).all()).all()


def unggah(df, nama):
    isi = io.BytesIO(app.ke_excel(df) if nama.endswith("xlsx") else df.to_csv(index=False).encode())
    isi.name = nama
    return isi


# berkas Excel dan CSV terbaca sama; berkas rusak ditolak tanpa crash
contoh = pd.DataFrame([baris(), baris(usia_bulan=6)])
pd.testing.assert_frame_equal(app.baca(unggah(contoh, "a.xlsx")), app.baca(unggah(contoh, "a.csv")), check_dtype=False)
rusak = io.BytesIO(b"bukan excel")
rusak.name = "rusak.xlsx"
assert app.baca(rusak) is None
# jalur negatif: kotor, tanpa baris, kelas kurang, status asing; jalur tanpa label
for df in [pd.DataFrame([baris(), baris()]), pd.DataFrame(columns=app.WAJIB),
           pd.DataFrame([baris(status_tbu="Normal")]), pd.DataFrame([baris(status_tbu="Entah")]), contoh]:
    app.proses_banding(unggah(df, "b.xlsx"))

# daftar prioritas
def siap(*isi):
    d = pd.DataFrame(list(isi))
    d["jk"] = (d.jenis_kelamin == "Perempuan").astype(int)
    return d


p = app.prioritas(siap(baris(nama="N", status_tbu="Normal"), baris(nama="P", status_tbu="Stunted"),
                       baris(nama=None, status_tbu="Severely Stunted"), baris(nama="T", status_tbu="Tall")))
assert p.nama.tolist() == ["Anak 3", "P"] and p.urutan.tolist() == [1, 2]
assert p.status.tolist() == ["Sangat Pendek", "Pendek"]
assert app.prioritas(siap(baris(status_tbu="Normal"))).empty
tanpa = app.prioritas(siap(baris(usia_bulan=24, tb_cm=72.0), baris()))   # tanpa nama dan status
assert tanpa.nama.tolist() == ["Anak 1"] and tanpa.sumber_status.tolist() == ["Tebakan model"]

print("SEMUA UJI LOLOS")
