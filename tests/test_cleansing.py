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

print("SEMUA UJI LOLOS")
