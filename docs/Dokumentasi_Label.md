# Pertemuan 2: Fitur, Label TB/U, dan Bobot Kelas

Dibuat dengan `notebooks/p2_fitur.ipynb` (Apache Spark 3.5.3).

## Fitur

| Fitur | Asal | Keterangan |
|---|---|---|
| `usia_bulan` | Umur (bulan) | 0 sampai 24 |
| `jk` | Jenis Kelamin | Laki-laki = 0, Perempuan = 1 |
| `bb_kg` | Berat Badan (kg) | |
| `tb_cm` | Tinggi Badan (cm) | |

`status_bbtb` (Wasting) tidak dipakai. IMT hanya dipakai untuk cleaning.

## Label

Label diambil dari kolom `Stunting` pada dataset. Kelompok tidak menghitungnya sendiri.

| Status di dataset | Kelas | `label` | Arti menurut standar WHO (TB/U) |
|---|---|---|---|
| Normal | Normal | 0 | -2 SD atau lebih |
| Tall | Normal | 0 | Digabung ke Normal |
| Stunted | Pendek | 1 | -3 SD sampai kurang dari -2 SD |
| Severely Stunted | Sangat Pendek | 2 | Kurang dari -3 SD |

Status selain empat di atas dibuang, tidak dianggap Normal.

## Pembagian data

80:20 berstrata per kelas, seed 42. Urutan acak memakai hash isi baris, sehingga pembagian sama setiap kali dijalankan.

| Kelas | Latih | Uji | Bobot kelas (latih) |
|---|---|---|---|
| Normal | 57.321 | 14.330 | 0,4241 |
| Pendek | 11.706 | 2.927 | 2,0769 |
| Sangat Pendek | 3.909 | 977 | 6,2195 |
| Total | 72.936 | 18.234 | |

Bobot dihitung dari data latih saja dengan rumus n / (3 x n_k). Data uji tidak diberi bobot.

Hasil disimpan di `hasil/p2_latih.csv` (kolom tambahan `bobot_kelas`) dan `hasil/p2_uji.csv`.

## Pemeriksaan leakage

- Cleaning dan penghapusan duplikat dilakukan sebelum pembagian.
- Tidak ada baris dengan fitur sama di data latih dan data uji.
- Bobot kelas tidak memakai informasi dari data uji.

## Circularity (usulan, menunggu persetujuan dosen)

Label TB/U ditentukan oleh usia, jenis kelamin, dan tinggi badan, yang juga menjadi fitur. Pohon keputusan dengan tiga fitur itu mencapai akurasi 100% pada validasi silang, sedangkan tanpa tinggi badan 78,45%, setara tebakan kelas mayoritas.

Pembagian data yang benar tidak menghilangkan circularity ini.

Usulan: penelitian dibingkai sebagai **otomatisasi klasifikasi TB/U**, bukan prediksi. Circularity ditulis di Batasan Masalah.

- [ ] Disetujui dosen
