# Plan Kelompok 4: Deteksi Dini Stunting pada Balita

Mata kuliah Big Data, topik klasifikasi.
Metode: Gaussian Naive Bayes dan Random Forest di Apache Spark.

**Posisi sekarang: Pertemuan 2.**

## Ringkasan

| Pertemuan | Target | Luaran wajib | Status |
|---|---|---|---|
| 1 | Cleaning, duplikasi, IMT, distribusi kelas | Dataset bersih dan laporan distribusi kelas | Selesai, belum di-commit |
| 2 | Fitur, label TB/U, class weighting | Dataset siap modeling dan dokumentasi label | Selesai, circularity menunggu dosen |
| 3 | Empat skenario NB dan RF | Notebook eksperimen Spark | Belum |
| 4 | Accuracy, macro-F1, recall per kelas, waktu komputasi | Tabel evaluasi dan analisis kelas minoritas | Belum |
| 5 | Prototipe klasifikasi dan skor risiko | Aplikasi atau dashboard | Draf awal sudah ada |

`src/stunting_nb_rf_pyspark.py` sudah memuat draf untuk pertemuan 2 sampai 4. Hasilnya perlu diperiksa dan dijalankan ulang sebelum dipakai.

## Pertemuan 1: cleaning dan distribusi kelas

Sudah ada:

- [x] Cleaning versi pandas (`src/p1_cleaning.py`): 100.000 baris, 7.308 duplikat, 1.522 IMT di luar 7-30, sisa 91.170.
- [x] Distribusi kelas: Normal 71.651 (78,59%), Pendek 14.633 (16,05%), Sangat Pendek 4.886 (5,36%).
- [x] Laporan (`docs/Laporan_Pertemuan_1.md`).
- [x] Proses cleansing tampil di aplikasi (revisi dosen).

Sisa pekerjaan:

- [x] `notebooks/p1_cleaning_spark_colab.ipynb` dijalankan lokal (Spark 3.5.3, tanpa penulisan parquet). Angkanya sama dengan versi pandas.
- [x] Uji cleansing positif, negatif, dan batas (`python tests/test_cleansing.py`).
- [ ] Cari rujukan untuk batas IMT 7-30, atau bandingkan dengan flag z-score WHO (TB/U di luar -6 sampai +6 SD, IMT/U di luar -5 sampai +5 SD).
- [ ] Siapkan penjelasan kelas dan skor risiko untuk dosen (tab "Cara kerja kelas dan skor").
- [ ] Commit dan push perubahan.

Syarat selesai sudah terpenuhi: notebook Spark jalan dan angkanya sama dengan laporan.

## Pertemuan 2: fitur, label, dan bobot kelas

- [ ] Putuskan penanganan circularity bersama dosen (lihat bagian di bawah).
- [x] Dokumentasikan label (`docs/Dokumentasi_Label.md`): Severely Stunted = Sangat Pendek (2), Stunted = Pendek (1), Normal dan Tall = Normal (0).
- [x] Tetapkan fitur: `usia_bulan`, `jk`, `bb_kg`, `tb_cm`.
- [x] Bagi data 80:20 berstrata lebih dulu, lalu hitung bobot kelas dari data latih saja (`notebooks/p2_fitur.ipynb`). `src/stunting_nb_rf_pyspark.py` masih memakai cara lama; jangan dipakai untuk pertemuan 3.

Selesai bila data latih dan data uji tersimpan, dan dokumen label sudah ditulis.

## Pertemuan 3: empat skenario

| Skenario | Model | Bobot kelas |
|---|---|---|
| A | Gaussian Naive Bayes | Tidak |
| B | Gaussian Naive Bayes | Ya |
| C | Random Forest | Tidak |
| D | Random Forest | Ya |

- [ ] Pindahkan eksperimen dari skrip ke notebook Colab.
- [ ] Pakai pembagian data yang sama untuk keempat skenario.
- [ ] Ubah pemilihan hiperparameter ke macro-F1. Skrip saat ini memakai weighted F1.

Selesai bila notebook menjalankan keempat skenario dari awal sampai akhir.

## Pertemuan 4: evaluasi

- [ ] Tabel accuracy, macro-F1, dan recall per kelas untuk A sampai D.
- [ ] Confusion matrix tiap skenario.
- [ ] Analisis khusus kelas Sangat Pendek: recall, precision, dan salah klasifikasi terbanyak.
- [ ] Waktu pelatihan dengan 1 dan 2 core, diulang 3 kali, lalu dirata-rata.

Selesai bila tabel evaluasi dan analisis kelas minoritas sudah ditulis.

## Pertemuan 5: prototipe

- [x] Draf aplikasi Streamlit (`app/app.py`): satu balita, daftar CSV, cleansing, skor risiko.
- [ ] Samakan pengaturan model aplikasi dengan skenario terbaik dari pertemuan 4.
- [ ] Tulis di laporan bahwa aplikasi memakai scikit-learn, bukan Spark.
- [ ] Tulis rancangan pemantauan balita:
  1. Kader mengunggah data pengukuran bulanan.
  2. Aplikasi membersihkan data dan menandai baris yang bermasalah.
  3. Aplikasi mengurutkan anak berdasarkan kelas dan skor risiko.
  4. Anak Sangat Pendek dan Pendek diukur ulang, lalu dirujuk ke tenaga kesehatan.

## Perhatian khusus: circularity dan data leakage

Label TB/U ditentukan oleh usia, jenis kelamin, dan tinggi badan, yang juga menjadi input model. Pemeriksaan awal membuktikannya:

| Input pohon keputusan | Akurasi (5-fold CV) |
|---|---|
| Jenis kelamin, usia, tinggi badan | 100,00% |
| Jenis kelamin, usia, berat badan (tanpa tinggi) | 78,45% |
| Selalu menebak Normal | 78,59% |

Menghapus tinggi badan tidak menyelesaikan masalah, karena akurasinya turun ke tingkat tebakan.

Pilihan:

1. **Otomatisasi klasifikasi TB/U** (disarankan untuk dataset ini). Nyatakan circularity di Batasan Masalah, tampilkan tabel di atas sebagai bukti, dan jangan menyebut hasilnya prediksi.
2. **Ganti fitur** dengan faktor risiko seperti berat lahir, ASI eksklusif, dan sanitasi. Butuh dataset baru.
3. **Prediksi status 3-6 bulan ke depan.** Butuh data riwayat per anak.

## Target akhir UAS

- [ ] Perbandingan empat skenario model.
- [ ] Evaluasi kemampuan mendeteksi kelas Sangat Pendek.
- [ ] Perbandingan waktu komputasi 1 dan 2 core.
- [ ] Rancangan penggunaan hasil untuk pemantauan balita.

## Batasan yang harus ditulis

- Dataset disebut sintetis oleh pengunggah Kaggle.
- Dataset tidak punya identitas anak, jadi baris yang sama belum tentu entri ganda. Laporkan hasil dengan dan tanpa penghapusan duplikat.
- Batas IMT 7-30 ditetapkan tim dan belum punya rujukan.
- Aplikasi ini prototipe, bukan alat diagnosis.
