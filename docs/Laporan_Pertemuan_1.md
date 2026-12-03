# Laporan Pertemuan 1 Kelompok 4: Pembersihan Data dan Distribusi Kelas TB/U

## 1. Profil data

Dataset stunting_wasting_dataset.csv berisi 100.000 rekaman dengan enam kolom dan tidak memiliki nilai kosong. Usia berada pada rentang 0–24 bulan, tinggi badan 42,6–97,6 cm, dan berat badan 1,0–17,2 kg. Kolom status TB/U memuat empat kategori, dan kategori Tall digabungkan ke kelas Normal. Halaman Kaggle dataset ini berjudul “Stunting Wasting Dataset (Synthetic)” dengan pengunggah Jabir Muktabir, sehingga data tersebut bersifat sintetis menurut pengunggahnya. Digit desimal tinggi badan tersebar hampir seragam (sekitar 10% per digit), berbeda dengan pola pembulatan yang lazim pada data penimbangan lapangan.

## 2. Alur pembersihan

Pembersihan dilakukan dalam dua langkah penyaringan setelah pemeriksaan nilai kosong. Penghapusan duplikat identik membuang 7.308 rekaman. Saringan IMT membuang 1.522 rekaman, terdiri atas 694 rekaman di bawah 7 kg/m² dan 828 rekaman di atas 30 kg/m². Data akhir berjumlah 91.170 rekaman dan sesuai dengan angka pada artikel.

**Tabel 1.** Alur pembersihan

| Tahap | Rekaman dibuang | Sisa rekaman |
|---|---|---|
| Data mentah | – | 100.000 |
| Pemeriksaan nilai kosong | 0 | 100.000 |
| Hapus duplikat identik | 7.308 | 92.692 |
| Saring IMT di luar 7–30 kg/m² | 1.522 | 91.170 |

![Alur pembersihan](hasil/g1_alur_pembersihan.png)

**Gambar 1.** Alur pembersihan

## 3. Distribusi kelas

Data bersih tetap tidak seimbang karena kelas Normal mencakup 78,59% rekaman, sedangkan kelas Sangat Pendek hanya 5,36%. Bobot kelas dihitung dengan rumus n / (3 × n_k). Satu rekaman Sangat Pendek memperoleh bobot 14,67 kali bobot rekaman Normal. Nilai bobot ini menjadi masukan parameter weightCol pada pertemuan berikutnya.

**Tabel 2.** Distribusi kelas

| Kelas | Mentah | % mentah | Bersih | % bersih | Bobot kelas |
|---|---|---|---|---|---|
| Normal | 78.021 | 78,02% | 71.651 | 78,59% | 0,4241 |
| Pendek | 16.160 | 16,16% | 14.633 | 16,05% | 2,0768 |
| Sangat Pendek | 5.819 | 5,82% | 4.886 | 5,36% | 6,2198 |

![Distribusi kelas](hasil/g2_distribusi_kelas.png)

**Gambar 2.** Distribusi kelas

## 4. Temuan kritis pada duplikat dan saringan IMT

Dataset tidak memiliki identitas anak, sehingga rekaman identik belum tentu merupakan entri ganda. Dua anak dengan jenis kelamin, usia, tinggi, dan berat yang sama dapat muncul secara kebetulan, sehingga hasil model sebaiknya dilaporkan dengan dan tanpa penghapusan duplikat. Saringan IMT membuang 8,38% kelas Sangat Pendek, tetapi hanya 0,93% kelas Normal. Batas 7–30 kg/m² ditetapkan tim dan tidak memiliki rujukan yang ditemukan. WHO menandai nilai tidak wajar dengan z-score per indeks, misalnya TB/U di luar −6 sampai +6 SD dan IMT/U di luar −5 sampai +5 SD, sehingga saringan tersebut perlu diganti atau dibandingkan pada pertemuan 2.

**Tabel 3.** Temuan kritis pada duplikat dan saringan IMT

| Kelas | Duplikat dibuang | Dibuang saringan IMT | % kelas terbuang oleh IMT |
|---|---|---|---|
| Normal | 5.701 | 669 | 0,93% |
| Pendek | 1.121 | 406 | 2,70% |
| Sangat Pendek | 486 | 447 | 8,38% |

![Temuan kritis pada duplikat dan saringan IMT](hasil/g3_histogram_imt.png)

**Gambar 3.** Temuan kritis pada duplikat dan saringan IMT

## 5. Validasi label TB/U (circularity)

Pada setiap kombinasi jenis kelamin dan usia, kelas TB/U terurut sempurna menurut tinggi badan dengan 0 rekaman pelanggar. Pohon keputusan dengan masukan jenis kelamin, usia, dan tinggi badan mencapai akurasi 100,00%. Tanpa tinggi badan, akurasi turun menjadi 78,45%, setara dengan tebakan kelas mayoritas. Hasil ini membuktikan bahwa label merupakan fungsi pasti dari fitur masukan. Model pada desain sekarang hanya meniru aturan standar antropometri, sehingga hasilnya tidak boleh disebut prediksi atau deteksi dini.

**Tabel 4.** Validasi label TB/U (circularity)

| Fitur pohon keputusan (5-fold CV) | Akurasi |
|---|---|
| JK + usia + TB, kedalaman bebas | 100,00% |
| JK + usia + TB, kedalaman 8 | 90,09% |
| JK + usia + BB (tanpa TB) | 78,45% |
| Tebakan kelas mayoritas | 78,59% |

![Validasi label TB/U (circularity)](hasil/g4_tb_vs_usia_circularity.png)

**Gambar 4.** Validasi label TB/U (circularity)

## 6. Keputusan untuk pertemuan 2

Pilihan pertama adalah membingkai penelitian sebagai otomatisasi klasifikasi TB/U, dengan aturan z-score WHO sebagai pembanding dan pernyataan circularity pada Batasan Masalah. Pilihan kedua adalah mengganti fitur dengan faktor risiko non-antropometri, seperti berat lahir, ASI eksklusif, dan sanitasi, yang memerlukan dataset baru. Pilihan ketiga adalah memprediksi status 3–6 bulan ke depan dari data longitudinal per anak. Dataset saat ini hanya mendukung pilihan pertama. Keputusan tersebut perlu disepakati kelompok dan dosen sebelum pemodelan diulang.

## 7. Progres pengolahan, aplikasi, dan visualisasi

| Pertemuan | Target | Status |
|---|---|---|
| 1 | Cleaning, duplikasi, IMT, distribusi kelas | Selesai (pandas); notebook Spark belum dijalankan ulang |
| 2 | Fitur, label TB/U, class weighting | Bobot dan label sudah ada; keputusan circularity belum |
| 3 | Empat skenario NB dan RF | Pernah dijalankan untuk artikel UTS; perlu diulang bila desain berubah |
| 4 | Evaluasi metrik dan waktu komputasi | Ada hasil dari artikel UTS; perlu diulang bila desain berubah |
| 5 | Prototipe aplikasi/dashboard skor risiko | Belum dibuat |
