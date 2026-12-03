# Plan Kelompok 4: Deteksi Dini Stunting (GitHub → VS Code → Colab)

Kondisi laptop saat plan dibuat: Git 2.45.1, VS Code 1.148.0, Python 3.12, Java 24, GitHub CLI (`gh`) belum terpasang (tidak diperlukan).

Pembagian tempat kerja: **VS Code** untuk mengedit kode, menjalankan skrip pandas, dan membuat prototipe. **Google Colab** untuk PySpark, karena PySpark 3.5.3 tidak mendukung Java 24. **GitHub** untuk menyimpan kode bersama.

## Tahap 1. Buat repository di GitHub

- [ ] Masuk ke https://github.com (buat akun sendiri bila belum punya).
- [ ] Klik **New repository**. Nama: `stunting-k4`. Pilih **Private**. Centang **Add a README file**. `.gitignore`: **Python**. Klik **Create repository**.
- [ ] Buka **Settings → Collaborators → Add people**, undang dua anggota lain.

## Tahap 2. Clone ke VS Code

Simpan repository di luar OneDrive agar sinkronisasi tidak mengganggu folder `.git`. Ganti `USERNAME` dengan nama akun GitHub.

```powershell
New-Item -ItemType Directory -Force D:\Projects
```

```powershell
git clone https://github.com/USERNAME/stunting-k4.git D:\Projects\stunting-k4
```

```powershell
code D:\Projects\stunting-k4
```

- [ ] Saat jendela login GitHub muncul, masuk lewat browser.
- [ ] Di VS Code, pasang ekstensi **Python** dan **Jupyter** (Microsoft).

Periksa identitas Git. Nama saat ini `Jeremiah Reeno`; setiap anggota memakai nama dan email sendiri.

```powershell
git config --global user.email "EMAIL_GITHUB_ANDA"
```

## Tahap 3. Susun folder dan salin berkas

```
stunting-k4/
├── data/        stunting_wasting_dataset.csv
├── notebooks/   p1_cleaning_spark_colab.ipynb
├── src/         p1_cleaning.py, buat_laporan.py, stunting_nb_rf_pyspark.py
├── app/         app.py (pertemuan 5)
├── docs/        Laporan_Pertemuan_1.md, plan.md
├── requirements.txt
├── .gitignore
└── README.md
```

Jalankan di terminal VS Code (**Terminal → New Terminal**):

```powershell
New-Item -ItemType Directory -Force data, notebooks, src, app, docs
```

```powershell
$asal = "D:\onedrive\OneDrive\Documents\Semester 7"
```

```powershell
Copy-Item "$asal\Big data\UTS\stunting_wasting_dataset.csv" data\
```

```powershell
Copy-Item "$asal\Big data\UTS\stunting_nb_rf_pyspark.py" src\
```

```powershell
Copy-Item "$asal\Skripsi\Proposal\k4_pertemuan1\p1_cleaning.py", "$asal\Skripsi\Proposal\k4_pertemuan1\buat_laporan.py" src\
```

```powershell
Copy-Item "$asal\Skripsi\Proposal\k4_pertemuan1\p1_cleaning_spark_colab.ipynb" notebooks\
```

```powershell
Copy-Item "$asal\Skripsi\Proposal\k4_pertemuan1\Laporan_Pertemuan_1.md", "$asal\Skripsi\Proposal\plan.md" docs\
```

- [ ] Buat `requirements.txt` berisi:

```
pandas
numpy
matplotlib
scikit-learn
streamlit
```

- [ ] Tambahkan di akhir `.gitignore`:

```
hasil/
.venv/
```

Tautan gambar di `Laporan_Pertemuan_1.md` mengarah ke folder `hasil/`, sehingga gambar tidak tampil di GitHub kecuali berkas PNG disalin ke `docs/hasil/` dan di-commit dengan `git add -f docs/hasil/*.png`.

## Tahap 4. Siapkan Python dan uji jalan

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe src\p1_cleaning.py data\stunting_wasting_dataset.csv hasil
```

Tanda berhasil: keluaran memuat `"n_bersih": 91170`.

```powershell
.\.venv\Scripts\python.exe src\buat_laporan.py
```

## Tahap 5. Commit dan push

```powershell
git add .
```

```powershell
git status
```

```powershell
git commit -m "Pertemuan 1: cleaning data dan distribusi kelas"
```

```powershell
git push
```

Alur kerja kelompok: jalankan `git pull` sebelum mulai, lalu `git add`, `git commit`, `git push` setelah selesai. Dua orang sebaiknya tidak mengedit notebook yang sama bersamaan.

## Tahap 6. Jalankan Spark di Colab

- [ ] Buka https://colab.research.google.com → **File → Open notebook → GitHub**.
- [ ] Centang **Include private repos**, beri izin, pilih `notebooks/p1_cleaning_spark_colab.ipynb`.
- [ ] Unggah `stunting_wasting_dataset.csv` ke panel **Files**.
- [ ] **Runtime → Run all**. Cocokkan hasil: 7.308 duplikat, 91.170 rekaman bersih.
- [ ] **File → Save a copy in GitHub** agar keluaran tersimpan di repository.

## Tahap 7. Jadwal per pertemuan

| Pertemuan | Pekerjaan | Berkas | Selesai bila |
|---|---|---|---|
| 1 | Cleaning, duplikat, IMT, distribusi kelas | `notebooks/p1_...ipynb` | Notebook Colab jalan penuh |
| 2 | Fitur, label TB/U, bobot kelas, keputusan circularity | `notebooks/p2_fitur.ipynb` | Data siap model dan dokumentasi label |
| 3 | Empat skenario NB dan RF | `notebooks/p3_model.ipynb` | Empat model terlatih |
| 4 | Akurasi, macro-F1, recall per kelas, waktu 1 dan 2 core | `notebooks/p4_evaluasi.ipynb` | Tabel evaluasi dan analisis |
| 5 | Prototipe klasifikasi dan skor risiko | `app/app.py` | Aplikasi jalan di laptop |

## Tahap 8. Prototipe (pertemuan 5)

Aplikasi Streamlit satu halaman: masukan usia, jenis kelamin, berat, dan tinggi badan; keluaran kelas TB/U, probabilitas, skor risiko, dan daftar balita terurut. Model dilatih ulang dengan scikit-learn agar aplikasi tidak memerlukan Spark, dan perbedaan ini ditulis di laporan.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

## Keputusan terbuka (bahas dengan dosen sebelum pertemuan 2)

- [ ] **Circularity:** label TB/U dihitung dari usia, jenis kelamin, dan tinggi badan. Pembingkaian yang didukung data sekarang adalah otomatisasi aturan WHO, bukan prediksi.
- [ ] **Data sintetis:** pengunggah Kaggle menyebut dataset sintetis. Tulis di Batasan Masalah.
- [ ] **Saringan IMT 7–30:** tetap dipakai atau diganti flag z-score WHO.
- [ ] **Duplikat:** laporkan hasil dengan dan tanpa deduplikasi.
