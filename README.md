# Kelompok 4: Deteksi Dini Stunting pada Balita

Perbandingan Gaussian Naive Bayes dan Random Forest (Apache Spark) untuk klasifikasi status TB/U.

## Menjalankan (PowerShell, dari folder proyek)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\p1_cleaning.py data\stunting_wasting_dataset.csv hasil
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Notebook Spark di `notebooks/` dijalankan di Google Colab.

## Catatan data
Dataset disebut sintetis oleh pengunggah Kaggle. Label TB/U ditentukan oleh usia, jenis kelamin, dan tinggi badan,
sehingga model meniru aturan antropometri dan tidak memprediksi kondisi mendatang.
