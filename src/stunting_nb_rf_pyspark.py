# -*- coding: utf-8 -*-
"""
Eksperimen: Gaussian Naive Bayes vs Random Forest untuk klasifikasi status TB/U balita
Platform  : Apache Spark (PySpark MLlib)
Dataset   : stunting_wasting_dataset.csv (100.000 rekaman, usia 0-24 bulan)

Cara menjalankan di Google Colab:
    1. Unggah file ini dan stunting_wasting_dataset.csv ke Colab (panel Files).
    2. Jalankan di sel:  !pip install -q pyspark==3.5.3
    3. Jalankan di sel:  !python stunting_nb_rf_pyspark.py --data stunting_wasting_dataset.csv
    4. Hasil tersimpan di folder hasil/ (CSV dan JSON) untuk mengisi Tabel 2-6 naskah.

Cara menjalankan di komputer sendiri: pasang Java 8/11/17 dan Python 3.9+,
lalu `pip install pyspark==3.5.3 pandas` dan jalankan perintah langkah 3.

Urutan bagian skrip mengikuti tahap Data Analytics Life Cycle:
    Data Preparation -> Model Planning -> Model Building -> Communicate Results.
"""

import argparse
import json
import os
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import NaiveBayes, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
SEED = 42
KELAS = ["Normal", "Pendek", "Sangat Pendek"]          # indeks label 0, 1, 2
FITUR = ["usia_bulan", "jk", "bb_kg", "tb_cm"]
IMT_MIN, IMT_MAKS = 7.0, 30.0                          # batas penyaringan IMT (kg/m2)
FRAKSI_LATIH = 0.8
FRAKSI_SKALA = [0.10, 0.25, 0.50, 1.00]                # ukuran data uji skalabilitas
CORE_SKALA = sorted({1, 2, os.cpu_count() or 2})      # jumlah core Spark lokal (Colab gratis: 2)
ULANGAN = 3                                            # pengulangan per konfigurasi


def buat_spark(n_core="*", nama="stunting-nb-rf"):
    return (SparkSession.builder
            .appName(nama)
            .master(f"local[{n_core}]")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate())


# ---------------------------------------------------------------------------
# Tahap 2. Data Preparation
# ---------------------------------------------------------------------------
def siapkan_data(spark, path, log):
    mentah = spark.read.csv(path, header=True, inferSchema=True)
    df = (mentah
          .withColumnRenamed("Jenis Kelamin", "jenis_kelamin")
          .withColumnRenamed("Umur (bulan)", "usia_bulan")
          .withColumnRenamed("Tinggi Badan (cm)", "tb_cm")
          .withColumnRenamed("Berat Badan (kg)", "bb_kg")
          .withColumnRenamed("Stunting", "status_tbu")
          .withColumnRenamed("Wasting", "status_bbtb"))

    n_awal = df.count()
    n_kosong = df.filter(F.greatest(*[F.col(c).isNull().cast("int") for c in df.columns]) == 1).count()
    df = df.dropna()

    n_sebelum_dup = df.count()
    df = df.dropDuplicates()
    n_dup = n_sebelum_dup - df.count()

    # Penyaringan nilai tidak wajar: usia 0-59 bulan dan IMT 7-30 kg/m2
    df = df.withColumn("imt", F.col("bb_kg") / (F.col("tb_cm") / 100) ** 2)
    n_sebelum_wajar = df.count()
    df = df.filter((F.col("usia_bulan").between(0, 59)) &
                   (F.col("imt").between(IMT_MIN, IMT_MAKS)))
    n_tidak_wajar = n_sebelum_wajar - df.count()

    # Transformasi: jenis kelamin dan label (Tall digabung ke Normal)
    df = (df.withColumn("jk", F.when(F.col("jenis_kelamin") == "Perempuan", 1).otherwise(0))
            .withColumn("label",
                        F.when(F.col("status_tbu") == "Severely Stunted", 2.0)
                         .when(F.col("status_tbu") == "Stunted", 1.0)
                         .otherwise(0.0))
            .select(*FITUR, "label"))

    # Bobot kelas = n / (k * n_kelas)
    n_akhir = df.count()
    hitung = {int(r["label"]): r["count"] for r in df.groupBy("label").count().collect()}
    bobot = {k: n_akhir / (len(KELAS) * v) for k, v in hitung.items()}
    peta_bobot = F.create_map(*[x for k, v in bobot.items() for x in (F.lit(float(k)), F.lit(v))])
    df = df.withColumn("bobot_kelas", peta_bobot[F.col("label")]).cache()

    tabel2 = pd.DataFrame({
        "kelas": KELAS,
        "jumlah": [hitung.get(i, 0) for i in range(3)],
        "persen": [round(100 * hitung.get(i, 0) / n_akhir, 2) for i in range(3)],
        "bobot_kelas": [round(bobot.get(i, 0), 4) for i in range(3)],
    })
    log["praproses"] = {"n_awal": n_awal, "n_kosong": n_kosong, "n_duplikat": n_dup,
                        "n_tidak_wajar": n_tidak_wajar, "n_akhir": n_akhir}
    return df, tabel2


def bagi_berstrata(df):
    """Pembagian 80:20 berstrata per kelas."""
    df = df.withColumn("_id", F.monotonically_increasing_id())
    latih = df.sampleBy("label", fractions={0.0: FRAKSI_LATIH, 1.0: FRAKSI_LATIH, 2.0: FRAKSI_LATIH},
                        seed=SEED)
    uji = df.join(latih.select("_id"), on="_id", how="left_anti")
    return latih.drop("_id").cache(), uji.drop("_id").cache()


# ---------------------------------------------------------------------------
# Tahap 3. Model Planning
# ---------------------------------------------------------------------------
def korelasi(df):
    vek = VectorAssembler(inputCols=FITUR, outputCol="v").transform(df).select("v")
    m = Correlation.corr(vek, "v", "pearson").head()[0].toArray()
    return pd.DataFrame(m, index=FITUR, columns=FITUR).round(3)


def rata_rata_per_kelas(df):
    pdf = df.groupBy("label").agg(*[F.round(F.avg(c), 2).alias(c) for c in FITUR]).toPandas()
    pdf["kelas"] = pdf["label"].astype(int).map(dict(enumerate(KELAS)))
    return pdf.sort_values("label").drop(columns="label")


def buat_model(nama, berbobot):
    asm = VectorAssembler(inputCols=FITUR, outputCol="features")
    if nama == "NB":
        clf = NaiveBayes(modelType="gaussian", featuresCol="features", labelCol="label")
        grid = ParamGridBuilder().build()                       # Gaussian NB tidak punya hiperparameter utama
    else:
        clf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=SEED)
        grid = (ParamGridBuilder()
                .addGrid(clf.numTrees, [50, 100])
                .addGrid(clf.maxDepth, [5, 10])
                .build())
    if berbobot:
        clf.setWeightCol("bobot_kelas")
    return Pipeline(stages=[asm, clf]), grid


# ---------------------------------------------------------------------------
# Tahap 4. Model Building + evaluasi
# ---------------------------------------------------------------------------
def evaluasi(prediksi):
    """Confusion matrix 3x3 dan metrik per kelas."""
    cm_long = prediksi.groupBy("label", "prediction").count().toPandas()
    cm = pd.DataFrame(0, index=KELAS, columns=KELAS)
    for _, r in cm_long.iterrows():
        cm.iloc[int(r["label"]), int(r["prediction"])] = int(r["count"])

    baris = []
    for i, k in enumerate(KELAS):
        tp = cm.iloc[i, i]
        fp = cm.iloc[:, i].sum() - tp
        fn = cm.iloc[i, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        baris.append({"kelas": k, "precision": p, "recall": r, "f1": f1, "support": int(cm.iloc[i, :].sum())})
    met = pd.DataFrame(baris)
    met.loc[len(met)] = {"kelas": "Macro average",
                         "precision": met["precision"].mean(), "recall": met["recall"].mean(),
                         "f1": met["f1"].mean(), "support": int(met["support"].sum())}
    akurasi = float(sum(cm.iloc[i, i] for i in range(3)) / cm.values.sum())
    return cm, met.round(4), akurasi


def latih_dan_uji(latih, uji, nama, berbobot):
    pipe, grid = buat_model(nama, berbobot)
    ev = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
    cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=ev,
                        numFolds=5, seed=SEED, parallelism=2)
    t0 = time.perf_counter()
    cvm = cv.fit(latih)
    waktu_cv = time.perf_counter() - t0

    terbaik = cvm.bestModel
    pred = terbaik.transform(uji).cache()
    cm, met, akurasi = evaluasi(pred)

    idx = max(range(len(cvm.avgMetrics)), key=lambda i: cvm.avgMetrics[i])
    std = cvm.stdMetrics[idx] if getattr(cvm, "stdMetrics", None) else None
    info = {"model": nama, "bobot_kelas": berbobot,
            "akurasi_uji": round(akurasi, 4),
            "macro_f1_uji": float(met.loc[met.kelas == "Macro average", "f1"].iloc[0]),
            "recall_sangat_pendek": float(met.loc[met.kelas == "Sangat Pendek", "recall"].iloc[0]),
            "cv_weighted_f1_rata2": round(cvm.avgMetrics[idx], 4),
            "cv_weighted_f1_std": round(std, 4) if std is not None else None,
            "waktu_cv_detik": round(waktu_cv, 2)}

    clf = terbaik.stages[-1]
    if nama == "RF":
        info["numTrees"] = clf.getNumTrees
        info["maxDepth"] = clf.getOrDefault("maxDepth")
        info["feature_importance"] = dict(zip(FITUR, [round(float(x), 4) for x in clf.featureImportances]))
    else:
        info["nb_pi_log"] = [round(float(x), 4) for x in clf.pi]
        info["nb_theta"] = clf.theta.toArray().round(3).tolist()   # baris = kelas, kolom = FITUR
    return info, cm, met


def uji_skalabilitas(path, log):
    """Waktu pelatihan (detik) menurut ukuran data dan jumlah core."""
    hasil = []
    for n_core in CORE_SKALA:
        spark = buat_spark(n_core, f"skala-{n_core}")
        spark.sparkContext.setLogLevel("ERROR")
        df, _ = siapkan_data(spark, path, {})
        for frac in FRAKSI_SKALA:
            sub = df.sample(fraction=frac, seed=SEED).cache() if frac < 1 else df
            n = sub.count()
            for nama in ["NB", "RF"]:
                pipe, _ = buat_model(nama, berbobot=True)
                if nama == "RF":
                    pipe.getStages()[-1].setNumTrees(100).setMaxDepth(10)
                waktu = []
                for _ in range(ULANGAN):
                    t0 = time.perf_counter()
                    pipe.fit(sub)
                    waktu.append(time.perf_counter() - t0)
                hasil.append({"core": n_core, "fraksi": frac, "n": n, "model": nama,
                              "waktu_rata2_detik": round(sum(waktu) / len(waktu), 3)})
                print(f"  core={n_core} fraksi={frac:.2f} n={n} {nama}: {hasil[-1]['waktu_rata2_detik']} s")
        spark.stop()
    return pd.DataFrame(hasil)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="stunting_wasting_dataset.csv")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--lewati-skala", action="store_true", help="lewati uji skalabilitas")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = {}

    spark = buat_spark()
    spark.sparkContext.setLogLevel("ERROR")
    log["versi_spark"] = spark.version

    print("[2] Data Preparation")
    df, tabel2 = siapkan_data(spark, args.data, log)
    tabel2.to_csv(f"{args.out}/tabel2_distribusi_kelas.csv", index=False)
    print(log["praproses"]); print(tabel2)

    print("[3] Model Planning")
    kor = korelasi(df); kor.to_csv(f"{args.out}/korelasi_pearson.csv")
    rata = rata_rata_per_kelas(df); rata.to_csv(f"{args.out}/tabel3_rata2_per_kelas.csv", index=False)
    print(kor); print(rata)

    print("[4] Model Building")
    latih, uji = bagi_berstrata(df)
    log["n_latih"], log["n_uji"] = latih.count(), uji.count()
    ringkas = []
    for nama in ["NB", "RF"]:
        for berbobot in [False, True]:
            info, cm, met = latih_dan_uji(latih, uji, nama, berbobot)
            tag = f"{nama}_{'bobot' if berbobot else 'tanpa_bobot'}"
            cm.to_csv(f"{args.out}/confusion_{tag}.csv")
            met.to_csv(f"{args.out}/metrik_{tag}.csv", index=False)
            ringkas.append(info)
            print(tag, json.dumps({k: v for k, v in info.items() if k not in ("nb_theta",)}, ensure_ascii=False))
            print(cm); print(met)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in ringkas]) \
        .to_csv(f"{args.out}/ringkasan_model.csv", index=False)
    log["model"] = ringkas
    spark.stop()

    if not args.lewati_skala:
        print("[4b] Uji skalabilitas")
        uji_skalabilitas(args.data, log).to_csv(f"{args.out}/tabel6_skalabilitas.csv", index=False)

    with open(f"{args.out}/log_eksperimen.json", "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False, default=str)
    print(f"Selesai. Semua hasil ada di folder {args.out}/")


if __name__ == "__main__":
    main()
