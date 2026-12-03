# -*- coding: utf-8 -*-
"""
Pertemuan 1 - Kelompok 4: cleaning dataset, duplikasi, IMT, distribusi kelas,
dan uji circularity label TB/U.
Versi pandas untuk pemeriksaan lokal; logika sama dengan versi PySpark di notebook.
Pakai: python p1_cleaning.py <path stunting_wasting_dataset.csv> <folder keluaran>
"""
import json, sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
KELAS = ["Normal", "Pendek", "Sangat Pendek"]
WARNA = {"Normal": "#4C78A8", "Pendek": "#F58518", "Sangat Pendek": "#E45756"}
IMT_MIN, IMT_MAKS = 7.0, 30.0
rep = {}

# ---------- 1. Profil data mentah ----------
raw = pd.read_csv(SRC).rename(columns={
    "Jenis Kelamin": "jenis_kelamin", "Umur (bulan)": "usia_bulan",
    "Tinggi Badan (cm)": "tb_cm", "Berat Badan (kg)": "bb_kg",
    "Stunting": "status_tbu", "Wasting": "status_bbtb"})
rep["n_awal"] = len(raw)
rep["nilai_kosong_per_kolom"] = raw.isna().sum().to_dict()
rep["rentang"] = {c: [float(raw[c].min()), float(raw[c].max())] for c in ["usia_bulan", "tb_cm", "bb_kg"]}
rep["kategori_tbu_asli"] = raw["status_tbu"].value_counts().to_dict()
rep["kategori_bbtb_asli"] = raw["status_bbtb"].value_counts().to_dict()
rep["jenis_kelamin"] = raw["jenis_kelamin"].value_counts().to_dict()

peta = {"Severely Stunted": "Sangat Pendek", "Stunted": "Pendek", "Normal": "Normal", "Tall": "Normal"}
raw["kelas"] = raw["status_tbu"].map(peta)
raw["imt"] = raw["bb_kg"] / (raw["tb_cm"] / 100) ** 2

# ---------- 2. Duplikasi ----------
dup6 = raw.duplicated(keep="first")
key4 = ["jenis_kelamin", "usia_bulan", "tb_cm", "bb_kg"]
key3 = ["jenis_kelamin", "usia_bulan", "tb_cm"]
rep["duplikat_6_kolom"] = int(dup6.sum())
rep["duplikat_4_fitur"] = int(raw.duplicated(subset=key4).sum())
konflik4 = raw.groupby(key4)["status_tbu"].nunique()
rep["grup_4_fitur_label_tbu_berbeda"] = int((konflik4 > 1).sum())
konflik3 = raw.groupby(key3)["status_tbu"].nunique()
rep["grup_jk_usia_tb_label_tbu_berbeda"] = int((konflik3 > 1).sum())
dist_dup = raw.loc[dup6, "kelas"].value_counts().reindex(KELAS).fillna(0).astype(int)
rep["duplikat_per_kelas"] = dist_dup.to_dict()
rep["persen_duplikat_per_kelas"] = (100 * dist_dup / raw["kelas"].value_counts().reindex(KELAS)).round(2).to_dict()

# ---------- 3. IMT ----------
dedup = raw[~dup6].copy()
luar = ~dedup["imt"].between(IMT_MIN, IMT_MAKS)
rep["imt_ringkas_setelah_dedup"] = dedup["imt"].describe().round(2).to_dict()
rep["imt_luar_7_30"] = int(luar.sum())
rep["imt_luar_bawah_7"] = int((dedup["imt"] < IMT_MIN).sum())
rep["imt_luar_atas_30"] = int((dedup["imt"] > IMT_MAKS).sum())
rep["imt_luar_per_kelas"] = dedup.loc[luar, "kelas"].value_counts().reindex(KELAS).fillna(0).astype(int).to_dict()
rep["imt_luar_per_bbtb"] = dedup.loc[luar, "status_bbtb"].value_counts().to_dict()
bersih = dedup[~luar].copy()
rep["n_bersih"] = len(bersih)

# ---------- 4. Distribusi kelas dan bobot ----------
def distribusi(d):
    c = d["kelas"].value_counts().reindex(KELAS)
    return pd.DataFrame({"jumlah": c, "persen": (100 * c / len(d)).round(2),
                         "bobot_kelas": (len(d) / (3 * c)).round(4)})
tab_mentah, tab_dedup, tab_bersih = distribusi(raw), distribusi(dedup), distribusi(bersih)
tab_bersih.to_csv(f"{OUT}/tabel_distribusi_kelas_bersih.csv")
pd.concat({"mentah": tab_mentah, "setelah_dedup": tab_dedup, "bersih": tab_bersih}, axis=1) \
  .to_csv(f"{OUT}/tabel_distribusi_kelas_bertahap.csv")
rep["distribusi_bersih"] = tab_bersih.reset_index().to_dict("records")
rep["distribusi_mentah"] = tab_mentah.reset_index().to_dict("records")
rep["rasio_bobot_SP_vs_N"] = round(tab_bersih.loc["Sangat Pendek", "bobot_kelas"] / tab_bersih.loc["Normal", "bobot_kelas"], 2)

# Kualitas tambahan: preferensi digit desimal TB, sebaran usia
desimal = ((bersih["tb_cm"] * 10).round() % 10).astype(int)
rep["preferensi_digit_tb_persen"] = (100 * desimal.value_counts(normalize=True)).round(2).sort_index().to_dict()
rep["sebaran_usia_min_maks_per_bulan"] = [int(bersih["usia_bulan"].value_counts().min()),
                                          int(bersih["usia_bulan"].value_counts().max())]

bersih["jk"] = (bersih["jenis_kelamin"] == "Perempuan").astype(int)
bersih["label"] = bersih["kelas"].map({k: i for i, k in enumerate(KELAS)})
bersih[["usia_bulan", "jk", "bb_kg", "tb_cm", "imt", "status_tbu", "label"]] \
  .to_csv(f"{OUT}/stunting_bersih.csv", index=False)

# ---------- 5. Uji circularity ----------
# 5a. Pada setiap (jk, usia), apakah label TB/U terurut sempurna menurut tinggi badan?
#     Jika ya, label = fungsi ambang tinggi badan per (jk, usia), yaitu aturan WHO.
urut = {"Severely Stunted": 0, "Stunted": 1, "Normal": 2, "Tall": 3}
pelanggaran, ambang = 0, []
for (jk, u), g in raw.groupby(["jenis_kelamin", "usia_bulan"]):
    g = g.assign(o=g["status_tbu"].map(urut))
    mx = g.groupby("o")["tb_cm"].max(); mn = g.groupby("o")["tb_cm"].min()
    for a in mx.index:
        for b in mn.index:
            if a < b and mx[a] >= mn[b]:
                pelanggaran += int(((g["o"] == a) & (g["tb_cm"] >= mn[b])).sum())
    ambang.append({"jenis_kelamin": jk, "usia_bulan": u,
                   "tb_maks_sangat_pendek": mx.get(0, np.nan), "tb_min_pendek": mn.get(1, np.nan),
                   "tb_maks_pendek": mx.get(1, np.nan), "tb_min_normal": mn.get(2, np.nan)})
rep["rekaman_melanggar_urutan_tinggi"] = pelanggaran
pd.DataFrame(ambang).to_csv(f"{OUT}/ambang_tb_empiris_per_usia_jk.csv", index=False)

# 5b. Pohon keputusan: akurasi dengan dan tanpa tinggi badan
skf = StratifiedKFold(5, shuffle=True, random_state=42)
y = bersih["label"]
def cv_acc(cols, depth):
    m = DecisionTreeClassifier(max_depth=depth, random_state=42)
    return round(100 * cross_val_score(m, bersih[cols], y, cv=skf, scoring="accuracy").mean(), 2)
rep["ablasi_pohon_keputusan_akurasi_cv"] = {
    "jk+usia+tb, depth=None": cv_acc(["jk", "usia_bulan", "tb_cm"], None),
    "jk+usia+tb, depth=8": cv_acc(["jk", "usia_bulan", "tb_cm"], 8),
    "jk+usia+bb+tb, depth=None": cv_acc(["jk", "usia_bulan", "bb_kg", "tb_cm"], None),
    "jk+usia+bb (tanpa tb), depth=None": cv_acc(["jk", "usia_bulan", "bb_kg"], None),
    "baseline kelas mayoritas": round(100 * (y == 0).mean(), 2)}
# 5c. Korelasi
rep["korelasi_pearson"] = bersih[["usia_bulan", "jk", "bb_kg", "tb_cm"]].corr().round(3).to_dict()

# ---------- 6. Visualisasi ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# G1 alur pembersihan
fig, ax = plt.subplots(figsize=(7, 2.6))
tahap = ["Data mentah", "Hapus duplikat", "Saring IMT 7–30"]
nilai = [rep["n_awal"], rep["n_awal"] - rep["duplikat_6_kolom"], rep["n_bersih"]]
ax.barh(tahap[::-1], nilai[::-1], color=["#4C78A8", "#72B7B2", "#BAB0AC"][::-1])
for i, v in enumerate(nilai[::-1]):
    ax.text(v + 800, i, f"{v:,}".replace(",", "."), va="center")
ax.set_xlim(0, 112000); ax.set_xlabel("Jumlah rekaman")
ax.set_title("Alur pembersihan data: 100.000 → %s rekaman" % f"{rep['n_bersih']:,}".replace(",", "."), loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/g1_alur_pembersihan.png", dpi=180); plt.close(fig)

# G2 distribusi kelas mentah vs bersih
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(3); w = 0.38
ax.bar(x - w/2, tab_mentah["persen"], w, label="Mentah (100.000)", color="#BAB0AC")
ax.bar(x + w/2, tab_bersih["persen"], w, label=f"Bersih ({rep['n_bersih']:,})".replace(",", "."),
       color=[WARNA[k] for k in KELAS])
for i, k in enumerate(KELAS):
    ax.text(i + w/2, tab_bersih.loc[k, "persen"] + 1.2, f"{tab_bersih.loc[k,'persen']:.2f}%".replace(".", ","), ha="center")
ax.set_xticks(x, KELAS); ax.set_ylabel("Persentase rekaman"); ax.legend(frameon=False)
ax.set_title("Distribusi kelas TB/U: kelas Sangat Pendek hanya ~5%", loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/g2_distribusi_kelas.png", dpi=180); plt.close(fig)

# G3 histogram IMT
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(dedup["imt"], bins=120, color="#4C78A8")
for b in (IMT_MIN, IMT_MAKS):
    ax.axvline(b, color="#E45756", ls="--")
ax.set_xlabel("IMT (kg/m²)"); ax.set_ylabel("Jumlah rekaman")
ax.set_title(f"Sebaran IMT setelah hapus duplikat; {rep['imt_luar_7_30']:,} rekaman di luar 7–30 dibuang".replace(",", "."), loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/g3_histogram_imt.png", dpi=180); plt.close(fig)

# G4 tinggi vs usia per kelas (bukti circularity)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
smp = bersih.sample(15000, random_state=42)
for ax, jk in zip(axes, ["Laki-laki", "Perempuan"]):
    d = smp[smp["jenis_kelamin"] == jk]
    for k in KELAS:
        dd = d[d["kelas"] == k]
        ax.scatter(dd["usia_bulan"] + np.random.uniform(-.3, .3, len(dd)), dd["tb_cm"], s=3, alpha=.4, color=WARNA[k], label=k)
    ax.set_title(jk, loc="left"); ax.set_xlabel("Usia (bulan)")
axes[0].set_ylabel("Tinggi badan (cm)"); axes[1].legend(markerscale=4, frameon=False)
fig.suptitle("Kelas TB/U terpisah oleh garis ambang tinggi per usia: label ditentukan oleh usia, JK, dan TB", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/g4_tb_vs_usia_circularity.png", dpi=180); plt.close(fig)

# G5 boxplot atribut per kelas
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, (c, t) in zip(axes, [("usia_bulan", "Usia (bulan)"), ("bb_kg", "Berat badan (kg)"), ("tb_cm", "Tinggi badan (cm)")]):
    ax.boxplot([bersih.loc[bersih.kelas == k, c] for k in KELAS], tick_labels=["N", "P", "SP"], showfliers=False)
    ax.set_title(t, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/g5_boxplot_atribut.png", dpi=180); plt.close(fig)

with open(f"{OUT}/laporan_p1.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
