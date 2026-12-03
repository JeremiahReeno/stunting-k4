# -*- coding: utf-8 -*-
"""Susun laporan pertemuan 1 (Markdown) dan dashboard progres (HTML mandiri) dari hasil/laporan_p1.json."""
import base64, json, re, html

R = json.load(open("hasil/laporan_p1.json", encoding="utf-8"))
def n(x): return f"{int(x):,}".replace(",", ".")
def p(x, d=2): return f"{x:.{d}f}".replace(".", ",") + "%"

dist = R["distribusi_bersih"]; mentah = R["distribusi_mentah"]
luar = R["imt_luar_per_kelas"]; dup = R["duplikat_per_kelas"]
ab = R["ablasi_pohon_keputusan_akurasi_cv"]
# persentase rekaman tiap kelas yang terbuang oleh saringan IMT (basis: setelah hapus duplikat)
buang = {m["kelas"]: 100 * luar[m["kelas"]] / (m["jumlah"] - dup[m["kelas"]]) for m in mentah}

T_alur = [["Tahap", "Rekaman dibuang", "Sisa rekaman"],
          ["Data mentah", "–", n(R["n_awal"])],
          ["Pemeriksaan nilai kosong", "0", n(R["n_awal"])],
          ["Hapus duplikat identik", n(R["duplikat_6_kolom"]), n(R["n_awal"] - R["duplikat_6_kolom"])],
          ["Saring IMT di luar 7–30 kg/m²", n(R["imt_luar_7_30"]), n(R["n_bersih"])]]
T_dist = [["Kelas", "Mentah", "% mentah", "Bersih", "% bersih", "Bobot kelas"]] + [
    [d["kelas"], n(m["jumlah"]), p(m["persen"]), n(d["jumlah"]), p(d["persen"]), str(d["bobot_kelas"]).replace(".", ",")]
    for m, d in zip(mentah, dist)]
T_buang = [["Kelas", "Duplikat dibuang", "Dibuang saringan IMT", "% kelas terbuang oleh IMT"]] + [
    [m["kelas"], n(dup[m["kelas"]]), n(luar[m["kelas"]]), p(buang[m["kelas"]])] for m in mentah]
T_circ = [["Fitur pohon keputusan (5-fold CV)", "Akurasi"],
          ["JK + usia + TB, kedalaman bebas", p(ab["jk+usia+tb, depth=None"])],
          ["JK + usia + TB, kedalaman 8", p(ab["jk+usia+tb, depth=8"])],
          ["JK + usia + BB (tanpa TB)", p(ab["jk+usia+bb (tanpa tb), depth=None"])],
          ["Tebakan kelas mayoritas", p(ab["baseline kelas mayoritas"])]]
T_progres = [["Pertemuan", "Target", "Status"],
             ["1", "Cleaning, duplikasi, IMT, distribusi kelas", "Selesai (pandas); notebook Spark belum dijalankan ulang"],
             ["2", "Fitur, label TB/U, class weighting", "Bobot dan label sudah ada; keputusan circularity belum"],
             ["3", "Empat skenario NB dan RF", "Pernah dijalankan untuk artikel UTS; perlu diulang bila desain berubah"],
             ["4", "Evaluasi metrik dan waktu komputasi", "Ada hasil dari artikel UTS; perlu diulang bila desain berubah"],
             ["5", "Prototipe aplikasi/dashboard skor risiko", "Belum dibuat"]]

S = [
 ("1. Profil data", [
  f"Dataset stunting_wasting_dataset.csv berisi {n(R['n_awal'])} rekaman dengan enam kolom dan tidak memiliki nilai kosong. Usia berada pada rentang 0–24 bulan, tinggi badan 42,6–97,6 cm, dan berat badan 1,0–17,2 kg. Kolom status TB/U memuat empat kategori, dan kategori Tall digabungkan ke kelas Normal. Halaman Kaggle dataset ini berjudul “Stunting Wasting Dataset (Synthetic)” dengan pengunggah Jabir Muktabir, sehingga data tersebut bersifat sintetis menurut pengunggahnya. Digit desimal tinggi badan tersebar hampir seragam (sekitar 10% per digit), berbeda dengan pola pembulatan yang lazim pada data penimbangan lapangan."], None),
 ("2. Alur pembersihan", [
  f"Pembersihan dilakukan dalam dua langkah penyaringan setelah pemeriksaan nilai kosong. Penghapusan duplikat identik membuang {n(R['duplikat_6_kolom'])} rekaman. Saringan IMT membuang {n(R['imt_luar_7_30'])} rekaman, terdiri atas {n(R['imt_luar_bawah_7'])} rekaman di bawah 7 kg/m² dan {n(R['imt_luar_atas_30'])} rekaman di atas 30 kg/m². Data akhir berjumlah {n(R['n_bersih'])} rekaman dan sesuai dengan angka pada artikel."], (T_alur, "g1_alur_pembersihan.png")),
 ("3. Distribusi kelas", [
  f"Data bersih tetap tidak seimbang karena kelas Normal mencakup {p(dist[0]['persen'])} rekaman, sedangkan kelas Sangat Pendek hanya {p(dist[2]['persen'])}. Bobot kelas dihitung dengan rumus n / (3 × n_k). Satu rekaman Sangat Pendek memperoleh bobot {str(R['rasio_bobot_SP_vs_N']).replace('.', ',')} kali bobot rekaman Normal. Nilai bobot ini menjadi masukan parameter weightCol pada pertemuan berikutnya."], (T_dist, "g2_distribusi_kelas.png")),
 ("4. Temuan kritis pada duplikat dan saringan IMT", [
  f"Dataset tidak memiliki identitas anak, sehingga rekaman identik belum tentu merupakan entri ganda. Dua anak dengan jenis kelamin, usia, tinggi, dan berat yang sama dapat muncul secara kebetulan, sehingga hasil model sebaiknya dilaporkan dengan dan tanpa penghapusan duplikat. Saringan IMT membuang {p(buang['Sangat Pendek'])} kelas Sangat Pendek, tetapi hanya {p(buang['Normal'])} kelas Normal. Batas 7–30 kg/m² ditetapkan tim dan tidak memiliki rujukan yang ditemukan. WHO menandai nilai tidak wajar dengan z-score per indeks, misalnya TB/U di luar −6 sampai +6 SD dan IMT/U di luar −5 sampai +5 SD, sehingga saringan tersebut perlu diganti atau dibandingkan pada pertemuan 2."], (T_buang, "g3_histogram_imt.png")),
 ("5. Validasi label TB/U (circularity)", [
  f"Pada setiap kombinasi jenis kelamin dan usia, kelas TB/U terurut sempurna menurut tinggi badan dengan {R['rekaman_melanggar_urutan_tinggi']} rekaman pelanggar. Pohon keputusan dengan masukan jenis kelamin, usia, dan tinggi badan mencapai akurasi {p(ab['jk+usia+tb, depth=None'])}. Tanpa tinggi badan, akurasi turun menjadi {p(ab['jk+usia+bb (tanpa tb), depth=None'])}, setara dengan tebakan kelas mayoritas. Hasil ini membuktikan bahwa label merupakan fungsi pasti dari fitur masukan. Model pada desain sekarang hanya meniru aturan standar antropometri, sehingga hasilnya tidak boleh disebut prediksi atau deteksi dini."], (T_circ, "g4_tb_vs_usia_circularity.png")),
 ("6. Keputusan untuk pertemuan 2", [
  "Pilihan pertama adalah membingkai penelitian sebagai otomatisasi klasifikasi TB/U, dengan aturan z-score WHO sebagai pembanding dan pernyataan circularity pada Batasan Masalah. Pilihan kedua adalah mengganti fitur dengan faktor risiko non-antropometri, seperti berat lahir, ASI eksklusif, dan sanitasi, yang memerlukan dataset baru. Pilihan ketiga adalah memprediksi status 3–6 bulan ke depan dari data longitudinal per anak. Dataset saat ini hanya mendukung pilihan pertama. Keputusan tersebut perlu disepakati kelompok dan dosen sebelum pemodelan diulang."], None),
]

def md_table(t):
    return "\n".join(["| " + " | ".join(t[0]) + " |", "|" + "---|" * len(t[0])] + ["| " + " | ".join(r) + " |" for r in t[1:]])
md = ["# Laporan Pertemuan 1 Kelompok 4: Pembersihan Data dan Distribusi Kelas TB/U", ""]
no_t = no_g = 0
for judul, paras, extra in S:
    md += [f"## {judul}", ""] + [x + "\n" for x in paras]
    if extra:
        t, g = extra; no_t += 1; no_g += 1
        md += [f"**Tabel {no_t}.** {judul[3:]}", "", md_table(t), "", f"![{judul[3:]}](hasil/{g})", "", f"**Gambar {no_g}.** {judul[3:]}", ""]
md += ["## 7. Progres pengolahan, aplikasi, dan visualisasi", "", md_table(T_progres), ""]
open("Laporan_Pertemuan_1.md", "w", encoding="utf-8").write("\n".join(md))

def h_table(t):
    return "<div class=w><table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in t[0]) + "</tr>" + \
        "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in t[1:]) + "</table></div>"
def img(g): return f'<img alt="{g}" src="data:image/png;base64,{base64.b64encode(open("hasil/"+g,"rb").read()).decode()}">'
kartu = [("Rekaman mentah", n(R["n_awal"])), ("Rekaman bersih", n(R["n_bersih"])), ("Sangat Pendek", p(dist[2]["persen"])), ("Akurasi pohon (JK, usia, TB)", p(ab["jk+usia+tb, depth=None"]))]
H = ["""<!doctype html><html lang=id><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Progres Pertemuan 1 Kelompok 4</title>
<style>body{font:15px/1.6 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:24px;color:#1d2430;background:#fff}h1{font-size:24px}h2{font-size:18px;margin-top:36px}
.k{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}.k div{border:1px solid #d8dde6;border-radius:8px;padding:12px}.k b{display:block;font-size:24px}
.w{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border-bottom:1px solid #d8dde6;padding:6px 8px;text-align:left}img{max-width:100%;height:auto}</style>
<h1>Deteksi Dini Stunting pada Balita: Progres Pertemuan 1</h1><div class=k>"""]
H += [f"<div>{a}<b>{b}</b></div>" for a, b in kartu] + ["</div><h2>Progres pengolahan, aplikasi, dan visualisasi</h2>", h_table(T_progres)]
for judul, paras, extra in S:
    H += [f"<h2>{judul}</h2>"] + [f"<p>{html.escape(x)}</p>" for x in paras]
    if extra: H += [h_table(extra[0]), img(extra[1])]
H += ["<h2>Sebaran atribut per kelas (N = Normal, P = Pendek, SP = Sangat Pendek)</h2>", img("g5_boxplot_atribut.png")]
open("Dashboard_Pertemuan_1.html", "w", encoding="utf-8").write("".join(H) + "</html>")
print({k: round(v, 2) for k, v in buang.items()})
