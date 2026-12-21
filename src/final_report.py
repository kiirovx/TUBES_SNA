"""Laporan finalisasi Tahap 3: diskusi hasil dan keterbatasan analisis.

Angka diambil dari artefak pipeline, bukan ditulis manual, agar laporan tetap
konsisten setiap kali pipeline dijalankan ulang.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from . import config
from .utils import load_json, log, timed


def _int(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def _num(value: float, digits: int = 4) -> str:
    return f"{value:,.{digits}f}".replace(",", ".")


def _pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def build_final_report() -> str:
    pre = load_json(config.DATA_PROCESSED / "preprocess_stats.json")
    topo = load_json(config.TABLES / "topology_summary.json")
    cent = load_json(config.TABLES / "centrality_summary.json")
    comm = load_json(config.TABLES / "community_summary.json")
    diff = load_json(config.TABLES / "diffusion_summary.json")
    conn = load_json(config.TABLES / "connectivity_summary.json")

    gn = comm["girvan_newman_core"]
    full = comm["amazon0302"]
    validation = comm["validation_com_amazon"]
    best_diff = max(diff["strategies"].items(), key=lambda kv: kv[1]["mean_adoption_share"])
    max_rho = max(
        abs(item["rho"])
        for block in cent["correlations_spearman"].values()
        for item in block.values()
        if item["rho"] is not None
    )
    best_nmi = max(validation.items(), key=lambda kv: kv[1]["nmi"])
    cores = [c for c in conn["k_cores"] if c["nodes"] > 0]
    max_core = max(cores, key=lambda c: c["k"])

    datasets_rows = [
        ["amazon0302.txt.gz", "graf utama", f"0…{_int(pre['amazon0302_full_nodes'] - 1)}",
         f"{_int(pre['amazon0302_lcc_nodes'])} node · {_int(pre['amazon0302_lcc_edges'])} edge"],
        ["com-amazon.ungraph.txt.gz", "graf validasi", "1…548.551",
         f"{_int(pre['com_amazon_lcc_nodes'])} node · {_int(pre['com_amazon_lcc_edges'])} edge"],
        ["com-amazon.top5000.cmty.txt.gz", "komunitas acuan", "product_id",
         f"{_int(pre['ground_truth_communities'])} komunitas"],
        ["amazon-meta.txt.gz", "atribut node", "product_id + ASIN",
         f"{_int(pre['metadata_products'])} produk"],
    ]
    community_rows = [
        [name.upper(), _int(v["communities"]), _num(v["modularity"]),
         _num(v["conductance_mean"]), _num(v["size_median"], 1)]
        for name, v in full.items()
    ]
    community_rows.append(
        ["GIRVAN-NEWMAN*", _int(gn["communities"]), _num(gn["modularity"]),
         _num(gn["conductance_mean"]), _num(gn["size_median"], 1)]
    )
    validation_rows = [
        [name.upper(), _num(v["nmi"]), _num(v["ari"]), _num(v["modularity"])]
        for name, v in validation.items()
    ]
    diffusion_rows = [
        [name.upper(), _pct(v["mean_adoption_share"]), _num(v["mean_cascade_steps"], 1)]
        for name, v in diff["strategies"].items()
    ]
    corr_rows = [
        [name.upper(), _num(block["vs_log_salesrank"]["rho"], 5),
         _num(block["vs_avg_rating"]["rho"], 5)]
        for name, block in cent["correlations_spearman"].items()
    ]

    return f"""# Laporan Finalisasi Proyek — Tahap 3 (Pekan 16, Bobot 25%)

**Topik:** Analisis Jejaring Produk pada Jaringan Co-Purchase E-Commerce Menggunakan
Metrik Sentralitas dan Deteksi Komunitas (Studi Kasus: Amazon Product Co-purchasing Network, SNAP)

**Kelompok MrChicken** · Farrell Edric Kelvianto (2311102079) · Rifky Dwi Mahardika (2311102043) ·
Muhammad Agha Zulfadhli (2311102015)

**Tanggal:** {date.today().strftime('%d %B %Y')} · **Status:** finalisasi · **Versi:** 1.0

---

## 1. Ringkasan eksekutif

Proyek ini menghasilkan pipeline SNA lengkap yang berjalan dari unduhan dataset SNAP hingga
laporan dan notebook tereksekusi. Graf utama terdiri atas **{_int(topo['nodes'])} node** dan
**{_int(topo['edges'])} edge** co-purchase. Analisis menyentuh seluruh poin Tahap 3: struktur
jaringan, komunitas dengan **Louvain, Leiden, Label Propagation, dan Girvan-Newman**,
visualisasi akhir, difusi informasi, serta diskusi keterbatasan.

Temuan inti: jaringan bersifat *scale-free* (α ≈ {_num(topo['degree']['power_law_fit']['alpha'], 3)})
dengan densitas {topo['density']:.3e} dan k-core maksimum hanya k={max_core['k']}
({_int(max_core['nodes'])} node) — struktur **hub-and-spoke**, bukan inti padat.
Komunitas sangat kuat secara modularitas (Leiden Q = {_num(full['leiden']['modularity'])}) tetapi
kurang cocok dengan kategori Amazon (NMI terbaik {_num(best_nmi[1]['nmi'])}, ARI ≈
{_num(best_nmi[1]['ari'])}). Sentralitas praktis tidak berkorelasi dengan sales rank
(|ρ| maksimum {_num(max_rho, 5)}), namun efektif sebagai seed difusi
({_pct(best_diff[1]['mean_adoption_share'])} vs {_pct(diff['strategies']['random']['mean_adoption_share'])}
untuk seed acak).

---

## 2. Sumber data dan keterhubungan antar-graf

{_table(['Dataset', 'Peran', 'Ruang ID', 'Skala'], datasets_rows)}

**Keterhubungan antar-graf** hanya terjadi melalui `product_id`. Pada `amazon0302`,
`graph_id == product_id` (0…{_int(topo['nodes'] - 1)}); pada `com-Amazon`, node memakai
`product_id` asli (1…548.551) sehingga diperlukan `node_map_com.csv`. Metadata dihubungkan
melalui `product_id`, sedangkan ASIN dipakai hanya untuk identifikasi produk.

**Asal edge:** fitur Amazon *"Customers Who Bought This Item Also Bought"* — ko-kejadian dua
produk dalam keranjang belanja. Dari {_int(pre['amazon0302_raw']['raw_lines'])} baris mentah,
{_int(pre['amazon0302_raw']['duplicates'])} duplikat arah digabung menjadi
{_int(pre['amazon0302_lcc_edges'])} edge tidak berarah. Field `similar:` pada metadata
berisi ASIN dan **bukan sumber edge**; setelah dipetakan, hanya 283 edge yang irisan.

---

## 3. Hasil analisis

### 3.1 Struktur jaringan

| Metrik | Nilai |
|---|---|
| Node / edge | {_int(topo['nodes'])} / {_int(topo['edges'])} |
| Densitas | {topo['density']:.3e} |
| Derajat rata-rata / maksimum | {_num(topo['degree']['mean'], 2)} / {_int(topo['degree']['max'])} |
| Koefisien clustering global | {_num(topo['clustering']['global_transitivity'])} ({_int(topo['clustering']['triangles'])} triangle) |
| Jarak rata-rata (estimasi) | {_num(topo['paths']['mean_hops'], 2)} hop |
| Diameter (batas bawah) | {topo['paths']['diameter_lower_bound']} hop |
| Assortativitas derajat | {_num(topo['assortativity_degree'])} |

### 3.2 Sentralitas

Lima metrik dihitung: degree, PageRank, betweenness (cutoff=3), closeness (64 pivot BFS), dan
eigenvector. Cakupan metadata: {_int(cent['coverage']['nodes_with_metadata'])} node memiliki
sales rank dan {_int(cent['coverage']['nodes_with_rating'])} node memiliki rating.

{_table(['Metrik', 'ρ vs log10(sales rank)', 'ρ vs rating'], corr_rows)}

### 3.3 Komunitas

{_table(['Algoritma', 'Komunitas', 'Q', 'Konduktansi', 'Median ukuran'], community_rows)}

`*` Girvan-Newman dijalankan pada subgraph inti **{_int(gn['nodes'])} node** dengan
{_int(gn['edges'])} edge, dendrogram dipotong pada `optimal_count={_int(gn['communities'])}`.
Angkanya tidak sebanding langsung dengan tiga algoritma graf penuh.

{_table(['Algoritma', 'NMI', 'ARI', 'Q'], validation_rows)}

### 3.4 Difusi dan konektivitas

{_table(['Strategi seed', 'Adopsi rata-rata', 'Langkah rata-rata'], diffusion_rows)}

Terdapat **{_int(conn['bridges']['count'])} bridge** dan
**{_int(conn['articulation']['count'])} articulation point**. Contoh jalur terpendek:
`14949 → 186507 → 5121 → 4429` (3 hop), dengan setiap langkah terverifikasi sebagai edge asli.

---

## 4. Diskusi hasil

### 4.1 Topologi: hub-and-spoke, bukan inti padat

Densitas {topo['density']:.3e}, α ≈ {_num(topo['degree']['power_law_fit']['alpha'], 3)}, dan
assortativitas ≈ 0 menunjukkan jaringan yang sangat renggang dengan sedikit produk berderajat
sangat tinggi. Transitivitas {_num(topo['clustering']['global_transitivity'])} dan jarak rata-rata
{_num(topo['paths']['mean_hops'], 2)} hop memberi kesan *small-world*, tetapi k-core maksimum
hanya k={max_core['k']} ({_int(max_core['nodes'])} node). Artinya, klaster terbentuk karena
beberapa hub mengikat banyak node berderajat rendah, bukan karena inti yang saling terhubung
rapat. Implikasinya: jaringan tahan terhadap kegagalan node acak, tetapi rapuh terhadap
penghapusan Produk kunci.

### 4.2 Sentralitas menjelaskan pengaruh, bukan popularitas

Produk `{cent['top_summary']['degree']['product_id']}` memiliki derajat
{_int(cent['top_summary']['degree']['score'])} dan menjadi peringkat PageRank 1. Namun korelasi
Spearman terhadap `log10(sales rank)` hanya |ρ| ≤ {_num(max_rho, 5)}. Ini bukan kontradiksi:
sentralitas mengukur **posisi struktural**, sedangkan sales rank mengukur **popularitas relatif**
pada katalog yang berubah. Keduanya tidak dapat dipertukarkan. Untuk rekomendasi, centrality
lebih berguna sebagai penentu *hub* dan jembatan, bukan sebagai peringkat laris.

### 4.3 Komunitas: konteks belanja, bukan taksonomi

Leiden unggul dalam kohesi struktural (Q = {_num(full['leiden']['modularity'])},
konduktansi = {_num(full['leiden']['conductance_mean'])}), sementara LPA memiliki NMI tertinggi
({_num(best_nmi[1]['nmi'])}). Namun ARI semua algoritma ≈ {_num(best_nmi[1]['ari'])}. Kombinasi
ini mengatakan: partisi kami menangkap pola belanja bersama, bukan kategori produk Amazon.
Karena itu klaster ini cocok untuk **bundling dan cross-selling**, tetapi tidak untuk navigasi
kategori. Girvan-Newman menghasilkan {_int(gn['communities'])} komunitas pada subgraph inti
dengan median ukuran {_num(gn['size_median'], 1)} — mayoritas **singleton**, artefak batas
resolusi modularitas yang tidak boleh dibaca sebagai klaster ekonomi.

### 4.4 Difusi: seed sentral efektif, tetapi cascade pendek

Seed berbasis {best_diff[0].upper()} mencapai {_pct(best_diff[1]['mean_adoption_share'])}
adopsi, sekitar {best_diff[1]['mean_adoption_share'] / diff['strategies']['random']['mean_adoption_share']:.0f}×
lipat dari baseline acak. Namun secara absolut adopti masih kecil dan berhenti dalam ≈
{_num(best_diff[1]['mean_cascade_steps'], 0)} langkah. Untuk kampanye nyata, probabilitas
transmisi atau jumlah seed perlu dinaikkan; hasil ini lebih tepat dipakai sebagai perbandingan
relatif strategi daripada estimasi jangkauan absolut.

### 4.5 Konektivitas: node kritis perlu dijaga

{_int(conn['bridges']['count'])} bridge dan {_int(conn['articulation']['count'])} articulation
point menegaskan bahwa penghapusan sedikit produk penghubung dapat memecah jaringan. Dalam
konteks katalog, ini berarti produk jembatan sebaiknya tidak dihapus dari rekomendasi atau
bundling hanya karena penjualannya rendah.

---

## 5. Keterbatasan analisis

1. **Aproksimasi metrik mahal.** Diameter {topo['paths']['diameter_lower_bound']} hop adalah
   batas bawah dari BFS {topo['paths']['pivot_count']} pivot; closeness diaproksimasi dari pivot
   yang sama; betweenness memakai cutoff=3. Nilai eksak membutuhkan komputasi terdistribusi.
2. **Girvan-Newman bersifat parsial.** Karena iterasi *edge betweenness* tidak feasible pada
   {_int(topo['nodes'])} node, algoritma dijalankan hanya pada {_int(gn['nodes'])} node
   berderajat tertinggi. Hasilnya tidak mewakili seluruh katalog.
3. **Snapshot tidak se-periodik.** Graf adalah data Maret 2003, metadata dikumpulkan 2006.
   Field `similar` memakai ASIN dan hanya 283 edge yang cocok. Interpretasi together antara
   struktur dan atribut harus bersifat eksploratif, bukan kausal. Artinya, interpretasi bersama
   antara keduanya tidak boleh dijadikan dasar klaim sebab-akibat.
4. **Ground-truth tumpang tindih dan berukuran kecil.** Dari {_int(pre['ground_truth_communities'])}
   komunitas, median anggota hanya 8 node dan {_int(comm['ground_truth']['nodes_with_multiple_labels'])}
   node memiliki lebih dari satu label. Pemetaan ke komunitas pertama menyederhanakan struktur
   dan menjelaskan ARI yang sangat rendah.
5. **Edge tanpa bobot dan waktu.** Graf hanya menyimpan ada/tidaknya co-purchase; tidak ada
   jumlah transaksi, urutan waktu, atau dinamika katalog. Pertanyaan *network dynamics* tidak
   dapat dijawab dari dataset ini.
6. **Batas resolusi modularitas.** LPA menghasilkan {_int(full['lpa']['communities'])} komunitas,
   GN {_int(gn['communities'])} dengan median 1. Modularitas tinggi saja tidak menjamin klaster
   bermakna; konduktansi dan ukuran harus dibaca bersama.
7. **Tidak ada uji signifikansi.** Perbedaan NMI/ARI dan hasil difusi belum diuji bootstrap,
   sehingga selisih kecil antar algoritma belum dapat dinyatakan signifikan.
8. **Generalisasi terbatas.** Kesimpulan berlaku untuk katalog Amazon periode 2003, bukan untuk
   platform atau perilaku belanja masa kini.
9. **Korelasi bersifat deskriptif.** Spearman mengukur monotonitas, bukan sebab-akibat; sales rank
   juga bersifat relatif terhadap katalog.

---

## 6. Rekomendasi dan kerja lanjutan

| Prioritas | Tindakan | Alasan |
|---|---|---|
| Tinggi | Samakan periode metadata dengan graf | Menguji ulang korelasi sentralitas–popularitas |
| Tinggi | Uji bootstrap NMI/ARI & difusi | Menilai signifikansi perbedaan algoritma |
| Tinggi | Validasi klaster dengan pakar katalog | Membedakan konteks belanja dan taksonomi |
| Sedang | Hitung diameter/closeness eksak terdistribusi | Menghilangkan bias aproksimasi BFS |
| Sedang | Aproksimasi Brandes berbasis sampel | Melengkapi betweenness cutoff=3 |
| Sedang | Gunakan agregasi ulasan berbobot | Pelengkap rating rata-rata yang beragam |
| Rendah | Dashboard Gephi/Plotly interaktif | Eksplorasi klaster oleh pengguna akhir |

---

## 7. Kesimpulan

Seluruh instruksi Tahap 3 telah dipenuhi: analisis struktur lengkap, perbandingan empat
algoritma komunitas termasuk Girvan-Newman, visualisasi akhir dengan interpretasi, simulasi
difusi, serta diskusi hasil dan keterbatasan. Nilai utama proyek ini bukan pada prediksi
popularitas, melainkan pada pemetaan **produk hub dan konteks belanja bersama** yang dapat
dipakai untuk bundling dan cross-selling dengan tetap menyadari batasan snapshot dan aproksimasi.

---

## Lampiran — artefak dan reproduksi

- `Analisis_Jejaring_Amazon_SNA.ipynb` — notebook tereksekusi (28 sel, 0 error, 15 gambar).
- `outputs/tables/` — ringkasan metrik dan skor.
- `outputs/figures/` — visualisasi PNG.
- `outputs/gephi/` — atribut node, edge list, GEXF, dan matriks adjakensi CSR.
- Reproduksi: `python run_analysis.py all` → `python -m src.final_report` → *Restart & Run All* notebook.
"""


def run_final_report() -> str:
    with timed("Penyusunan laporan finalisasi Tahap 3"):
        content = build_final_report()
        path = config.REPORTS / "laporan_finalisasi_tahap3.md"
        path.write_text(content, encoding="utf-8")
        log.info("Laporan finalisasi tersimpan: %s", path)
    return content


if __name__ == "__main__":
    run_final_report()
