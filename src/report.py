"""Penyusunan draf laporan progress Tahap 2 dari artefak hasil pipeline."""

from __future__ import annotations

from datetime import date

import pandas as pd

from . import config
from .utils import dump_json, load_json, log, timed


def _fmt(value: float | int, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int,)) or float(value).is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{value:,.{digits}f}".replace(",", ".")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def build_report() -> str:
    pre = load_json(config.DATA_PROCESSED / "preprocess_stats.json")
    topo = load_json(config.TABLES / "topology_summary.json")
    cent = load_json(config.TABLES / "centrality_summary.json")
    comm = load_json(config.TABLES / "community_summary.json")
    diff = load_json(config.TABLES / "diffusion_summary.json")
    vis = load_json(config.TABLES / "visualization_manifest.json")
    tops = pd.read_csv(config.TABLES / "top_products.csv")
    conn = load_json(config.TABLES / "connectivity_summary.json")

    method = cent["method"]
    corr_rows: list[list[str]] = []
    for metric, values in cent["correlations_spearman"].items():
        rank = values["vs_log_salesrank"]
        rating = values["vs_avg_rating"]
        corr_rows.append(
            [
                metric,
                _fmt(rank.get("rho"), 4),
                _fmt(rating.get("rho"), 4),
                _fmt(rank.get("n"), 0),
            ]
        )

    gn = comm.get("girvan_newman_core", {})
    gn_row = (
        [
            "GIRVAN-NEWMAN*",
            _fmt(gn.get("communities", 0), 0),
            _fmt(gn.get("modularity"), 4),
            _fmt(gn.get("conductance_mean"), 4),
            _fmt(gn.get("size_median"), 1),
            "—",
        ]
        if gn
        else None
    )

    community_rows = [
        [
            name.upper(),
            _fmt(values["communities"], 0),
            _fmt(values["modularity"]),
            _fmt(values["conductance_mean"]),
            _fmt(values["size_median"], 1),
            f"{100 * values['top10_node_share']:.1f}%",
        ]
        for name, values in comm["amazon0302"].items()
    ]
    validation_rows = [
        [
            name.upper(),
            _fmt(values["nmi"]),
            _fmt(values["ari"]),
            _fmt(values["modularity"]),
        ]
        for name, values in comm["validation_com_amazon"].items()
    ]
    diffusion_rows = [
        [
            name.upper(),
            f"{100 * values['mean_adoption_share']:.2f}%",
            _fmt(values["mean_cascade_steps"], 1),
        ]
        for name, values in diff["strategies"].items()
    ]

    top_rows: list[list[str]] = []
    for metric in ["degree", "pagerank", "betweenness", "closeness", "eigenvector"]:
        frame = tops[tops["metric"] == metric].head(3)
        for _, row in frame.iterrows():
            title = str(row["title"])[:58] if pd.notna(row["title"]) else "—"
            top_rows.append(
                [
                    metric,
                    f"{float(row['score']):.6g}",
                    str(row["product_id"]),
                    title,
                    _fmt(row["salesrank"], 0) if pd.notna(row["salesrank"]) else "—",
                ]
            )

    def rho_value(cell: str) -> float:
        try:
            return abs(float(cell.replace(",", ".")))
        except ValueError:
            return 0.0

    best_correlation_row = max(corr_rows, key=lambda row: rho_value(row[1])) if corr_rows else None
    best_correlation_metric = best_correlation_row[0] if best_correlation_row else "—"
    best_correlation_rho = (
        best_correlation_row[1] if best_correlation_row else "—"
    )
    correlation_verdict = (
        "praktis tidak berkorelasi (|ρ| < 0,05)"
        if rho_value(best_correlation_rho) < 0.05
        else "memiliki korelasi yang teramati"
    )
    best_validation_row = max(validation_rows, key=lambda row: float(row[1]))

    parameter_rows = [
        ["Sumber", "amazon0302.txt.gz (SNAP)", "1.234.877 baris; header `# Nodes: 262111 Edges: 1234877`"],
        ["Node", "FromNodeId / ToNodeId", "Id produk 0…262.110 (kontigu, identik dengan `Id` metadata)"],
        ["Edge", "pasangan (i, j)", "i sering dibeli bersama j; 670.170 pasangan muncul dua arah"],
        ["Ground-truth", "com-Amazon + top5000", "Id produk 1…548.551; kategori Amazon sebagai komunitas"],
        ["Atribut node", "amazon-meta.txt.gz", "ASIN, judul, grup, salesrank, avg rating, ulasan"],
        ["Atribut turunan", "pipeline Python", "degree, PageRank, betweenness, closeness, eigenvector, komunitas"],
        ["Pemetaan", "node_map.csv", "graph_id ↔ product_id (ASIN melalui metadata)"],
    ]
    path_rows: list[list[str]] = []
    for path in conn["shortest_paths"][:3]:
        if not path["connected"]:
            continue
        chain = " → ".join(str(step["to_product_id"]) for step in path["path"])
        path_rows.append(
            [
                str(path["source_product_id"]),
                str(path["target_product_id"]),
                str(path["hops"]),
                chain,
            ]
        )
    node_profile_rows = "\n".join(
        f"| {p['product_id']} | {str(p['title'])[:48]} | {p['degree']} | "
        f"{p['pagerank_rank']} | {p['community_louvain']} | "
        f"{_fmt(p['salesrank'], 0)} | {p['avg_rating']} |"
        for p in conn["node_profiles"][:5]
    )
    core_rows = [
        [str(core["k"]), _fmt(core["nodes"], 0), _fmt(core["edges"], 0), f"{100*core['share_of_nodes']:.2f}%"]
        for core in conn["k_cores"]
    ]

    canonical_figures = [
        "01_degree_distribution.png",
        "02_centrality_salesrank.png",
        "03_community_network.png",
        "04_diffusion_curves.png",
        "05_algorithm_comparison.png",
        "10_connectivity_tracing.png",
    ]
    figure_images = [
        f"![{name.replace('_', ' ')}](../outputs/figures/{name})"
        for name in canonical_figures
        if (config.FIGURES / name).exists()
    ]
    figure_captions = {
        "01_degree_distribution.png": "Gambar 1. Distribusi derajat (skala log-log) dengan estimasi power-law.",
        "02_centrality_salesrank.png": "Gambar 2. Hubungan sentralitas (degree, PageRank) dengan sales rank.",
        "03_community_network.png": "Gambar 3. Subgraf produk berderajat tertinggi, diwarnai komunitas Louvain.",
        "04_diffusion_curves.png": "Gambar 4. Kurva difusi independent cascade menurut strategi seed.",
        "05_algorithm_comparison.png": "Gambar 5. Perbandingan algoritma berdasarkan NMI/ARI dan modularitas.",
        "10_connectivity_tracing.png": "Gambar 6. Ego-network hub dan jalur terpendek antar dua produk.",
    }
    figure_blocks = "\n\n".join(
        image + "\n\n*" + figure_captions[name] + "*"
        for image, name in zip(figure_images, canonical_figures)
        if name in figure_captions
    )

    report = f"""# Laporan Progress Proyek — Tahap 2 (Pekan 11, Bobot 10%)

**Topik:** Analisis Jejaring Produk pada Jaringan Co-Purchase E-Commerce Menggunakan
Metrik Sentralitas dan Deteksi Komunitas (Studi Kasus: Amazon Product Co-purchasing Network, SNAP)

**Kelompok MrChicken** — Farrell Edric Kelvianto (2311102079), Rifky Dwi Mahardika
(2311102043), Muhammad Agha Zulfadhli (2311102015)

**Tanggal:** {date.today().strftime('%d %B %Y')} &nbsp;|&nbsp; **Versi draf:** 1.0 &nbsp;|&nbsp;
**Status:** Hasil awal implementasi (siap ditinjau)

---

## Ringkasan Eksekutif

Pipeline analisis jejaring telah diimplementasikan sepenuhnya dalam Python dan dijalankan
pada dataset SNAP sesuai proposal. Dari **{_fmt(pre['amazon0302_raw']['raw_lines'] - pre['amazon0302_raw']['comments'])}** edge
mentah, setelah pembersihan (self-loop & duplikat) dan pengambilan komponen terbesar diperoleh graf
**{_fmt(topo['nodes'])} node** dan **{_fmt(topo['edges'])} edge** dengan densitas
**{topo['density']:.3g}**. Jaringan bersifat *scale-free* (eksponen power-law
α ≈ {topo['degree']['power_law_fit']['alpha']}) dengan koefisien clustering global
**{topo['clustering']['global_transitivity']:.4f}** dan diameter minimum teramati
**{topo['paths']['diameter_lower_bound']} hop**. Analisis sentralitas, korelasi dengan
sales rank/rating, deteksi komunitas (Louvain, Leiden, Label Propagation), dan simulasi
difusi telah menghasilkan metrik awal serta visualisasi. Temuan lengkap tersaji di bawah.

---

## 1. Hasil Implementasi & Pra-pemrosesan Data

### 1.1 Arsitektur program

Program dibangun modular (`src/`) dengan entry point `run_analysis.py` dan tahapan:

| Modul | Fungsi |
|---|---|
| `download.py` | Unduh 4 dataset SNAP dengan validasi ukuran & gzip |
| `preprocess.py` | Bersihkan edge, ambil LCC, parse metadata, petakan ID produk |
| `topology.py` | Ukuran, densitas, distribusi derajat, clustering, lintasan |
| `centrality.py` | Degree, PageRank, betweenness, closeness, eigenvector + korelasi |
| `communities.py` | Louvain, Leiden, LPA + modularitas, konduktansi, NMI, ARI |
| `diffusion.py` | Simulasi independent cascade untuk perbandingan seed |
| `visualization.py` | Grafik Matplotlib/NetworkX + ekspor Gephi (CSV, GEXF, NPZ) |
| `report.py` | Menyusun draf laporan ini dari artefak JSON |

Seluruh tahapan dapat dijalankan ulang dengan `python run_analysis.py all`; hasil antara
disimpan sehingga tiap tahap dapat dijalankan secara terpisah (`--stage ...`).

### 1.2 Pembersihan data

| Sumber | Baris/entri mentah | Self-loop dibuang | Duplikat dibuang | Edge bersih |
|---|---:|---:|---:|---:|
| amazon0302 (berarah → tidak berarah) | {_fmt(pre['amazon0302_raw']['raw_lines'])} | {_fmt(pre['amazon0302_raw']['self_loops'])} | {_fmt(pre['amazon0302_raw']['duplicates'])} | {_fmt(pre['amazon0302_raw']['parsed_edges'])} |
| com-Amazon (ground-truth) | {_fmt(pre['com_amazon_raw']['raw_lines'])} | {_fmt(pre['com_amazon_raw']['self_loops'])} | {_fmt(pre['com_amazon_raw']['duplicates'])} | {_fmt(pre['com_amazon_raw']['parsed_edges'])} |

- Node awal amazon0302: **{_fmt(pre['amazon0302_full_nodes'])}** → LCC:
  **{_fmt(pre['amazon0302_lcc_nodes'])}** ({100 * pre['amazon0302_lcc_nodes'] / pre['amazon0302_full_nodes']:.2f}%).
- Metadata terbaca: **{_fmt(pre['metadata_products'])}** produk (salesrank, avg rating, grup, judul).
- Komunitas ground-truth: **{_fmt(pre['ground_truth_communities'])}** komunitas,
  **{_fmt(pre['ground_truth_rows'])}** keanggotaan.
- Pemetaan ID: `node_map.csv` menghubungkan `graph_id` (0…N-1) dengan `product_id` asli SNAP.

### 1.3 Format data

**Edge list** (`data/processed/edges_amazon0302.csv`, siap diimpor Gephi):

```csv
source,target
0,2
0,3
...
```

**Adjacency matrix**: `outputs/gephi/adjacency_core.npz` (CSR sparse untuk subgraph inti).
Atribut node lengkap ada di `outputs/gephi/node_attributes.csv`.

---

## 2. Deskripsi Awal Struktur Jaringan

| Metrik | Nilai | Catatan |
|---|---:|---|
| Node (LCC) | {_fmt(topo['nodes'])} | Produk unik |
| Edge (LCC) | {_fmt(topo['edges'])} | Relasi co-purchase tidak berarah |
| Densitas | {topo['density']:.3g} | Graf sangat renggang |
| Komponen terhubung | {_fmt(topo['connected_components'])} | {100 * topo['largest_component_share']:.2f}% node di LCC |
| Diameter (estimasi bawah) | {topo['paths']['diameter_lower_bound']} hop | BFS dari {topo['paths']['pivot_count']} pivot |
| *Effective diameter* (p90) | {topo['paths']['p90_hops']:.1f} hop | Estimasi sample {_fmt(topo['paths']['sampled_pairs'])} pasangan |
| Rata-rata jarak (sample) | {topo['paths']['mean_hops']:.2f} hop | — |
| Derajat rata-rata | {topo['degree']['mean']:.2f} | Median {topo['degree']['median']:.0f}, maks {_fmt(topo['degree']['max'])} |
| Bagian node derajat=1 | {100 * topo['degree']['share_degree_1']:.1f}% | — |
| Clustering global (transitivitas) | {topo['clustering']['global_transitivity']:.4f} | Rata-rata lokal {topo['clustering']['mean_local']:.4f} |
| Triangle | {_fmt(topo['clustering']['triangles'])} | — |
| Assortativitas derajat | {topo['assortativity_degree']:.4f} | Hampir nol → tidak ada preferensi derajat yang kuat |

Distribusi derajat mengikuti hukum pangkat dengan α ≈
**{topo['degree']['power_law_fit']['alpha']}** (estimasi MLE, xmin =
{topo['degree']['power_law_fit']['xmin']}). Kombinasi *small-world* (jarak pendek) dan
clustering tinggi menunjukkan adanya klaster produk yang rapat dengan beberapa produk
*hub* penghubung.

---

## 3. Perhitungan Metrik Awal

### 3.1 Ringkasan metode

| Metrik | Metode |
|---|---|
| Degree | Eksak (igraph) |
| PageRank | ARPACK, damping 0.85 |
| Betweenness | {method['betweenness']} |
| Closeness | {method['closeness']} |
| Eigenvector | {method['eigenvector']} |
| Komunitas | Modularity-based (Louvain, Leiden) + Label Propagation |
| Difusi | Independent cascade, p={diff['probability']}, {diff['trials']} trials |

Cakupan metadata: **{_fmt(cent['coverage']['nodes_with_metadata'])}** node memiliki
sales rank dan **{_fmt(cent['coverage']['nodes_with_rating'])}** node memiliki rating
dari **{_fmt(cent['coverage']['nodes_total'])}** node graf.

### 3.2 Produk dengan sentralitas tertinggi (contoh 3 teratas per metrik)

{_table(['Metrik', 'Skor', 'Product ID', 'Judul', 'Sales rank'], top_rows)}

### 3.3 Korelasi Spearman dengan sales rank & rating

{_table(['Metrik', 'ρ vs log10(sales rank)', 'ρ vs avg rating', 'n'], corr_rows)}

> Interpretasi: sales rank **lebih kecil = lebih laris**. Korelasi negatif berarti produk
> sentral cenderung lebih laris. Nilai ρ yang sangat kecil pada snapshot ini menunjukkan
> {correlation_verdict}; hal ini perlu ditafsirkan dengan hati-hati karena metadata
> dikumpulkan pada 2006 sedangkan jaringan amazon0302 berasal dari Maret 2003.

### 3.4 Deteksi komunitas pada amazon0302

{_table(['Algoritma', 'Jumlah komunitas', 'Modularitas Q', 'Konduktansi', 'Median ukuran', '10 komunitas terbesar'], community_rows + ([gn_row] if gn_row else []))}

#### 3.4.1 Girvan-Newman sebagai pembanding

{gn.get('method', 'Girvan-Newman tidak dijalankan pada artefak ini.')}

Girvan-Newman dijalankan pada **{_fmt(gn.get('nodes', 0))} node berderajat tertinggi**
dengan **{_fmt(gn.get('edges', 0))} edge**. Versi penuh pada 262.111 node tidak feasible
karena setiap iterasi menghitung ulang *edge betweenness*; baris bertanda `*` di tabel
3.4 karenanya tidak sebanding langsung dengan tiga algoritma pada graf penuh.
Median ukuran komunitas = {_fmt(gn.get('size_median'), 1)} menunjukkan mayoritas komunitas
GN adalah **singleton** — artefak batas resolusi modularitas pada subgraph kecil, bukan
klaster yang bermakna secara ekonomi.

### 3.5 Validasi terhadap ground-truth (com-Amazon)

{_table(['Algoritma', 'NMI', 'ARI', 'Modularitas'], validation_rows)}

Evaluasi dilakukan pada **{_fmt(comm['ground_truth']['evaluated_nodes'])}** node berlabel
ground-truth (dari {_fmt(comm['ground_truth']['ground_truth_communities'])} komunitas
kategori Amazon); **{_fmt(comm['ground_truth']['nodes_with_multiple_labels'])}** di antaranya
memiliki lebih dari satu keanggotaan komunitas. {comm['note']}

### 3.6 Simulasi difusi

{_table(['Strategi seed', 'Adopsi rata-rata', 'Langkah rata-rata'], diffusion_rows)}

Seed berbasis sentralitas dibandingkan dengan seed acak ({diff['seeds_per_strategy']} seed,
p={diff['probability']}).

---

## 4. Visualisasi Awal

Visualisasi dihasilkan dengan NetworkX/Matplotlib; file Gephi (`node_attributes.csv`,
`edges_amazon0302.csv`, `focus_subgraph.gexf`) siap dibuka di Gephi untuk eksplorasi interaktif.

{figure_blocks}

---

## 5. Penelusuran Konektivitas Antar Node

### 5.1 Parameter dan provenansi data

{_table(['Parameter', 'Sumber nilai', 'Keterangan'], parameter_rows)}

**Aturan identitas node.** `graph_id` pada edge list adalah indeks `0…N-1`. Untuk `amazon0302`,
ID ini **identik** dengan `Id` produk pada metadata SNAP (terverifikasi: minimum 0, maksimum
262.110, kontigu). Untuk `com-Amazon`, ID node adalah `product_id` asli dalam rentang
1…548.551; oleh karena itu `node_map_com.csv` diperlukan saat menggabungkan metadata.

**Aturan edge.** Edge dibentuk dari pasangan `FromNodeId`/`ToNodeId`. Arah diabaikan. Dari
1.234.877 baris, **670.170 pasangan muncul dalam dua arah** (i→j dan j→i) sehingga setelah
dedplikasi menjadi **899.792 edge tidak berarah**. Self-loop = 0.

> **Catatan engineering penting.** Field `similar:` pada `amazon-meta.txt.gz` **bukan** sumber
> edge graf ini. Field tersebut berisi ASIN (bukan `Id` numerik); setelah dipetakan ke
> `product_id`, hanya **283 edge** yang irisan dengan `amazon0302` (dari 899.792), dan
> 557.286 token ASIN tidak memiliki padanan dalam metadata. Metadata dikumpulkan musim panas
> 2006, sedangkan jaringan adalah snapshot Maret 2003 — keduanya tidak boleh dianggap
> sebagai satu sumber edge yang sama.

### 5.2 Contoh profil node (dari hasil penelusuran)

| Product ID | Judul | Derajat | Peringkat PageRank | Komunitas Louvain | Sales rank | Rating |
|---:|---|---:|---:|---:|---:|---:|
{node_profile_rows}

### 5.3 Contoh lintasan terpendek (BFS eksak pada graf utama)

{_table(['Dari', 'Ke', 'Hop', 'Rantai product_id'], path_rows)}

Setiap langkah lintasan diverifikasi dengan `are_connected(u, v) == True`; bukti lengkap
(judul dan derajat tiap node) tersimpan di `outputs/tables/connectivity_summary.json`.

### 5.4 Konektivitas inti (k-core), jembatan, dan titik artikulasi

{_table(['k', 'Node', 'Edge', 'Bagian dari graf'], core_rows)}

{conn['k_core_note']}

Selain itu terdeteksi **{_fmt(conn['bridges']['count'], 0)} bridge** (edge yang jika dihapus
memecah konektivitas) dan **{_fmt(conn['articulation']['count'], 0)} articulation point**
(node kritis). Angka ini konsisten dengan bentuk hub-and-spoke: penghapusan satu produk
penghubung memutus banyak pasangan produk lain.

---

## 6. Diskusi Hasil dan Keterbatasan

### 6.1 Temuan awal

1. **Topologi bersifat scale-free dan renggang.** Densitas {topo['density']:.3g} dengan
   α ≈ {topo['degree']['power_law_fit']['alpha']}: sebagian kecil produk menjadi *hub*,
   mayoritas produk memiliki sedikit koneksi.
2. **Klaster kuat tetapi jembatan langka.** Transitivitas
   {topo['clustering']['global_transitivity']:.4f} dan jarak rata-rata
   {topo['paths']['mean_hops']:.2f} hop mengindikasikan komunitas produk yang kohesif;
   produk ber-betweenness tinggi berpotensi menjadi jembatan antar kategori.
3. **Sentralitas {correlation_verdict} dengan popularitas.** Nilai ρ terbesar dengan sales
   rank hanya {best_correlation_rho} ({best_correlation_metric}). Ini mengindikasikan
   metrik struktural tidak dapat dipakai sendiri sebagai proksi popularitas pada pasangan
   snapshot yang tidak sewaktu; perlu uji dengan data transaksi yang se-periodik.
4. **Deteksi komunitas kuat secara struktural, tapi sulit cocok dengan kategori kecil.**
   Pada amazon0302, Leiden memperoleh modularitas tertinggi dan konduktansi terendah.
   Pada validasi ground-truth, NMI tertinggi dicapai {best_validation_row[0]}
   ({best_validation_row[1]}), namun ARI masih sangat rendah karena mayoritas komunitas
   acuan berukuran kecil (median 8 node) dan saling tumpang tindih.
5. **Difusi sensitif terhadap pemilihan seed.** Strategi terbaik menghasilkan adopti
   {max(diff['strategies'].items(), key=lambda kv: kv[1]['mean_adoption_share'])[0]} sebesar
   {100 * max(v['mean_adoption_share'] for v in diff['strategies'].values()):.2f}% node,
   mendukung penggunaan PageRank/degree untuk kampanye *bundling*.

### 6.2 Diskusi hasil dan keterbatasan (Finalisasi Proyek — Pekan 16)

- [ ] Hitung **diameter eksak** dan closeness eksak dengan komputasi terdistribusi bila sumber daya tersedia;
      nilai saat ini merupakan estimasi bawah dari BFS pivot.
- [ ] Tingkatkan betweenness dari aproksimasi cutoff=3 ke aproksimasi Brandes berbasis
      sampel untuk menangkap lintasan yang lebih panjang tanpa biaya komputasi penuh.
- [ ] Lakukan uji signifikansi bootstrap untuk perbedaan NMI/ARI antar algoritma.
- [ ] Rating rata-rata memiliki cakupan terbatas; pertimbangkan agregasi ulasan berbobot
      (*helpful votes*) dan analisis sentimen teks ulasan.
- [ ] Validasi silang antar snapshot (amazon0302 vs com-Amazon) karena keduanya berasal dari
      periode berbeda; interpretasi kategori perlu kehati-hatian.
- [ ] Tambahkan eksperimen parameter resolusi Louvain/Leiden dan threshold difusi
      untuk stabilitas komunitas serta kampanye rekomendasi.
- [ ] Implementasi dashboard interaktif (Gephi/Plotly) untuk eksplorasi klaster oleh pengguna akhir.

---

## Lampiran A. Reproduksi

```powershell
python -m pip install -r requirements.txt
python run_analysis.py all
```

Tahap individual: `download`, `preprocess`, `topology`, `centrality`, `communities`,
`diffusion`, `visualization`, `report`.

## Lampiran B. Daftar artefak

| Lokasi | Isi |
|---|---|
| `data/raw/` | 4 file gzip sumber SNAP |
| `data/processed/` | Edge list bersih, node map, metadata, ground-truth |
| `outputs/tables/` | Ringkasan JSON & CSV metrik |
| `outputs/figures/` | 5 visualisasi PNG |
| `outputs/gephi/` | Node attributes, edge list, GEXF, adjacency CSR |
| `reports/laporan_progress_tahap2.md` | Draf laporan ini |
| `Analisis_Jejaring_Amazon_SNA.ipynb` | Notebook tereksekusi (26 sel, visualisasi lengkap) |
"""
    return report


def run_report() -> str:
    with timed("Penyusunan laporan progress Tahap 2"):
        content = build_report()
        path = config.REPORTS / "laporan_progress_tahap2.md"
        path.write_text(content, encoding="utf-8")
        dump_json(
            config.TABLES / "report_manifest.json",
            {"path": str(path), "bytes": len(content.encode("utf-8"))},
        )
        log.info("Laporan tersimpan: %s", path)
    return content


if __name__ == "__main__":
    run_report()
