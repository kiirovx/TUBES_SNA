# Analisis Jejaring Co-Purchase Amazon (SNAP)

Implementasi pipeline **Social Network Analysis (SNA)** untuk proposal *"Analisis Jejaring
Produk pada Jaringan Co-Purchase E-Commerce Menggunakan Metrik Sentralitas dan Deteksi
Komunitas"* (Kelompok MrChicken, Telkom University, 2026).

Pipeline ini menghasilkan seluruh artefak yang diminta pada **Tahap 2 — Laporan Progress
Proyek (Pekan 11)**: hasil preprocessing, deskripsi struktur jaringan, metrik awal,
visualisasi Gephi/NetworkX, serta temuan awal dan catatan perbaikan.

## Dataset (diunduh otomatis dari SNAP)

| Dataset | Peran |
|---|---|
| `amazon0302.txt.gz` | Graf co-purchase Maret 2003 (262.111 node, 1.234.877 edge) — analisis utama |
| `com-amazon.ungraph.txt.gz` | Graf co-purchase tidak berarah (334.863 node, 925.872 edge) — validasi |
| `com-amazon.top5000.cmty.txt.gz` | 5.000 komunitas ground-truth kategori produk (NMI/ARI) |
| `amazon-meta.txt.gz` | Metadata 548.552 produk: judul, grup, salesrank, rating ulasan |

Semua file disimpan di `data/raw/` (total ±220 MB).

## Instalasi

```powershell
python -m pip install -r requirements.txt
```

## Menjalankan

```powershell
# Seluruh pipeline (unduh -> preprocessing -> analisis -> visualisasi -> laporan)
python run_analysis.py all

# Tahap tertentu saja (misalnya setelah mengubah parameter)
python run_analysis.py --stage topology --stage centrality --pivots 100
python run_analysis.py --stage report
```

Argumen penting: `--betweenness-strategy core|cutoff`, `--pivots N`,
`--force-download`, `--no-aggregate`, `--validation-only` (khusus `communities`).

Contoh pelacakan konektivitas antar-node dari Python:

```python
from src.connectivity import NetworkIndex
idx = NetworkIndex("amazon0302")
idx.describe(14949)                  # profil: ASIN, judul, sentralitas, komunitas
idx.neighbors(14949)[:10]            # 10 tetangga berderajat tertinggi
idx.shortest_path(14949, 4429)       # jalur terpendek + bukti edge tiap langkah
idx.k_hop_neighborhood(14949, 2)     # lingkungan 2-hop
idx.bridges(); idx.articulation_points(); idx.k_core(5)
```

Tahap tersedia: `download`, `preprocess`, `topology`, `centrality`, `communities`,
`diffusion`, `connectivity`, `visualization`, `report`.

## Arsitektur

```
run_analysis.py           CLI / orchestrator
src/
  config.py               path, URL dataset, parameter analisis
  download.py             unduh + validasi gzip
  preprocess.py           cleaning, LCC, metadata, ground-truth, node map
  topology.py             node/edge/density/diameter/degree/clustering
  centrality.py           degree, PageRank, betweenness, closeness, eigenvector + Spearman
  communities.py          Louvain, Leiden, LPA + modularitas, konduktansi, NMI, ARI
  diffusion.py            independent cascade (degree/PR/betweenness/closeness/random)
  connectivity.py         pelacakan node: identitas, tetangga, BFS lintasan, k-core, bridge
  connectivity_plot.py    visualisasi ego-network + jalur terpendek
  visualization.py        grafik PNG + ekspor Gephi CSV/GEXF/NPZ
  report.py               draf laporan Markdown Tahap 2
data/raw/                 dataset SNAP mentah
data/processed/           edge list bersih, node map, metadata, ground-truth
outputs/tables/           CSV & JSON hasil analisis
outputs/figures/          visualisasi PNG
outputs/gephi/            node_attributes.csv, edges.csv, focus_subgraph.gexf, adjacency_core.npz
reports/                  laporan_progress_tahap2.md
logs/pipeline.log         log eksekusi
```

## Notebook Jupyter

`Analisis_Jejaring_Amazon_SNA.ipynb` adalah versi notebook **sudah tereksekusi** dari seluruh
analisis (26 sel: 11 narasi + 15 kode, 0 error, 14 gambar tertanam, 10 tabel). Notebook
membaca artefak hasil pipeline agar ringan dibuka; jika artefak belum ada, sel otomatis
menjalankan preprocessing. Untuk membuat ulang dan mengeksekusi notebook dari nol:

```powershell
python make_notebook.py
```

Figur tambahan hasil notebook disimpan sebagai `outputs/figures/notebook_*.png` (9 file).

## Catatan metodologis

- Graf amazon0302 berarah diubah menjadi **tidak berarah sederhana** untuk metrik SNA
  (self-loop dan duplikat dibuang), lalu diambil **komponen terhubung terbesar (LCC)**.
- Metrik mahal (betweenness, closeness, diameter) dihitung dengan **aproksimasi terdokumentasi**
  agar tetap feasible pada skala ~260k node; metode dan batasannya dicantumkan pada laporan.
- NMI/ARI dihitung pada subgraph `com-Amazon` untuk node berlabel ground-truth; karena
  komunitas Amazon tumpang tindih, setiap node dipetakan ke komunitas pertamanya (file
  `top5000` diurutkan berdasarkan kualitas) sebagai pendekatan label tunggal.
- `amazon0302` dan `com-Amazon` adalah snapshot periode berbeda; interpretasi lintas graf
  dilakukan secara hati-hati dan dicatat pada laporan.

## Kelompok

Farrell Edric Kelvianto (2311102079) · Rifky Dwi Mahardika (2311102043) ·
Muhammad Agha Zulfadhli (2311102015)
