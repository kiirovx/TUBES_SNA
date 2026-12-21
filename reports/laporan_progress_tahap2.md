# Laporan Progress Proyek — Tahap 2 (Pekan 11, Bobot 10%)

**Topik:** Analisis Jejaring Produk pada Jaringan Co-Purchase E-Commerce Menggunakan
Metrik Sentralitas dan Deteksi Komunitas (Studi Kasus: Amazon Product Co-purchasing Network, SNAP)

**Kelompok MrChicken** — Farrell Edric Kelvianto (2311102079), Rifky Dwi Mahardika
(2311102043), Muhammad Agha Zulfadhli (2311102015)

**Tanggal:** 21 December 2026 &nbsp;|&nbsp; **Versi draf:** 1.0 &nbsp;|&nbsp;
**Status:** Hasil awal implementasi (siap ditinjau)

---

## Ringkasan Eksekutif

Pipeline analisis jejaring telah diimplementasikan sepenuhnya dalam Python dan dijalankan
pada dataset SNAP sesuai proposal. Dari **1.234.877** edge
mentah, setelah pembersihan (self-loop & duplikat) dan pengambilan komponen terbesar diperoleh graf
**262.111 node** dan **899.792 edge** dengan densitas
**2.62e-05**. Jaringan bersifat *scale-free* (eksponen power-law
α ≈ 1.5581) dengan koefisien clustering global
**0.2361** dan diameter minimum teramati
**28 hop**. Analisis sentralitas, korelasi dengan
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
| amazon0302 (berarah → tidak berarah) | 1.234.881 | 0 | 335.085 | 899.792 |
| com-Amazon (ground-truth) | 925.876 | 0 | 0 | 925.872 |

- Node awal amazon0302: **262.111** → LCC:
  **262.111** (100.00%).
- Metadata terbaca: **548.552** produk (salesrank, avg rating, grup, judul).
- Komunitas ground-truth: **5.000** komunitas,
  **67.462** keanggotaan.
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
| Node (LCC) | 262.111 | Produk unik |
| Edge (LCC) | 899.792 | Relasi co-purchase tidak berarah |
| Densitas | 2.62e-05 | Graf sangat renggang |
| Komponen terhubung | 1 | 100.00% node di LCC |
| Diameter (estimasi bawah) | 28 hop | BFS dari 64 pivot |
| *Effective diameter* (p90) | 11.0 hop | Estimasi sample 16.775.104 pasangan |
| Rata-rata jarak (sample) | 8.23 hop | — |
| Derajat rata-rata | 6.87 | Median 6, maks 420 |
| Bagian node derajat=1 | 2.3% | — |
| Clustering global (transitivitas) | 0.2361 | Rata-rata lokal 0.4198 |
| Triangle | 717.719 | — |
| Assortativitas derajat | -0.0025 | Hampir nol → tidak ada preferensi derajat yang kuat |

Distribusi derajat mengikuti hukum pangkat dengan α ≈
**1.5581** (estimasi MLE, xmin =
1.0). Kombinasi *small-world* (jarak pendek) dan
clustering tinggi menunjukkan adanya klaster produk yang rapat dengan beberapa produk
*hub* penghubung.

---

## 3. Perhitungan Metrik Awal

### 3.1 Ringkasan metode

| Metrik | Metode |
|---|---|
| Degree | Eksak (igraph) |
| PageRank | ARPACK, damping 0.85 |
| Betweenness | cutoff=3 pada seluruh graf |
| Closeness | approksimasi BFS dari 64 pivot (akar kemiripan + acak) |
| Eigenvector | igraph ARPACK |
| Komunitas | Modularity-based (Louvain, Leiden) + Label Propagation |
| Difusi | Independent cascade, p=0.05, 20 trials |

Cakupan metadata: **258.942** node memiliki
sales rank dan **259.168** node memiliki rating
dari **262.111** node graf.

### 3.2 Produk dengan sentralitas tertinggi (contoh 3 teratas per metrik)

| Metrik | Skor | Product ID | Judul | Sales rank |
| --- | --- | --- | --- | --- |
| degree | 420 | 14949 | Fodor's Australia 2000 | 793.062 |
| degree | 405 | 4429 | Harley-Davidson Panheads, 1948-1965/M418 | 147.799 |
| degree | 363 | 33 | Double Jeopardy (T*Witches, 6) | 97.166 |
| pagerank | 0.000195235 | 14949 | Fodor's Australia 2000 | 793.062 |
| pagerank | 0.000187055 | 4429 | Harley-Davidson Panheads, 1948-1965/M418 | 147.799 |
| pagerank | 0.000184356 | 33 | Double Jeopardy (T*Witches, 6) | 97.166 |
| betweenness | 1.2438e+06 | 4429 | Harley-Davidson Panheads, 1948-1965/M418 | 147.799 |
| betweenness | 1.02405e+06 | 33 | Double Jeopardy (T*Witches, 6) | 97.166 |
| betweenness | 770859 | 8 | Losing Matt Shepard | 277.409 |
| closeness | 0.228571 | 4429 | Harley-Davidson Panheads, 1948-1965/M418 | 147.799 |
| closeness | 0.214047 | 297 | The Rurouni Kenshin NB: 6 | 786.503 |
| closeness | 0.213333 | 93 | BizPricer¿ Business Valuation Manual w/Software | 1.485.593 |
| eigenvector | 1 | 4429 | Harley-Davidson Panheads, 1948-1965/M418 | 147.799 |
| eigenvector | 0.34378 | 2501 | The Narcissistic Family : Diagnosis and Treatment | 9.727 |
| eigenvector | 0.306475 | 2353 | Committed | 437.762 |

### 3.3 Korelasi Spearman dengan sales rank & rating

| Metrik | ρ vs log10(sales rank) | ρ vs avg rating | n |
| --- | --- | --- | --- |
| degree | 0.0001 | 0.0020 | 258.942 |
| pagerank | -0.0002 | 0.0023 | 258.942 |
| betweenness | 0.0032 | -0.0001 | 258.942 |
| closeness | 0.0015 | -0.0017 | 258.942 |
| eigenvector | 0.0001 | -0.0025 | 258.942 |

> Interpretasi: sales rank **lebih kecil = lebih laris**. Korelasi negatif berarti produk
> sentral cenderung lebih laris. Nilai ρ yang sangat kecil pada snapshot ini menunjukkan
> praktis tidak berkorelasi (|ρ| < 0,05); hal ini perlu ditafsirkan dengan hati-hati karena metadata
> dikumpulkan pada 2006 sedangkan jaringan amazon0302 berasal dari Maret 2003.

### 3.4 Deteksi komunitas pada amazon0302

| Algoritma | Jumlah komunitas | Modularitas Q | Konduktansi | Median ukuran | 10 komunitas terbesar |
| --- | --- | --- | --- | --- | --- |
| LOUVAIN | 179 | 0.9010 | 0.0503 | 448 | 34.3% |
| LEIDEN | 260 | 0.9057 | 0.0401 | 25.5 | 36.1% |
| LPA | 19.589 | 0.7367 | 0.2743 | 9 | 4.2% |
| GIRVAN-NEWMAN* | 633 | 0.8989 | 0.0031 | 1 | — |

#### 3.4.1 Girvan-Newman sebagai pembanding

Girvan-Newman (iterative edge betweenness) pada subgraph 2,000 node berderajat tertinggi; dendrogram dipotong pada optimal_count=633

Girvan-Newman dijalankan pada **2.000 node berderajat tertinggi**
dengan **2.643 edge**. Versi penuh pada 262.111 node tidak feasible
karena setiap iterasi menghitung ulang *edge betweenness*; baris bertanda `*` di tabel
3.4 karenanya tidak sebanding langsung dengan tiga algoritma pada graf penuh.
Median ukuran komunitas = 1 menunjukkan mayoritas komunitas
GN adalah **singleton** — artefak batas resolusi modularitas pada subgraph kecil, bukan
klaster yang bermakna secara ekonomi.

### 3.5 Validasi terhadap ground-truth (com-Amazon)

| Algoritma | NMI | ARI | Modularitas |
| --- | --- | --- | --- |
| LOUVAIN | 0.5550 | 0.0067 | 0.9970 |
| LEIDEN | 0.5556 | 0.0068 | 0.9970 |
| LPA | 0.6127 | 0.0068 | 0.9470 |

Evaluasi dilakukan pada **16.716** node berlabel
ground-truth (dari 5.000 komunitas
kategori Amazon); **13.537** di antaranya
memiliki lebih dari satu keanggotaan komunitas. NMI/ARI dihitung pada subgraph com-Amazon untuk node berlabel ground-truth; komunitas yang tumpang tindih dipetakan ke komunitas pertama (peringkat kualitas tertinggi). amazon0302 dan com-Amazon adalah snapshot berbeda.

### 3.6 Simulasi difusi

| Strategi seed | Adopsi rata-rata | Langkah rata-rata |
| --- | --- | --- |
| DEGREE | 0.15% | 10.1 |
| PAGERANK | 0.14% | 9.9 |
| BETWEENNESS | 0.15% | 11.4 |
| CLOSENESS | 0.10% | 9.6 |
| RANDOM | 0.01% | 3.7 |

Seed berbasis sentralitas dibandingkan dengan seed acak (10 seed,
p=0.05).

---

## 4. Visualisasi Awal

Visualisasi dihasilkan dengan NetworkX/Matplotlib; file Gephi (`node_attributes.csv`,
`edges_amazon0302.csv`, `focus_subgraph.gexf`) siap dibuka di Gephi untuk eksplorasi interaktif.

![01 degree distribution.png](../outputs/figures/01_degree_distribution.png)

*Gambar 1. Distribusi derajat (skala log-log) dengan estimasi power-law.*

![02 centrality salesrank.png](../outputs/figures/02_centrality_salesrank.png)

*Gambar 2. Hubungan sentralitas (degree, PageRank) dengan sales rank.*

![03 community network.png](../outputs/figures/03_community_network.png)

*Gambar 3. Subgraf produk berderajat tertinggi, diwarnai komunitas Louvain.*

![04 diffusion curves.png](../outputs/figures/04_diffusion_curves.png)

*Gambar 4. Kurva difusi independent cascade menurut strategi seed.*

![05 algorithm comparison.png](../outputs/figures/05_algorithm_comparison.png)

*Gambar 5. Perbandingan algoritma berdasarkan NMI/ARI dan modularitas.*

![10 connectivity tracing.png](../outputs/figures/10_connectivity_tracing.png)

*Gambar 6. Ego-network hub dan jalur terpendek antar dua produk.*

---

## 5. Penelusuran Konektivitas Antar Node

### 5.1 Parameter dan provenansi data

| Parameter | Sumber nilai | Keterangan |
| --- | --- | --- |
| Sumber | amazon0302.txt.gz (SNAP) | 1.234.877 baris; header `# Nodes: 262111 Edges: 1234877` |
| Node | FromNodeId / ToNodeId | Id produk 0…262.110 (kontigu, identik dengan `Id` metadata) |
| Edge | pasangan (i, j) | i sering dibeli bersama j; 670.170 pasangan muncul dua arah |
| Ground-truth | com-Amazon + top5000 | Id produk 1…548.551; kategori Amazon sebagai komunitas |
| Atribut node | amazon-meta.txt.gz | ASIN, judul, grup, salesrank, avg rating, ulasan |
| Atribut turunan | pipeline Python | degree, PageRank, betweenness, closeness, eigenvector, komunitas |
| Pemetaan | node_map.csv | graph_id ↔ product_id (ASIN melalui metadata) |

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
| 14949 | Fodor's Australia 2000 | 420 | 1 | 36 | 793.062 | 5.0 |
| 4429 | Harley-Davidson Panheads, 1948-1965/M418 | 405 | 2 | 22 | 147.799 | 4.5 |
| 33 | Double Jeopardy (T*Witches, 6) | 363 | 3 | 8 | 97.166 | 5.0 |
| 10519 | Pilgrim | 335 | 5 | 50 | 141.107 | 4.5 |
| 12771 | Jorge Negrete | 330 | 4 | 78 | 305.561 | 4.0 |

### 5.3 Contoh lintasan terpendek (BFS eksak pada graf utama)

| Dari | Ke | Hop | Rantai product_id |
| --- | --- | --- | --- |
| 14949 | 4429 | 3 | 186507 → 5121 → 4429 |
| 33 | 10519 | 4 | 40729 → 2501 → 123274 → 10519 |
| 12771 | 202860 | 6 | 93960 → 225760 → 207605 → 98259 → 202859 → 202860 |

Setiap langkah lintasan diverifikasi dengan `are_connected(u, v) == True`; bukti lengkap
(judul dan derajat tiap node) tersimpan di `outputs/tables/connectivity_summary.json`.

### 5.4 Konektivitas inti (k-core), jembatan, dan titik artikulasi

| k | Node | Edge | Bagian dari graf |
| --- | --- | --- | --- |
| 3 | 248.157 | 878.813 | 94.68% |
| 4 | 237.079 | 847.028 | 90.45% |
| 5 | 158.658 | 566.119 | 60.53% |
| 6 | 286 | 950 | 0.11% |
| 7 | 0 | 0 | 0.00% |

k-core maksimum = 6 (286 node). Struktur jaringan adalah hub-and-spoke: beberapa produk berderajat sangat tinggi, tetapi tidak ada inti padat dengan derajat minimum >= 7 pada subgraph induksi mana pun.

Selain itu terdeteksi **6.878 bridge** (edge yang jika dihapus
memecah konektivitas) dan **7.371 articulation point**
(node kritis). Angka ini konsisten dengan bentuk hub-and-spoke: penghapusan satu produk
penghubung memutus banyak pasangan produk lain.

---

## 6. Diskusi Hasil dan Keterbatasan

### 6.1 Temuan awal

1. **Topologi bersifat scale-free dan renggang.** Densitas 2.62e-05 dengan
   α ≈ 1.5581: sebagian kecil produk menjadi *hub*,
   mayoritas produk memiliki sedikit koneksi.
2. **Klaster kuat tetapi jembatan langka.** Transitivitas
   0.2361 dan jarak rata-rata
   8.23 hop mengindikasikan komunitas produk yang kohesif;
   produk ber-betweenness tinggi berpotensi menjadi jembatan antar kategori.
3. **Sentralitas praktis tidak berkorelasi (|ρ| < 0,05) dengan popularitas.** Nilai ρ terbesar dengan sales
   rank hanya 0.0032 (betweenness). Ini mengindikasikan
   metrik struktural tidak dapat dipakai sendiri sebagai proksi popularitas pada pasangan
   snapshot yang tidak sewaktu; perlu uji dengan data transaksi yang se-periodik.
4. **Deteksi komunitas kuat secara struktural, tapi sulit cocok dengan kategori kecil.**
   Pada amazon0302, Leiden memperoleh modularitas tertinggi dan konduktansi terendah.
   Pada validasi ground-truth, NMI tertinggi dicapai LPA
   (0.6127), namun ARI masih sangat rendah karena mayoritas komunitas
   acuan berukuran kecil (median 8 node) dan saling tumpang tindih.
5. **Difusi sensitif terhadap pemilihan seed.** Strategi terbaik menghasilkan adopti
   betweenness sebesar
   0.15% node,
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
