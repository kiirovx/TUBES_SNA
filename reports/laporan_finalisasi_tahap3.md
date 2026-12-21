# Laporan Finalisasi Proyek — Tahap 3 (Pekan 16, Bobot 25%)

**Topik:** Analisis Jejaring Produk pada Jaringan Co-Purchase E-Commerce Menggunakan
Metrik Sentralitas dan Deteksi Komunitas (Studi Kasus: Amazon Product Co-purchasing Network, SNAP)

**Kelompok MrChicken** · Farrell Edric Kelvianto (2311102079) · Rifky Dwi Mahardika (2311102043) ·
Muhammad Agha Zulfadhli (2311102015)

**Tanggal:** 21 December 2026 · **Status:** finalisasi · **Versi:** 1.0

---

## 1. Ringkasan eksekutif

Proyek ini menghasilkan pipeline SNA lengkap yang berjalan dari unduhan dataset SNAP hingga
laporan dan notebook tereksekusi. Graf utama terdiri atas **262.111 node** dan
**899.792 edge** co-purchase. Analisis menyentuh seluruh poin Tahap 3: struktur
jaringan, komunitas dengan **Louvain, Leiden, Label Propagation, dan Girvan-Newman**,
visualisasi akhir, difusi informasi, serta diskusi keterbatasan.

Temuan inti: jaringan bersifat *scale-free* (α ≈ 1.558)
dengan densitas 2.619e-05 dan k-core maksimum hanya k=6
(286 node) — struktur **hub-and-spoke**, bukan inti padat.
Komunitas sangat kuat secara modularitas (Leiden Q = 0.9057) tetapi
kurang cocok dengan kategori Amazon (NMI terbaik 0.6127, ARI ≈
0.0068). Sentralitas praktis tidak berkorelasi dengan sales rank
(|ρ| maksimum 0.00317), namun efektif sebagai seed difusi
(0,15% vs 0,01%
untuk seed acak).

---

## 2. Sumber data dan keterhubungan antar-graf

| Dataset | Peran | Ruang ID | Skala |
| --- | --- | --- | --- |
| amazon0302.txt.gz | graf utama | 0…262.110 | 262.111 node · 899.792 edge |
| com-amazon.ungraph.txt.gz | graf validasi | 1…548.551 | 334.863 node · 925.872 edge |
| com-amazon.top5000.cmty.txt.gz | komunitas acuan | product_id | 5.000 komunitas |
| amazon-meta.txt.gz | atribut node | product_id + ASIN | 548.552 produk |

**Keterhubungan antar-graf** hanya terjadi melalui `product_id`. Pada `amazon0302`,
`graph_id == product_id` (0…262.110); pada `com-Amazon`, node memakai
`product_id` asli (1…548.551) sehingga diperlukan `node_map_com.csv`. Metadata dihubungkan
melalui `product_id`, sedangkan ASIN dipakai hanya untuk identifikasi produk.

**Asal edge:** fitur Amazon *"Customers Who Bought This Item Also Bought"* — ko-kejadian dua
produk dalam keranjang belanja. Dari 1.234.881 baris mentah,
335.085 duplikat arah digabung menjadi
899.792 edge tidak berarah. Field `similar:` pada metadata
berisi ASIN dan **bukan sumber edge**; setelah dipetakan, hanya 283 edge yang irisan.

---

## 3. Hasil analisis

### 3.1 Struktur jaringan

| Metrik | Nilai |
|---|---|
| Node / edge | 262.111 / 899.792 |
| Densitas | 2.619e-05 |
| Derajat rata-rata / maksimum | 6.87 / 420 |
| Koefisien clustering global | 0.2361 (717.719 triangle) |
| Jarak rata-rata (estimasi) | 8.23 hop |
| Diameter (batas bawah) | 28 hop |
| Assortativitas derajat | -0.0025 |

### 3.2 Sentralitas

Lima metrik dihitung: degree, PageRank, betweenness (cutoff=3), closeness (64 pivot BFS), dan
eigenvector. Cakupan metadata: 258.942 node memiliki
sales rank dan 259.168 node memiliki rating.

| Metrik | ρ vs log10(sales rank) | ρ vs rating |
| --- | --- | --- |
| DEGREE | 0.00010 | 0.00197 |
| PAGERANK | -0.00020 | 0.00231 |
| BETWEENNESS | 0.00317 | -0.00013 |
| CLOSENESS | 0.00151 | -0.00174 |
| EIGENVECTOR | 0.00011 | -0.00254 |

### 3.3 Komunitas

| Algoritma | Komunitas | Q | Konduktansi | Median ukuran |
| --- | --- | --- | --- | --- |
| LOUVAIN | 179 | 0.9010 | 0.0503 | 448.0 |
| LEIDEN | 260 | 0.9057 | 0.0401 | 25.5 |
| LPA | 19.589 | 0.7367 | 0.2743 | 9.0 |
| GIRVAN-NEWMAN* | 633 | 0.8989 | 0.0031 | 1.0 |

`*` Girvan-Newman dijalankan pada subgraph inti **2.000 node** dengan
2.643 edge, dendrogram dipotong pada `optimal_count=633`.
Angkanya tidak sebanding langsung dengan tiga algoritma graf penuh.

| Algoritma | NMI | ARI | Q |
| --- | --- | --- | --- |
| LOUVAIN | 0.5550 | 0.0067 | 0.9970 |
| LEIDEN | 0.5556 | 0.0068 | 0.9970 |
| LPA | 0.6127 | 0.0068 | 0.9470 |

### 3.4 Difusi dan konektivitas

| Strategi seed | Adopsi rata-rata | Langkah rata-rata |
| --- | --- | --- |
| DEGREE | 0,15% | 10.1 |
| PAGERANK | 0,14% | 9.9 |
| BETWEENNESS | 0,15% | 11.4 |
| CLOSENESS | 0,10% | 9.6 |
| RANDOM | 0,01% | 3.7 |

Terdapat **6.878 bridge** dan
**7.371 articulation point**. Contoh jalur terpendek:
`14949 → 186507 → 5121 → 4429` (3 hop), dengan setiap langkah terverifikasi sebagai edge asli.

---

## 4. Diskusi hasil

### 4.1 Topologi: hub-and-spoke, bukan inti padat

Densitas 2.619e-05, α ≈ 1.558, dan
assortativitas ≈ 0 menunjukkan jaringan yang sangat renggang dengan sedikit produk berderajat
sangat tinggi. Transitivitas 0.2361 dan jarak rata-rata
8.23 hop memberi kesan *small-world*, tetapi k-core maksimum
hanya k=6 (286 node). Artinya, klaster terbentuk karena
beberapa hub mengikat banyak node berderajat rendah, bukan karena inti yang saling terhubung
rapat. Implikasinya: jaringan tahan terhadap kegagalan node acak, tetapi rapuh terhadap
penghapusan Produk kunci.

### 4.2 Sentralitas menjelaskan pengaruh, bukan popularitas

Produk `14949` memiliki derajat
420 dan menjadi peringkat PageRank 1. Namun korelasi
Spearman terhadap `log10(sales rank)` hanya |ρ| ≤ 0.00317. Ini bukan kontradiksi:
sentralitas mengukur **posisi struktural**, sedangkan sales rank mengukur **popularitas relatif**
pada katalog yang berubah. Keduanya tidak dapat dipertukarkan. Untuk rekomendasi, centrality
lebih berguna sebagai penentu *hub* dan jembatan, bukan sebagai peringkat laris.

### 4.3 Komunitas: konteks belanja, bukan taksonomi

Leiden unggul dalam kohesi struktural (Q = 0.9057,
konduktansi = 0.0401), sementara LPA memiliki NMI tertinggi
(0.6127). Namun ARI semua algoritma ≈ 0.0068. Kombinasi
ini mengatakan: partisi kami menangkap pola belanja bersama, bukan kategori produk Amazon.
Karena itu klaster ini cocok untuk **bundling dan cross-selling**, tetapi tidak untuk navigasi
kategori. Girvan-Newman menghasilkan 633 komunitas pada subgraph inti
dengan median ukuran 1.0 — mayoritas **singleton**, artefak batas
resolusi modularitas yang tidak boleh dibaca sebagai klaster ekonomi.

### 4.4 Difusi: seed sentral efektif, tetapi cascade pendek

Seed berbasis BETWEENNESS mencapai 0,15%
adopsi, sekitar 23×
lipat dari baseline acak. Namun secara absolut adopti masih kecil dan berhenti dalam ≈
11 langkah. Untuk kampanye nyata, probabilitas
transmisi atau jumlah seed perlu dinaikkan; hasil ini lebih tepat dipakai sebagai perbandingan
relatif strategi daripada estimasi jangkauan absolut.

### 4.5 Konektivitas: node kritis perlu dijaga

6.878 bridge dan 7.371 articulation
point menegaskan bahwa penghapusan sedikit produk penghubung dapat memecah jaringan. Dalam
konteks katalog, ini berarti produk jembatan sebaiknya tidak dihapus dari rekomendasi atau
bundling hanya karena penjualannya rendah.

---

## 5. Keterbatasan analisis

1. **Aproksimasi metrik mahal.** Diameter 28 hop adalah
   batas bawah dari BFS 64 pivot; closeness diaproksimasi dari pivot
   yang sama; betweenness memakai cutoff=3. Nilai eksak membutuhkan komputasi terdistribusi.
2. **Girvan-Newman bersifat parsial.** Karena iterasi *edge betweenness* tidak feasible pada
   262.111 node, algoritma dijalankan hanya pada 2.000 node
   berderajat tertinggi. Hasilnya tidak mewakili seluruh katalog.
3. **Snapshot tidak se-periodik.** Graf adalah data Maret 2003, metadata dikumpulkan 2006.
   Field `similar` memakai ASIN dan hanya 283 edge yang cocok. Interpretasi together antara
   struktur dan atribut harus bersifat eksploratif, bukan kausal. Artinya, interpretasi bersama
   antara keduanya tidak boleh dijadikan dasar klaim sebab-akibat.
4. **Ground-truth tumpang tindih dan berukuran kecil.** Dari 5.000
   komunitas, median anggota hanya 8 node dan 13.537
   node memiliki lebih dari satu label. Pemetaan ke komunitas pertama menyederhanakan struktur
   dan menjelaskan ARI yang sangat rendah.
5. **Edge tanpa bobot dan waktu.** Graf hanya menyimpan ada/tidaknya co-purchase; tidak ada
   jumlah transaksi, urutan waktu, atau dinamika katalog. Pertanyaan *network dynamics* tidak
   dapat dijawab dari dataset ini.
6. **Batas resolusi modularitas.** LPA menghasilkan 19.589 komunitas,
   GN 633 dengan median 1. Modularitas tinggi saja tidak menjamin klaster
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
