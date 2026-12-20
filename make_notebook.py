"""Buat dan eksekusi notebook Jupyter sebagai artefak reproducibility penelitian."""

from __future__ import annotations

import nbformat as nbf
from nbclient import NotebookClient

from src import config


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = []

cells.append(
    md(
        r"""
# Analisis Jejaring Co-Purchase Amazon (SNAP)
### Notebook Reproducibility — Laporan Progress Tahap 2 (Pekan 11)

**Kelompok MrChicken** · Farrell Edric Kelvianto (2311102079) · Rifky Dwi Mahardika (2311102043) · Muhammad Agha Zulfadhli (2311102015)

Topik: *Analisis Jejaring Produk pada Jaringan Co-Purchase E-Commerce Menggunakan Metrik Sentralitas dan Deteksi Komunitas* (Studi Kasus: Amazon Product Co-purchasing Network, SNAP).

---

### Cara membaca notebook ini

Notebook ini adalah **artefak penelitian**, bukan sekadar skrip: narasi, keputusan metodologis, batasan aproksimasi, dan interpretasi ditulis bersama kode. Sel-sel membaca artefak hasil pipeline (`data/processed/`, `outputs/tables/`) agar tetap ringan dibuka; jika artefak belum ada, sel akan otomatis menjalankan pra-pemrosesan. Untuk menghitung ulang **seluruh** metrik berat dari nol, jalankan `python run_analysis.py all` di terminal, lalu *Restart & Run All* notebook ini.

Lima bagian sesuai draft Tahap 2: (1) implementasi & preprocessing, (2) struktur jaringan, (3) metrik awal, (4) visualisasi lengkap Gephi/NetworkX, (5) temuan awal & catatan perbaikan.
"""
    )
)

cells.append(
    md(
        r"""
## 0. Setup, Reproducibility, dan Sumber Data

| Dataset SNAP | Peran dalam penelitian | Skala |
|---|---|---|
| `amazon0302.txt.gz` | Graf co-purchase Maret 2003 (berarah → tidak berarah) — analisis utama | 262.111 node · 1.234.877 edge |
| `com-amazon.ungraph.txt.gz` | Graf co-purchase tidak berarah untuk validasi komunitas | 334.863 node · 925.872 edge |
| `com-amazon.top5000.cmty.txt.gz` | 5.000 komunitas ground-truth kategori produk | 67.462 keanggotaan |
| `amazon-meta.txt.gz` | Judul, grup, sales rank, rating ulasan | 548.552 produk |

Catatan peneliti: `amazon0302` dan `com-Amazon` adalah **snapshot periode berbeda**, sedangkan metadata dikumpulkan tahun 2006. Interpretasi korelasi antar-sumber.data dilakukan secara hati-hati (lihat Bagian 3).
"""
    )
)

cells.append(
    code(
        r"""
from pathlib import Path
import json, random, warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import igraph as ig
import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Image, Markdown, display
from scipy import sparse, stats

from src import config
from src.utils import load_json

SEED = config.RANDOM_SEED
random.seed(SEED)
np.random.seed(SEED)
ig.set_random_number_generator(random.Random(SEED))

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 160
pd.set_option("display.max_colwidth", 58)
pd.set_option("display.float_format", lambda x: f"{x:,.6g}")

display(Markdown(f'''
**Lingkungan:** Python {__import__('sys').version.split()[0]} ·
igraph {ig.__version__} · NetworkX {nx.__version__} · pandas {pd.__version__} ·
seed = `{SEED}` · root = `{config.ROOT}`
'''))
"""
    )
)

cells.append(
    code(
        r"""
# Pastikan artefak preprocessing tersedia; bila belum, jalankan sekali.
from src.preprocess import run_preprocess

required = [
    config.DATA_PROCESSED / "edges_amazon0302.csv",
    config.DATA_PROCESSED / "node_map.csv",
    config.DATA_PROCESSED / "metadata.csv",
    config.DATA_PROCESSED / "ground_truth.csv",
]
if not all(path.exists() for path in required):
    print("Artefak belum lengkap -> menjalankan preprocessing ...")
    run_preprocess()

edges_df = pd.read_csv(config.DATA_PROCESSED / "edges_amazon0302.csv")
node_map = pd.read_csv(config.DATA_PROCESSED / "node_map.csv")
metadata = pd.read_csv(config.DATA_PROCESSED / "metadata.csv")
ground_truth = pd.read_csv(config.DATA_PROCESSED / "ground_truth.csv")
pre = load_json(config.DATA_PROCESSED / "preprocess_stats.json")

display(Markdown("### 1.1 Hasil preprocessing"))
display(pd.DataFrame([
    {"Tahap": "amazon0302 mentah", "Entitas": pre["amazon0302_raw"]["raw_lines"], "Keterangan": "baris edge + header/komentar"},
    {"Tahap": "self-loop dibuang", "Entitas": pre["amazon0302_raw"]["self_loops"], "Keterangan": "relasi produk dengan dirinya sendiri"},
    {"Tahap": "duplikat dibuang", "Entitas": pre["amazon0302_raw"]["duplicates"], "Keterangan": "edge berarah ganda → satu edge tidak berarah"},
    {"Tahap": "edge bersih", "Entitas": pre["amazon0302_raw"]["parsed_edges"], "Keterangan": "digunakan untuk analisis"},
    {"Tahap": "LCC", "Entitas": pre["amazon0302_lcc_nodes"], "Keterangan": f"{100*pre['amazon0302_lcc_nodes']/pre['amazon0302_full_nodes']:.2f}% dari seluruh node"},
    {"Tahap": "metadata produk", "Entitas": pre["metadata_products"], "Keterangan": "sales rank & rating"},
    {"Tahap": "komunitas ground-truth", "Entitas": pre["ground_truth_communities"], "Keterangan": f"{pre['ground_truth_rows']:,} keanggotaan"},
]).style.format({"Entitas": "{:,.0f}"}))
display(edges_df.head())
display(metadata[metadata["salesrank"].notna()].head(3))
"""
    )
)

cells.append(
    md(
        r"""
### 1.2 Keputusan rekayasa data

- **Graf berarah → tidak berarah sederhana.** Relasi "dibeli bersama" bersifat simetris secara konseptual; duplikat arah (i→j dan j→i) digabung menjadi satu edge.
- **Largest Connected Component (LCC).** Menghindari distorsi metrik jarak pada komponen kecil.
- **ID mapping.** `graph_id` (indeks 0…N-1) dipetakan ke `product_id` asli SNAP agar metadata dapat digabung tanpa salah pasang ASIN.
- **Format ganda.** *Edge list* CSV untuk Gephi, dan matriks adjakensi CSR sparse untuk komputasi aljabar graf.
"""
    )
)

cells.append(
    code(
        r"""
# Representasi graf + matriks adjakensi sparse (pelengkap edge list).
graph = ig.Graph(
    edges=edges_df[["source", "target"]].itertuples(index=False, name=None),
    directed=False,
)
rows = edges_df["source"].to_numpy()
cols = edges_df["target"].to_numpy()
n_nodes = graph.vcount()
adjacency = sparse.csr_matrix(
    (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_nodes, n_nodes)
)
adjacency = adjacency.maximum(adjacency.T)  # simetris eksplisit

display(Markdown(f'''
- Graf: **{graph.vcount():,} node**, **{graph.ecount():,} edge**
- Matriks adjakensi: `{adjacency.shape[0]:,} × {adjacency.shape[1]:,}`, **{adjacency.nnz:,} entri bukan nol**
- Simetris: `{bool((adjacency != adjacency.T).nnz == 0)}` · densitas matriks: `{adjacency.nnz / n_nodes**2:.3e}`
'''))
display(pd.DataFrame(adjacency[:6, :6].toarray(), columns=[f"v{i}" for i in range(6)], index=[f"v{i}" for i in range(6)]))
"""
    )
)

cells.append(
    md(
        r"""
## 2. Deskripsi Awal Struktur Jaringan

Metrik topologi dihitung pada LCC. Diameter dan closeness **eksak** tidak feasible pada skala 262k node, sehingga digunakan BFS dari 64 pivot (25% node berderajat tertinggi, 75% node acak). Nilai diameter yang dilaporkan adalah **batas bawah**, bukan nilai eksak.
"""
    )
)

cells.append(
    code(
        r"""
from src.topology import run_topology

if not (config.TABLES / "topology_summary.json").exists():
    run_topology()
topo = load_json(config.TABLES / "topology_summary.json")

topo_table = pd.DataFrame([
    ["Node (LCC)", f"{topo['nodes']:,}", "produk unik"],
    ["Edge (LCC)", f"{topo['edges']:,}", "co-purchase tidak berarah"],
    ["Densitas", f"{topo['density']:.3e}", "graf sangat renggang"],
    ["Komponen terhubung", f"{topo['connected_components']:,}", f"{100*topo['largest_component_share']:.2f}% node di LCC"],
    ["Diameter (batas bawah)", f"{topo['paths']['diameter_lower_bound']} hop", f"BFS {topo['paths']['pivot_count']} pivot"],
    ["Effective diameter p90", f"{topo['paths']['p90_hops']:.1f} hop", f"{topo['paths']['sampled_pairs']:,} pasangan"],
    ["Jarak rata-rata", f"{topo['paths']['mean_hops']:.2f} hop", "estimasi sample"],
    ["Derajat rata-rata / median / maks", f"{topo['degree']['mean']:.2f} / {topo['degree']['median']:.0f} / {topo['degree']['max']:,}", f"p99 = {topo['degree']['p99']:.0f}"],
    ["Transitivitas global", f"{topo['clustering']['global_transitivity']:.4f}", f"CC lokal rata-rata {topo['clustering']['mean_local']:.4f}"],
    ["Triangle", f"{topo['clustering']['triangles']:,}", "estimasi dari CC lokal"],
    ["Assortativitas derajat", f"{topo['assortativity_degree']:.4f}", "≈ 0, tidak ada preferensi derajat kuat"],
    ["Eksponen power-law α", f"{topo['degree']['power_law_fit']['alpha']:.4f}", "MLE kontinu, xmin = 1"],
], columns=["Metrik", "Nilai", "Interpretasi"])
display(topo_table.style.hide(axis="index"))
"""
    )
)

cells.append(
    code(
        r"""
# Visualisasi 1 — Distribusi derajat (log-log) + fitted power-law.
deg_df = pd.read_csv(config.TABLES / "degree_distribution.csv")
degrees, counts = deg_df["degree"].to_numpy(), deg_df["count"].to_numpy()
alpha = topo["degree"]["power_law_fit"]["alpha"]

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.loglog(degrees, counts, "o", ms=4, alpha=0.6, color="#2b6cb0", label="Data")
ax.loglog(degrees, counts[degrees == 1][0] * degrees ** (-alpha), "--", color="#c53030", lw=2, label=f"Power-law α ≈ {alpha:.3f}")
ax.set(title="Distribusi Derajat — Sifat Scale-Free", xlabel="Derajat (log)", ylabel="Jumlah produk (log)")
ax.legend()
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_01_degree_loglog.png")
plt.show()

# Visualisasi 2 — Derajat vs clustering lokal (binned).
local_cc = np.asarray(graph.transitivity_local_undirected(mode="zero"))
degree_arr = np.asarray(graph.degree())
bins = np.unique(np.quantile(degree_arr, np.linspace(0, 1, 31)).astype(int))
bin_id = np.searchsorted(bins, degree_arr, side="right") - 1
frame_cc = pd.DataFrame({"bin": bin_id, "deg": degree_arr, "cc": local_cc})
binned = frame_cc.groupby("bin").agg(deg_mean=("deg", "mean"), cc_mean=("cc", "mean"), n=("cc", "size"))
binned = binned[binned["n"] >= 50]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(binned["deg_mean"], binned["cc_mean"], "o-", color="#2f855a", lw=2, ms=6)
ax.set(title="Koefisien Clustering Lokal per Kelas Derajat", xlabel="Rata-rata derajat", ylabel="Rata-rata CC lokal")
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_02_degree_clustering.png")
plt.show()
"""
    )
)

cells.append(
    md(
        r"""
## 3. Perhitungan Metrik Awal

Degree dan PageRank dihitung eksak. Betweenness menggunakan aproksimasi `cutoff=3` pada seluruh graf (~66 detik di mesin ini); closeness diaproksimasi dari 64 sumber BFS. Korelasi Spearman mengukur hubungan dengan `log10(sales rank)` dan rating — **sales rank lebih kecil berarti lebih laris**.
"""
    )
)

cells.append(
    code(
        r"""
from src.centrality import run_centrality

if not (config.TABLES / "centrality_scores.csv").exists():
    run_centrality()
scores = pd.read_csv(config.TABLES / "centrality_scores.csv")
cent = load_json(config.TABLES / "centrality_summary.json")
tops = pd.read_csv(config.TABLES / "top_products.csv")

display(Markdown(f'''
**Metode:** {cent['method']['betweenness']} · {cent['method']['closeness']} ·
{cent['method']['pagerank']} · {cent['method']['eigenvector']}<br>
**Cakupan:** {cent['coverage']['nodes_with_metadata']:,} node memiliki sales rank,
{cent['coverage']['nodes_with_rating']:,} node memiliki rating (dari {cent['coverage']['nodes_total']:,} node).
'''))

ranked = (
    scores[[c for c in scores.columns if c not in {"salesrank", "avg_rating"}]]
    .sort_values("pagerank", ascending=False)
    .head(10)
    .merge(metadata[["product_id", "title", "group", "salesrank", "avg_rating"]], on="product_id", how="left")
)
display(Markdown("**10 produk teratas menurut PageRank**"))
display(ranked[["product_id", "title", "group", "degree", "pagerank", "salesrank", "avg_rating"]].style.format({"pagerank": "{:.6f}"}))
"""
    )
)

cells.append(
    code(
        r"""
# Tabel korelasi + heatmap.
metric_names = ["degree", "pagerank", "betweenness", "closeness", "eigenvector"]
corr_columns = {}
for key, label in [("vs_log_salesrank", "ρ vs log10(sales rank)"), ("vs_avg_rating", "ρ vs avg rating")]:
    corr_columns[label] = [cent["correlations_spearman"][m][key]["rho"] for m in metric_names]
corr_matrix = pd.DataFrame(corr_columns, index=[m.capitalize() for m in metric_names])
display(corr_matrix.style.format("{:+.5f}").background_gradient(cmap="RdBu_r", vmin=-0.01, vmax=0.01))

fig, ax = plt.subplots(figsize=(7, 4.5))
sns.heatmap(corr_matrix, annot=True, fmt="+.5f", cmap="RdBu_r", center=0,
            vmin=-0.01, vmax=0.01, linewidths=0.5, ax=ax, cbar_kws={"label": "Spearman ρ"})
ax.set_title("Korelasi Sentralitas vs Sales Rank & Rating")
ax.set_ylabel(""); ax.set_xlabel("")
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_03_correlation_heatmap.png")
plt.show()
"""
    )
)

cells.append(
    md(
        r"""
> **Interpretasi jujur:** seluruh |ρ| < 0,01 — praktis tidak ada hubungan linear-monoton antara sentralitas struktural dan popularitas/rating pada pasangan snapshot ini. Ini **bukan** bukti bahwa sentralitas tidak berguna, melainkan bahwa metadata (2006) dan jaringan (2003) tidak se-periodik, serta sales rank bersifat relatif terhadap katalog yang berubah. Rekomendasi: ulangi dengan metadata dan transaksi yang se-waktu.
"""
    )
)

cells.append(
    md(
        r"""
## 4. Deteksi Komunitas dan Validasi Ground-Truth

Louvain dan Leiden sama-sama optimasi modularitas; Leiden menjamin komunitas terhubung baik. Label Propagation (LPA) lebih cepat namun cenderung menghasilkan banyak komunitas kecil. Validasi NMI/ARI dilakukan pada subgraph `com-Amazon` untuk node berlabel ground-truth; komunitas yang tumpang tindih dipetakan ke komunitas pertama (file `top5000` diurutkan berdasarkan kualitas).
"""
    )
)

cells.append(
    code(
        r"""
from src.communities import run_communities

if not (config.TABLES / "community_summary.json").exists():
    run_communities()
comm = load_json(config.TABLES / "community_summary.json")
membership = pd.read_csv(config.TABLES / "communities_amazon0302.csv")

internal_df = pd.DataFrame(comm["amazon0302"]).T
validation_df = pd.DataFrame(comm["validation_com_amazon"]).T
display(Markdown("**Kinerja pada amazon0302**"))
display(internal_df.style.format("{:.4f}"))
display(Markdown("**Validasi ground-truth (com-Amazon)**"))
display(validation_df.style.format("{:.4f}"))
display(Markdown(f"*{comm['note']}*"))
"""
    )
)

cells.append(
    code(
        r"""
# Visualisasi 4 — Distribusi ukuran komunitas (log-log).
fig, ax = plt.subplots(figsize=(9, 5.5))
colors = {"louvain": "#2b6cb0", "leiden": "#c53030", "lpa": "#2f855a"}
for algo in ["louvain", "leiden", "lpa"]:
    sizes = membership[algo].value_counts().sort_index().to_numpy()
    xs = np.arange(1, len(sizes) + 1)
    ax.step(xs, sizes, where="post", color=colors[algo], lw=2, label=f"{algo.upper()} ({len(sizes):,} komunitas)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set(title="Distribusi Ukuran Komunitas (rank-size, log-log)", xlabel="Peringkat komunitas", ylabel="Jumlah node")
ax.legend()
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_04_community_sizes.png")
plt.show()

# Visualisasi 5 — Trade-off modularitas vs konduktansi.
fig, ax = plt.subplots(figsize=(7, 5))
for algo in ["louvain", "leiden", "lpa"]:
    row = comm["amazon0302"][algo]
    ax.scatter(row["conductance_mean"], row["modularity"], s=180, color=colors[algo], label=algo.upper(), zorder=3)
    ax.annotate(algo.upper(), (row["conductance_mean"], row["modularity"]), xytext=(6, 6), textcoords="offset points")
ax.set(title="Trade-off Modularitas vs Konduktansi", xlabel="Konduktansi rata-rata (lebih rendah lebih baik)", ylabel="Modularitas Q (lebih tinggi lebih baik)")
ax.legend()
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_05_modularity_conductance.png")
plt.show()
"""
    )
)

cells.append(
    md(
        r"""
## 5. Simulasi Difusi (Independent Cascade)

Untuk menguji kegunaan praktis metrik sentralitas, 10 seed dipilih dari tiap strategi dan disimulasikan 20 kali dengan probabilitas transmisi p = 0,05. Strategi acak berfungsi sebagai baseline.
"""
    )
)

cells.append(
    code(
        r"""
from src.diffusion import run_diffusion

if not (config.TABLES / "diffusion_summary.json").exists():
    run_diffusion()
diff = load_json(config.TABLES / "diffusion_summary.json")
curves = pd.read_csv(config.TABLES / "diffusion_curves.csv")

diff_table = pd.DataFrame(diff["strategies"]).T[["mean_adoption_share", "mean_cascade_steps"]]
diff_table["mean_adoption_share"] = (100 * diff_table["mean_adoption_share"]).round(3)
diff_table = diff_table.rename(columns={"mean_adoption_share": "Adopsi rata-rata (%)", "mean_cascade_steps": "Langkah rata-rata"})
display(diff_table.style.format("{:.3f}"))

fig, ax = plt.subplots(figsize=(9, 5.5))
for (name, group), color in zip(curves.groupby("strategy"), ["#2b6cb0", "#c53030", "#2f855a", "#d69e2e", "#805ad5"]):
    ax.plot(group["step"], 100 * group["adoption_share"], lw=2.2, color=color, label=name.upper())
ax.set(title=f"Kurva Difusi Independent Cascade (p={diff['probability']}, {diff['trials']} trials)", xlabel="Langkah cascade", ylabel="Node teradopsi (%)")
ax.legend()
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_06_diffusion_curves.png")
plt.show()

fig, ax = plt.subplots(figsize=(8, 4.5))
order = diff_table.sort_values("Adopsi rata-rata (%)")
ax.barh(order.index.str.upper(), order["Adopsi rata-rata (%)"], color="#2b6cb0")
ax.set(title="Adopsi Akhir menurut Strategi Seed", xlabel="Rata-rata node teradopsi (%)")
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_07_diffusion_bars.png")
plt.show()
"""
    )
)

cells.append(
    md(
        r"""
## 6. Penelusuran Konektivitas Antar Node

Bagian ini menjawab tiga pertanyaan operasional: **dari mana node dan edge berasal**, **bagaimana dua produk terhubung**, dan **node mana yang kritis** terhadap konektivitas. Seluruh angka diperifikasi langsung dari file SNAP, bukan dari asumsi.

| Parameter | Sumber | Nilai / aturan |
|---|---|---|
| Node | kolom `FromNodeId`/`ToNodeId` | Id produk 0…262.110, kontigu; identik dengan `Id` di metadata |
| Edge | pasangan (i, j) | i sering dibeli bersama j; arah diabaikan |
| Duplikat arah | audit 1.234.877 baris | 670.170 pasangan muncul dua arah → 899.792 edge unik |
| Ground-truth | `com-Amazon` + `top5000` | Id produk 1…548.551 (bukan indeks graf) |
| Atribut node | `amazon-meta.txt.gz` | ASIN, judul, grup, salesrank, avg rating |
| Atribut turunan | pipeline | degree, PageRank, betweenness, closeness, komunitas |

**Jebakan yang dihindari:** field `similar:` pada metadata memakai **ASIN**, bukan `Id` numerik. Setelah dipetakan ke `product_id`, irisan dengan edge `amazon0302` hanya 283 dari 899.792, dan 557.286 ASIN tidak memiliki padanan. Metadata (2006) dan jaringan (Maret 2003) adalah dua snapshot berbeda — `similar` tidak dapat dipakai sebagai sumber edge.
"""
    )
)

cells.append(
    code(
        r"""
from src.connectivity import NetworkIndex

index = NetworkIndex("amazon0302")
conn = load_json(config.TABLES / "connectivity_summary.json")

id_min, id_max = int(node_map["product_id"].min()), int(node_map["product_id"].max())
display(Markdown(f'''
**Verifikasi ruang ID (amazon0302):**
- `graph_id` = indeks 0…{len(node_map)-1:,} pada edge list
- `product_id` = Id SNAP, rentang {id_min:,}…{id_max:,}, kontigu = {sorted(node_map["product_id"])[:3] == [0,1,2]}
- `graph_id == product_id` untuk semua baris = `{bool((node_map["graph_id"] == node_map["product_id"]).all())}`
- Aturan edge: {conn["edge_rule"]}
'''))

probe_id = int(conn["node_profiles"][0]["product_id"])
profile = index.describe(probe_id)
display(Markdown("**Profil node uji (hub peringkat PageRank 1):**"))
display(pd.Series(profile).to_frame("Nilai"))
display(Markdown("**10 tetangga langsung berderajat tertinggi:**"))
display(pd.DataFrame(index.neighbors(probe_id)[:10]).style.hide(axis="index"))
"""
    )
)

cells.append(
    code(
        r"""
path = index.shortest_path(
    int(conn["node_profiles"][0]["product_id"]),
    int(conn["node_profiles"][1]["product_id"]),
)
display(Markdown(f'''**Jalur terpendek:** {path["source_product_id"]} → {path["target_product_id"]} ({path["hops"]} hop)'''))
display(pd.DataFrame(path["path"])[["from_product_id", "from_title", "to_product_id", "to_title", "edge_exists"]])

hood = index.k_hop_neighborhood(probe_id, radius=2)
display(Markdown(
    f'**Lingkungan 2-hop:** {hood["nodes"]:,} node, {hood["edges"]:,} edge, '
    f'shell 1-hop = {hood["shell_sizes"][1]:,}, shell 2-hop = {hood["shell_sizes"][2]:,}, '
    f'{hood["components"]} komponen'
))
display(pd.DataFrame(conn["k_cores"]).style.format({"share_of_nodes": "{:.2%}"}))
display(Markdown(f'*{conn["k_core_note"]}*'))
display(Markdown(
    f'**Struktur kritis:** {conn["bridges"]["count"]:,} bridge · '
    f'{conn["articulation"]["count"]:,} articulation point'
))
"""
    )
)

cells.append(
    code(
        r"""
display(Markdown("**Visualisasi penelusuran: ego-network hub dan jalur terpendek**"))
display(Image(filename=str(config.FIGURES / "10_connectivity_tracing.png"), width=900))
"""
    )
)

cells.append(
    md(
        r"""
## 7. Visualisasi Jaringan — Gephi & NetworkX

Tiga panel menunjukkan subgraf 350 produk berderajat tertinggi dengan pewarnaan komunitas menurut Louvain, Leiden, dan LPA. Layout yang sama dipakai agar perbedaan partisi mudah dibandingkan. File untuk eksplorasi interaktif di Gephi tersedia di `outputs/gephi/` (node attributes + edge list + GEXF + adjacency CSR).
"""
    )
)

cells.append(
    code(
        r"""
# Subgraf inti + satu layout bersama.
keep = np.argsort(-np.asarray(graph.degree()))[: config.VIS_NODE_LIMIT]
keep = [int(x) for x in keep]
sub = graph.subgraph(keep)
net = nx.Graph()
net.add_nodes_from(range(sub.vcount()))
net.add_edges_from(sub.get_edgelist())
pos = nx.spring_layout(net, seed=SEED, iterations=50)
node_degrees = dict(zip(range(sub.vcount()), sub.degree()))

algo_cols = ["louvain", "leiden", "lpa"]
fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
for ax, algo in zip(axes, algo_cols):
    raw = membership[algo].to_numpy()[keep]
    _, labels = np.unique(raw, return_inverse=True)
    cmap = matplotlib.colormaps.get_cmap("tab20").resampled(int(labels.max()) + 1)
    nx.draw_networkx_nodes(net, pos, node_color=labels, node_size=np.array(list(node_degrees.values())) * 1.6,
                           cmap=cmap, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(net, pos, alpha=0.12, width=0.5, ax=ax)
    ax.set_title(f"{algo.upper()} — {len(np.unique(raw)):,} komunitas (subgraf)", fontsize=12, fontweight="bold")
    ax.axis("off")
fig.suptitle("Perbandingan Partisi Komunitas pada Subgraf Inti", fontsize=15, fontweight="bold", y=0.98)
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_08_community_comparison.png")
plt.show()
"""
    )
)

cells.append(
    code(
        r"""
# Ego-network dari produk dengan derajat tertinggi: siapa "hub" itu?
hub = int(np.argmax(graph.degree()))
neighbors = [int(x) for x in graph.neighbors(hub)]
ego_nodes = [hub] + neighbors
ego = graph.subgraph(ego_nodes)
ego_net = nx.Graph()
ego_net.add_nodes_from(range(ego.vcount()))
ego_net.add_edges_from(ego.get_edgelist())
ego_pos = nx.spring_layout(ego_net, seed=SEED, iterations=60)

product_id = int(node_map.loc[node_map["graph_id"] == hub, "product_id"].iloc[0])
title = metadata.loc[metadata["product_id"] == product_id, "title"]
title = title.iloc[0] if len(title) else "(judul tidak tersedia)"

fig, ax = plt.subplots(figsize=(11, 8))
nx.draw_networkx_nodes(ego_net, ego_pos, node_size=[620 if i == 0 else 90 for i in range(ego.vcount())],
                       node_color=["#c53030" if i == 0 else "#2b6cb0" for i in range(ego.vcount())], ax=ax)
nx.draw_networkx_edges(ego_net, ego_pos, alpha=0.18, ax=ax)
ax.text(*ego_pos[0], "\nHUB", ha="center", va="top", fontsize=9, fontweight="bold", color="#c53030")
ax.set_title(f"Ego-Network Produk Paling Sentral\n{title} (derajat = {graph.degree(hub):,})", fontweight="bold")
ax.axis("off")
fig.tight_layout()
fig.savefig(config.FIGURES / "notebook_09_ego_hub.png")
plt.show()
"""
    )
)

cells.append(
    md(
        r"""
### 7.1 Koleksi lengkap visualisasi pipeline

Berikut seluruh figur yang dihasilkan pipeline `visualization.py` (5 gambar utama). Notebook juga menyimpan 9 figur tambahan di `outputs/figures/notebook_*.png`.
"""
    )
)

cells.append(
    code(
        r"""
figure_captions = {
    "01_degree_distribution.png": "Distribusi derajat (log-log) dengan estimasi power-law.",
    "02_centrality_salesrank.png": "Sentralitas (degree, PageRank) vs sales rank.",
    "03_community_network.png": "Subgraf 350 produk berderajat tertinggi, diwarnai komunitas Louvain.",
    "04_diffusion_curves.png": "Kurva difusi independent cascade menurut strategi seed.",
    "05_algorithm_comparison.png": "Perbandingan NMI/ARI dan modularitas tiga algoritma.",
}
for name, caption in figure_captions.items():
    path = config.FIGURES / name
    if path.exists():
        display(Markdown(f"**{caption}**"))
        display(Image(filename=str(path), width=760))
"""
    )
)

cells.append(
    md(
        r"""
## 8. Temuan Akhir dan Catatan Perbaikan

Sel berikut merangkum angka secara otomatis dari artefak agar narasi tidak pernah "out of sync" dengan data.
"""
    )
)

cells.append(
    code(
        r"""
best_diff = max(diff["strategies"].items(), key=lambda kv: kv[1]["mean_adoption_share"])
best_nmi = max(comm["validation_com_amazon"].items(), key=lambda kv: kv[1]["nmi"])
max_rho = max(
    abs(item["rho"])
    for metric_values in cent["correlations_spearman"].values()
    for item in metric_values.values()
    if item["rho"] is not None
)

display(Markdown(f'''
### Temuan utama

1. **Topologi scale-free dan sangat renggang.** {topo['nodes']:,} node, {topo['edges']:,} edge,
   densitas {topo['density']:.3e}, α ≈ {topo['degree']['power_law_fit']['alpha']:.3f}.
   Sebagian kecil produk menjadi hub; mayoritas memiliki derajat rendah.
2. **Small-world dengan klaster kohesif.** Jarak rata-rata {topo['paths']['mean_hops']:.2f} hop,
   transitive closure {topo['clustering']['global_transitivity']:.4f}, CC lokal rata-rata {topo['clustering']['mean_local']:.4f}.
   Produk ber-betweenness tinggi berfungsi sebagai jembatan antar kategori.
3. **Sentralitas bukan proksi popularitas pada data ini.** |ρ| maksimum hanya {max_rho:.5f}.
   Kemungkinan besar karena metadata (2006) tidak se-periodik dengan jaringan (2003).
4. **Leiden paling kohesif; LPA paling mirip kategori berdasarkan NMI.**
   Leiden: Q = {comm['amazon0302']['leiden']['modularity']:.4f}, konduktansi = {comm['amazon0302']['leiden']['conductance_mean']:.4f}.
   NMI ground-truth tertinggi: {best_nmi[0].upper()} = {best_nmi[1]['nmi']:.4f}, namun ARI ≈ {best_nmi[1]['ari']:.4f}
   (komunitas acuan berukuran kecil dan tumpang tindih).
5. **Seed berbasis sentralitas mengungguli acak dalam difusi.**
   {best_diff[0].upper()} mencapai {100*best_diff[1]['mean_adoption_share']:.2f}% adopti vs
   {100*diff['strategies']['random']['mean_adoption_share']:.2f}% untuk baseline acak
   (≈ {best_diff[1]['mean_adoption_share']/diff['strategies']['random']['mean_adoption_share']:.0f}× lipat).
6. **Struktur hub-and-spoke, bukan inti padat.** k-core maksimum hanya k=6
   ({conn['k_cores'][-2]['nodes']:,} node); {conn['bridges']['count']:,} bridge dan
   {conn['articulation']['count']:,} articulation point. Hub berderajat tinggi bertumpu pada
   banyak node berderajat rendah, sehingga penghapusan beberapa produk penghubung memutus
   jaringan lebih cepat dari perkiraan.

### Catatan perbaikan (Pekan 12–15)

- Hitung diameter/closeness eksak dengan komputasi terdistribusi; nilai saat ini berupa batas bawah/estimasi BFS.
- Ganti betweenness cutoff=3 dengan aproksimasi Brandes berbasis sampel untuk menangkap lintasan lebih panjang.
- Bootstrap NMI/ARI untuk uji signifikansi perbedaan antar algoritma.
- Agregasi ulasan berbobot (*helpful votes*) dan analisis sentimen sebagai pelengkap rating rata-rata.
- Ulangi korelasi dengan metadata yang se-periodik dengan jaringan.
- Uji parameter resolusi Louvain/Leiden dan threshold difusi untuk stabilitas rekomendasi.
'''))
"""
    )
)

cells.append(
    code(
        r"""
figures = sorted(path.name for path in config.FIGURES.glob("*.png"))
display(Markdown(f'''
### Artefak akhir notebook — Finalisasi Proyek (Pekan 16)

Analisis komunitas mencakup Louvain, Leiden, Label Propagation, dan **Girvan-Newman**
pada subgraph inti sebagai pembanding.

- `{config.ROOT / 'Analisis_Jejaring_Amazon_SNA.ipynb'}` — notebook tereksekusi ini
- `{config.OUTPUTS / 'results.json'}` — ringkasan seluruh metrik
- `{config.REPORTS / 'laporan_progress_tahap2.md'}` — draf laporan Tahap 2
- `{config.GEPHI / 'node_attributes.csv'}` · `{config.GEPHI / 'focus_subgraph.gexf'}` · `{config.GEPHI / 'adjacency_core.npz'}`
- `{config.FIGURES}` — **{len(figures)} file PNG** (5 utama + {len(figures)-5} tambahan notebook)

**Reproduksi penuh:** `python run_analysis.py all` lalu *Restart & Run All* notebook.
'''))
"""
    )
)

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.11"},
    "title": "Analisis Jejaring Co-Purchase Amazon (SNAP) — Tahap 2",
    "authors": [
        {"name": "Farrell Edric Kelvianto"},
        {"name": "Rifky Dwi Mahardika"},
        {"name": "Muhammad Agha Zulfadhli"},
    ],
}

raw_path = config.ROOT / "_notebook_unexecuted.ipynb"
nbf.write(notebook, raw_path)
print("Notebook dibuat:", raw_path, "sel:", len(cells))

client = NotebookClient(
    notebook,
    timeout=1200,
    kernel_name="python3",
    resources={"metadata": {"path": str(config.ROOT)}},
    allow_errors=False,
)
executed = client.execute()
out_path = config.ROOT / "Analisis_Jejaring_Amazon_SNA.ipynb"
nbf.write(executed, out_path)
print("Notebook tereksekusi:", out_path, "ukuran MB:", round(out_path.stat().st_size / 1e6, 2))
