# Finalisasi Tahap 3 — Girvan-Newman & Diskusi Keterbatasan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lengkapi draft Tahap 3 dengan Girvan-Newman sebagai pembanding Louvain dan ubah bagian keterbatasan menjadi diskusi finalisasi Pekan 16.

**Architecture:** Girvan-Newman dijalankan pada subgraph inti 2.000 node berderajat tertinggi karena versi penuh pada 262k node tidak feasible. Hasilnya ditambahkan sebagai kunci baru di artefak komunitas tanpa mengubah angka Louvain/Leiden/LPA existing. Narasi laporan dan notebook diperbarui dari artefak tersebut, lalu notebook dibangun ulang dan di-push.

**Tech Stack:** Python 3.10, igraph 1.0 (`community_edge_betweenness`, `optimal_count`, `as_clustering`), pandas, nbformat/nbclient, pytest, git.

**Spec:** Instruksi gambar Tahap 3 (Pekan 16, bobot 25%) — analys struktur jaringan lengkap; analisis komunitas Girvan-Newman/Louvain; visualisasi akhir dengan layout tepat + interpretasi; analisis tambahan difusi; diskusi hasil dan keterbatasan.

## Global Constraints

- Girvan-Newman **wajib** di subgraph inti `GIRVAN_NEWMAN_MAX_NODES = 2000` (benchmark: ~6,4 detik).
- Angka Louvain/Leiden/LPA pada graf penuh **tidak boleh berubah**.
- Label bagian keterbatasan harus berbunyi **"Diskusi hasil dan keterbatasan (Finalisasi Proyek — Pekan 16)"**.
- Notebook tetap satu file `.ipynb` tereksekusi, 0 error, seluruh visualisasi tertanam.
- commit conventional dengan body wajib; push ke `origin/main` tanpa force.

## Review Focus

- Subgraph inti yang salah (mis. node acak) → uji memakai top-degree nodes dan asserts `sub.vcount() == 2000`.
- Pemotongan dendrogram yang salah → uji `as_clustering(n=dendrogram.optimal_count)` menghasilkan modularitas maksimum.
- Angka existing berubah → uji diff `community_summary.json` hanya menambah kunci baru.
- Narasi Tahap 2 tertinggal → uji string "Pekan 12–15" tidak ada lagi di laporan/notebook.
- Notebook error setelah regenerate → uji nbclient + `nbformat.validate` + 0 error cells.

---

### Task 1: Tambah Girvan-Newman pada subgraph inti

**Files:**
- Modify: `src/config.py` — tambah `GIRVAN_NEWMAN_MAX_NODES = 2000`
- Modify: `src/communities.py` — tambah `girvan_newman_core()` dan integrasi ke `run_communities()`
- Test: `tests/test_girvan_newman.py`
- Modify: `outputs/tables/community_summary.json` (dihasilkan ulang oleh kode)

**Interfaces:**
- Consumes: `load_graph(config.DATA_PROCESSED / "edges_amazon0302.csv")`, `evaluate_internal()`
- Produces: `community_summary.json` kunci baru `girvan_newman_core` berisi `{nodes, edges, communities, modularity, conductance_mean, size_median, method}`

- [ ] **Step 1: Write failing test** — `tests/test_girvan_newman.py`:
  - `test_core_size()` asserts subgraph GN memakai 2.000 node top-degree
  - `test_modularity_is_optimal()` asserts modularitas hasil >= modularitas cut alternatif pada graph uji 12 node
  - `test_existing_algorithms_unchanged()` asserts kunci `louvain`, `leiden`, `lpa` masih ada dan Q == nilai lama

- [ ] **Step 2: Run test to verify it fails** — `python -m pytest tests/test_girvan_newman.py -v` → FAIL (fungsi belum ada)

- [ ] **Step 3: Implement `girvan_newman_core(graph, max_nodes: int) -> dict`** di `src/communities.py`:
  - Pilih `np.argsort(-degrees)[:max_nodes]`
  - `sub = graph.subgraph([int(x) for x in core_ids])`
  - `dendro = sub.community_edge_betweenness(directed=False)`
  - `membership = dendro.as_clustering(n=dendro.optimal_count).membership`
  - Evaluasi via `evaluate_internal(sub, membership)` + metadata method

- [ ] **Step 4: Integrate into `run_communities()`** — hitung GN sekali, tulis ke `community_summary.json["girvan_newman_core"]`, log ringkasan

- [ ] **Step 5: Run tests** — `python -m pytest tests/test_girvan_newman.py -v` → PASS

- [ ] **Step 6: Regenerate artifact** — `python run_analysis.py --stage communities --validation-only` tidak menghapus GN; jalankan `python run_analysis.py --stage communities` bila perlu

- [ ] **Step 7: Commit** — `feat(communities): add Girvan-Newman core comparison`

### Task 2: Reframe diskusi hasil dan keterbatasan

**Files:**
- Modify: `src/report.py` — ganti judul Bab 6.2 dan tambah paragraf GN
- Modify: `make_notebook.py` — tambah sel GN, ubah judul Bab 11

**Interfaces:**
- Consumes: `community_summary.json["girvan_newman_core"]`
- Produces: laporan & notebook dengan narasi Tahap 3

- [ ] **Step 1: Tulis assertion** — cek string "Pekan 12–15" tidak ada di `reports/laporan_progress_tahap2.md` dan notebook setelah regenerate

- [ ] **Step 2: Run to verify it fails** — string masih ada → FAIL

- [ ] **Step 3: Edit `src/report.py`** — judul Bab 6.2 menjadi "Diskusi hasil dan keterbatasan (Finalisasi Proyek — Pekan 16)"; tambah sub-bab 3.4.1 Girvan-Newman dengan angka dari artefak

- [ ] **Step 4: Edit `make_notebook.py`** — tambah sel tabel GN + penjelasan skala; ubah Bab 11 menjadi "Diskusi hasil dan keterbatasan — Finalisasi Proyek (Pekan 16)"

- [ ] **Step 5: Run assertion** — string lama hilang, angka GN muncul → PASS

- [ ] **Step 6: Commit** — `docs(report): finalize stage 3 discussion and GN results`

### Task 3: Regenerate notebook, verifikasi, push

**Files:**
- Modify: `Analisis_Jejaring_Amazon_SNA.ipynb` (dibangun ulang)
- Modify: `README.md` (opsional, sebut GN)

**Interfaces:**
- Consumes:sel Task 1 & 2
- Produces: notebook tereksekusi + commit di GitHub

- [ ] **Step 1: Rebuild notebook** — `python make_notebook.py`
- [ ] **Step 2: Verify** — `nbformat.validate`, 0 error cells, seluruh PNG tertanam, `python verify_outputs.py`
- [ ] **Step 3: Check staging** — `git status --porcelain`, `git diff --cached --check`, pastikan tidak ada file >100 MB
- [ ] **Step 4: Commit** — `feat(sna): finalize stage 3 deliverables`
- [ ] **Step 5: Push** — `git push origin main`, verifikasi `git ls-remote origin refs/heads/main` == HEAD lokal

## Self-Review

- Spec coverage: semua lima poin gambar Tahap 3 tercakup; GN ditambahkan di Task 1, diskusi final di Task 2, visualisasi sudah ada di notebook.
- Step scan: setiap langkah memiliki satu hasil yang dapat dicek.
- Type consistency: `girvan_newman_core(graph, max_nodes: int) -> dict` dipakai konsisten di Task 1–3.
- Review Focus: kelima risiko memiliki test/assert di Task 1–3.
- Proportion: plan lebih pendek dari kode yang dihasilkan; tidak ada body algoritma lengkap kecuali kontrak igraph yang memang ditentukan.
