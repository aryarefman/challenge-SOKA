# Perjalanan Evolusi `DeconvID-WF` (Tim C-8): `v1` sampai `v8.0-clean`

Folder ini memisahkan setiap tonggak besar pengembangan solver **DeconvID-WF** dari versi fondasi awal sampai versi final paling bersih agar alur kerja dari awal hingga akhir mudah dibaca, dibandingkan per-diff, dan dijelaskan pada **ujian lisan SOKA**.

> **Catatan Penting Upload SOKA Judge:** Untuk upload ke SOKA Judge, tetap gunakan file tunggal **[`../solver.py`](../solver.py)** di root repository (identik byte-per-byte dengan `07_v8.0_clean.py`). Folder `versions/` ini murni arsip kronologis pembelajaran dan perbandingan diff.

---

## Ringkasan Kronologis Versi (`01` -> `07`)

| # | File | Versi / Run | Baris | Ukuran | SHA-256 (16 char) | Terobosan Utama |
|---|---|---|---:|---:|---|---|
| **01** | [`01_v2.4_foundation.py`](01_v2.4_foundation.py) | `v1 -> v2.4` (commit `625917d`) | 4,393 | 185.6 KB | `0B4D0C3372E826EF` | **Fondasi 4-fase lengkap:** Phase 0 EB-EM Deconvolution + HiGHS Water-Filling LP, Phase 1 Symmetry-Exact VM-MIPS Canary, Phase 2 Differential Task-Length ID (`O(1)` biseksi + Log-Normal MAP), Phase 3 `TwinState` inkremental + VND (`N1/N2/N3/N4`) + Iterated Greedy, Phase 4 Direct Oracle Polish. |
| **02** | [`02_v4.4_pack_swap.py`](02_v4.4_pack_swap.py) | `v4.4` (Graded `#146`) | 5,279 | 230.9 KB | `79A39651C65BE39E` | **Terobosan SLA / Compliance (`K`):** Tardiness-Aware Moore-Hodgson (`_moore_hodgson_tard_1pe/2pe`), MI-Conserving 1-for-k Pack Swap (`exact_pack_swap_sla`), Speed-Tardiness Swap (`_generalized_speed_tard_swap`), Dual-Track Pure (`0.0%` raw vs `0.70%` robust margin), dan Anti-Goodhart Analytic Gaussian `E[SLA]` (`expected_sla_analytic`). |
| **03** | [`03_v5.9_di_pull.py`](03_v5.9_di_pull.py) | `v5.9` (commit `3c4ad05`, Graded `#165/#168`) | 5,744 | 244.4 KB | `FA320186D2FF3CF7` | **Memecah Deadlock `DI` & Risiko Wave-1:** 3-Phase Active DI-Compression Pull (`_run_di_unlock_pareto`: Unlock `wI=0` -> Pull -> Knees), Fresh `3.20x` Escape Seed, Wave-1 Stochastic Variance Shield (`_variance_shield_swap`), dan Antithetic QMC Expected Fitness (`_mc_expected_fitness`). |
| **04** | [`04_v5.9b_2pe_partition.py`](04_v5.9b_2pe_partition.py) | `v5.9b` (Graded `#269`) | 6,122 | 267.3 KB | `AB0FF30DFFB1C59E` | **Pemecah Skew 2-PE Eksak:** Direct 2-PE Partition-to-Priority Optimizer (`_optimize_2pe_partition`, `_polish_2pe_partitions`) + Exact Start-Time Interleaving (`_interleave_2pe_queues`) sehingga greedy 2-PE dispatcher mereproduksi partisi core optimal secara identik. |
| **05** | [`05_v6.4c_homotopy_mhsa.py`](05_v6.4c_homotopy_mhsa.py) | `v6.4c` (`3c4ad05 + patch`) | 7,171 | 307.6 KB | `298214E225807949` | **Metaheuristik Homotopy & Exact Drops:** Exact `O(k)` 1-Drop & `O(k^2)` 2-Drop Tardiness (`_exact_1drop_tard_1pe`, `_exact_2drop_tard_1pe`), Deterministic 3-Sweep Homotopy MHSA (`_run_homotopy_mhsa`), dan Cost-Aware ε-Constraint Iso-SLA Compression (`_run_eps_compress_mhsa`). |
| **06** | [`06_v8.0_fastcore_live.py`](06_v8.0_fastcore_live.py) | `v8.0` (Live **#2** Leaderboard `09 Des 2026`) | 8,930 | 366.8 KB | `15D5120637974A9D` | **Integrasi `v7.1` + 3 Lompatan `v8.0`:** (a) 0-FE `A1/R1` self-adaptive Pareto selector (`_estimate_a1_r1_spans`), (b) **0-FE Gauge-Pinned Joint Gauss-Seidel ID** (`joint_gauss_seidel_refine`) + Wave B High-RAM-First, (c) kalibrasi kecepatan single-core `1.7 GHz` gVisor + Selectable-Band 2-Rung ε-Constraint, dan (d) **Core-Decomposed Virtual `1-PE` `FastCoreState` Engine** (`_run_fast_core_sa`). Skor live: **Peringkat #2 (`Nilai=97 | Q=99.5, S=100.0, E=99.1 [#1], K=81.5`)**. |
| **07** | [`07_v8.0_clean.py`](07_v8.0_clean.py) | `v8.0-clean` (identik dengan `../solver.py`) | 7,692 | 322.8 KB | `195E11C1EA9FADDF` | **Safe Behavior-Preserving Refactor (`-1,238` baris, 0 risiko skor turun):** Menghapus duplikasi verbatim (4× loop simulasi VM -> `_vm_sim_raw`, 4× tail 95-baris di `_run_fast_core_sa`, 3× tail 2-VM di `_run_homotopy_mhsa` & `_run_eps_compress_mhsa`, 4× scanner late task -> `_scan_vm_late`, 3× IG loop & ladder Pareto) sambil mempertahankan **100% bit-exact parity** terhadap `06_v8.0_fastcore_live.py`. |

---

## Cerita Singkat per Tahap (Siap untuk Ujian Lisan)

### Tahap 1 — `01_v2.4_foundation.py` (Membangun Digital Twin & Water-Filling)
- **Masalah awal:** Panjang task (`est_length`) punya bias berat & kadang kecepatan VM (`mips`) diganggu noise tersembunyi, sementara evaluator Oracle hanya memberi fitness 4 angka signifikan (`round_sig(f, 4)`). Optimasi buta di atas `est_length` langsung meleset.
- **Solusi:** Dibangun pipa 4 fase: (0) Empirical-Bayes EM deconvolution + HiGHS Water-Filling LP, (1) Canary label-swap VM-MIPS, (2) probe diferensial 1-FE/task + biseksi `O(1)` + Log-Normal MAP shrinkage, (3) optimasi offline cepat di atas Digital Twin inkremental `TwinState` (VND `N1/N2/N3/N4` + Iterated Greedy), (4) direct polish ber-batch.
- **Hasil lokal (`PUBLIC-6`):** `Nilai = 97 | Q=99.3, S=100.0, E=98.6, K=82.3`.

### Tahap 2 — `02_v4.4_pack_swap.py` (Menembus Batas Compliance `K` tanpa Merusak `DI` & `Cost`)
- **Masalah:** Pertukaran 1-vs-1 biasa sering mentok karena menukar 1 task berat dengan 1 task ringan langsung menaikkan `DI` (imbalance) atau `Makespan`. Selain itu, mengejar deadline tipis pada estimasi Twin memicu *Goodhart trap* (di Twin pas deadline, di Oracle asli telat).
- **Solusi:** Ditambahkan **MI-Conserving 1-for-k Pack Swap** (menukar 1 task berat dengan sekumpulan `k=1..14` task longgar berjumlah MI setara sehingga `DI` & `Cost` nyaris tak berubah), **Tardiness-Aware Moore-Hodgson**, **Dual-Track** (`0.0%` raw vs `0.70%` robust margin), dan **Analytic Gaussian `E[SLA]`** saat seleksi akhir.

### Tahap 3 — `03_v5.9_di_pull.py` (Memecah Deadlock `L_inf` `DI` & Melindungi Checkpoint `cp10`)
- **Masalah:** Saat optimasi `K`, VM lambat terjebak deadlock `B_min` (memindah 1 task membuat `DI` naik dulu sebelum turun). Pada budget ketat (`5n`), Wave A baru sempat mem-probe sebagian task sehingga solusi terlalu agresif ke titik estimasi rentan meleset di `cp10`.
- **Solusi:** **3-Phase Active DI-Compression Pull** (buka kunci dengan `wI=0`, tarik kembali dengan `L2 + wI_pull`, lalu poles lutut Pareto di `wS=1.0, 1.55`), ditambah **Wave-1 Stochastic Variance Shield** (memindahkan task unprobed bervariansi tinggi ke VM cepat multi-PE) dan **Antithetic QMC** untuk menjaga `cp10` (`E`).

### Tahap 4 — `04_v5.9b_2pe_partition.py` (Menghilangkan Skew 2-PE Secara Eksak)
- **Masalah:** Pada VM `2-PE`, urutan antrean prioritas tunggal sering menghasilkan beban core-0 dan core-1 yang timpang (*skew*), menaikkan makespan padahal rata-rata beban `B_j` sudah optimal.
- **Solusi:** **Exact 2-PE Partition-to-Priority** mengoptimalkan partisi dua antrean `(Q0, Q1)` secara langsung lalu menyusun ulang prioritas lewat `_interleave_2pe_queues` berdasarkan waktu mulai eksak agar dispatcher greedy 2-PE mereproduksi partisi tersebut 100% identik.

### Tahap 5 — `05_v6.4c_homotopy_mhsa.py` (Homotopy SA + ε-Constraint + Exact 1-Drop/2-Drop)
- **Masalah:** Local search VND mudah berhenti di optimum lokal pada lanskap deadline yang tidak mulus.
- **Solusi:** Ditambahkan **Exact `O(k)` 1-Drop & `O(k^2)` 2-Drop** untuk meminimalkan tardiness 1-PE secara eksak, **3-Sweep Deterministic Homotopy MHSA** (pendinginan berbasis indeks iterasi -> `S = 100.0`), dan **Cost-Aware ε-Constraint Iso-SLA Compression** (menekan `M/C/DI` serendah mungkin dengan batas keras `tot_late <= late_cap`).

### Tahap 6 — `06_v8.0_fastcore_live.py` (Live #2: Joint Gauss-Seidel + `1.7 GHz` gVisor + `FastCoreState`)
- **Masalah:** Pada instance bernoise MIPS (`mips_noisy=True`), error `L_twin` dan `mips_hat` saling mempengaruhi; pada budget ketat, task RAM besar sering belum ter-probe sebelum `cp25`; dan pada CPU single-core `1.7 GHz` gVisor server SOKA, tahapan akhir sempat kehabisan CPU.
- **Solusi (`v7.1 -> v8.0`):**
  1. **0-FE Gauge-Pinned Joint Gauss-Seidel (`joint_gauss_seidel_refine`)** menyempurnakan `(mips_hat, L_twin)` bersama tanpa tambahan FE (`rmseM` turun `~2×`, error Twin turun `6.8×–26×`).
  2. **Wave B High-RAM-First** menjamin 100% task `XLARGE`/`LARGE` teridentifikasi sebelum `cp25`.
  3. **0-FE `A1/R1` Self-Adaptive Pareto Selector (`_estimate_a1_r1_spans`)** menyesuaikan `(alpha_k, max_df)` otomatis sesuai rentang rubrik tiap instance.
  4. **Selectable-Band 2-Rung ε-Constraint** + kalibrasi `1.7 GHz` gVisor (VND 1-pass deterministik, `cap_3b` relatif `+0.20` CPU).
  5. **Core-Decomposed Virtual `1-PE` `FastCoreState` Engine (`_run_fast_core_sa`)** memecah VM multi-PE menjadi virtual 1-PE core berkecepatan tinggi (~50k moves/s) lalu mengekspor lewat start-time interleaving eksak.
- **Hasil Live SOKA Judge (`09 Des 2026 14:23 WIB`):** **Peringkat #2 Gabungan (`Nilai=97 | Q=99.5, S=100.0, E=99.1 [#1 tertinggi], K=81.5`)**.

### Tahap 7 — `07_v8.0_clean.py` / `../solver.py` (Penyederhanaan Aman 0% Risiko Skor Turun)
- **Masalah:** Setelah 8 iterasi pengembangan bertumpuk, `06_v8.0_fastcore_live.py` membengkak menjadi `8,930` baris karena banyak kode evaluasi/move-tail yang terduplikasi 3×–4×.
- **Solusi:** Dilakukan **Safe Behavior-Preserving Refactor** tanpa mengubah satu pun rumus, urutan RNG, atau alur algoritma — memangkas **`1,238` baris (`8,930 -> 7,692` baris)** dengan verifikasi **100% bit-exact parity** (output & jadwal identik bit-per-bit dengan `06_v8.0_fastcore_live.py`) dan kecepatan sama atau lebih cepat.

---

## Cara Melihat Perbedaan Antar-Versi (Untuk Persiapan Ujian Lisan)

```powershell
# Contoh: lihat tepat apa yang berubah dari v5.9 ke v6.4c
git diff --no-index versions/03_v5.9_di_pull.py versions/05_v6.4c_homotopy_mhsa.py --stat

# Contoh: lihat bukti pemangkasan duplikasi v8.0 live -> v8.0 clean
git diff --no-index versions/06_v8.0_fastcore_live.py versions/07_v8.0_clean.py --stat

# Jalankan versi mana pun langsung dengan judge lokal untuk membandingkan skor:
python -u bench.py versions/01_v2.4_foundation.py --quick
python -u bench.py versions/07_v8.0_clean.py --quick
```
