# SOKA Hybrid Task Scheduling 2026 — Team C-8 (`DeconvID-WF`)

Workspace pengembangan Final Project (FP) **Strategi Optimasi Komputasi Awan (SOKA)** — Hybrid Task Scheduling 2026.

## Struktur Repository

| Path | Fungsi |
|---|---|
| `solver.py` | Solver utama **DeconvID-WF v8.0-clean** (single-file `.py`, `322.8 KB`, `7.692` baris, `sha256: 195E11C1EA9FADDF`, bit-exact parity dengan `v8.0` live `#2`, siap upload ke SOKA Judge) |
| `src/` | Pemecahan modular `solver.py` menjadi 11 file kecil per-fase (`00_header_and_kernel.py` .. `10_phase4_and_main.py`, `84–1.149` baris/file) |
| `build_solver.py` | Skrip penggabung & verifier byte-identik `src/*.py -> solver.py` (`python build_solver.py --check`) |
| `versions/` | Arsip kronologis evolusi solver dari `v2.4` hingga `v8.0-clean` (`01_v2.4_foundation.py` .. `07_v8.0_clean.py` + `versions/README.md`) untuk pembelajaran & ujian lisan |
| `ORAL_EXAM_CHEATSHEET.md` | Ringkasan 1 halaman alur 4 fase, urutan baca modul `src/`, dan 10 Q&A ujian lisan |
| `bench.py` | Harness benchmark 3-seed lokal memakai `soka.harness.run_solver` resmi (`PUBLIC-6` + `STRESS-6`) |
| `stress_instances/` | 6 synthetic hidden-like stress instances (`n=1000..1200/m=64`, tight `cost_max`, global `deadline_s`, 4-tier RAM, `±15%` MIPS noise, `deadline=None`) |
| `research/analysis_physics.py` | Skrip analisis fisika instance (Empirical-Bayes deconvolution, quantization sensitivity, system-ID bounds) |
| `soka-kit/soka-kit/` | Kit evaluasi resmi SOKA (`soka_sdk.py`, `judge.py`, `calibration.json`, 6 public instances, dan contoh baseline) |
| `STRATEGY_CARD_AND_ORAL_GUIDE.md` | Isian Strategy Card siap tempel + peta baris kode `solver.py` (`L1–L7692`) dan panduan ujian lisan |

## Quickstart untuk Rekan Tim

### 1. Kebutuhan Environment
- Python **3.12+** (menyamai runtime SOKA Judge)
- Dependensi: `numpy`, `scipy` (hanya stdlib + `numpy` + `scipy` + `soka_sdk` yang boleh di-import di `solver.py`)

```bash
pip install numpy scipy
```

### 2. Menjalankan Benchmark Lokal

```bash
# Uji cepat 1-seed pada 6 public instance (~2 menit)
python -u bench.py solver.py --quick

# Benchmark resmi 3-seed pada 6 public instance (single-core akurat seperti gVisor --cpus 1)
python -u bench.py solver.py --workers 1

# Benchmark 3-seed pada 6 hidden-like stress instance
python -u bench.py solver.py --stress --workers 2

# Jalankan seluruh 36 run (PUBLIC-6 + STRESS-6) & simpan laporan JSON
python -u bench.py solver.py --all --workers 2 --json bench_report.json

# Uji single instance dengan judge resmi soka-kit
python soka-kit/soka-kit/judge.py run solver.py --instance soka-kit/soka-kit/instances/P-S-N.json --seed 1
```

### 3. Ringkasan Baseline Terverifikasi (`v8.0-clean`, `sha256: 195E11C1EA9FADDF`, clock `1.7 GHz` setara gVisor)

| Suite | Nilai | `Q` | `S` | `E` | `K` | Status |
|---|---:|---:|---:|---:|---:|---|
| `PUBLIC-6` (18 run, `--workers 1`, `1.7 GHz`) | **97 (A)** | **99.6** | **100.0** | **98.9** | **82.9** | `18/18 OK`, `S = 100.0` di 6/6 instance (`P-S-T=97.8`, `P-R-N=97.7`, `P-G-N=97.6 [Q=99.7]`, `P-G-T=97.2`, `P-R-T=96.2 [Q=100.0, F=1.3985]`, `P-S-N=95.6`) |
| `STRESS-6` (18 run, `--workers 2`, `1.7 GHz`) | **100 (A)** | **100.0** | **100.0** | **99.9** | **100.0** | `18/18 OK` (`S-G3-CAP=100.0 [F=1.6092]`, `S-R3-RAM=100.0 [F=1.2655, Pen=0]`, `S-S3-BIG=100.0 [F=1.9043]`, `S-TIGHT-DL=99.9 [F=0.9995, Pen=0, cp10=1.1799]`, `S-S2-NOISE=100.0 [F=1.4332, SLA=0.0682]`, `S-NO-DL=100.0 [F=1.8772]`) |
| `0.58×` gVisor CPU Sim (`~0.98 GHz` efektif) | **OK** (`96.941`) | **99.48** | **100.0** | **98.79** | **82.91** | `8/8 OK`, `0` TLE (`P-G-T=97.67 [K=91.31]`, `P-G-N=97.56 [K=87.03]`, `S-R3-RAM=100.00 [FE=1209]`, `S-S3-BIG=100.00 [F=1.9052, FE=1295]`) |

## Arsitektur Singkat `solver.py` (`7.692` baris)

1. **Kernel, 0-FE `A1/R1`, Anti-Goodhart `E[SLA]` & Pelacak Oracle (`L1–L624`):** Guard 1-thread BLAS/OMP, `TimeGuard` (`0.74/0.80`), `canonicalize_prio` fast-path bitmask `O(n)`, `sol_key` pure-C `array("i"/"f")` + blake2b, `_estimate_a1_r1_spans` (rekonstruksi 0-FE `A1/R1`), `_build_robust_dl_margin` (`0.70%` + `sd_log`), `expected_sla_analytic`, dan `OracleTracker.select_final_pareto` adaptif (`alpha_k in [0.15, 0.28]`, `max_df in [0.0026, 0.0054]`, bertambat `best_f_det`, `S = 100.0`).
2. **Phase 0 (`L625–L733`):** Empirical-Bayes EM deconvolution pada kernel kuantil 20×26 (`calibration.json`) + anchor Phase 0 dengan 6-mode `build_wf_seeds` dan `allow_anchor_pin = ctx.is_exact` (bypass otomatis bila `info_mode == "exact"`).
3. **Phase 1 (`L1564–L2155`):** Helper simulasi VM terpadu `_vm_sim_raw` (`L1710`) + Symmetry-exact VM-MIPS Canary (6–8 FE, 0% FP) + bridged multi-band system-ID bila terdeteksi noise kecepatan VM, merekam `out_recs` untuk penyempurnaan gabungan Phase 2.
4. **Phase 2 (`L2156–L2778`):** Interference-free differential task-length ID berperingkat VOI (1-task-per-source, 1 sub-batch per IPC, `O(1)` 24-step bisection + Log-Normal MAP shrinkage), **Wave B `high_ram_first=True`** (`wb_frac=0.244`, `wb_pad=14`) dengan `min_snr` adaptif, **0-FE Gauge-Pinned Joint Gauss-Seidel Refinement** (`joint_gauss_seidel_refine`, aktif khusus saat `mips_noisy == True` dengan `gm=1.0` & `is_reinv=True`), serta kalibrasi skala 0-FE berguard `sign_clash`.
5. **Phase 3 & Section 7B (`L2779–L6880`):** Water-Filling LP (`scipy.optimize.linprog` HiGHS dengan `cost_safety` & `deadline_safety`) + incremental `O(1)` `TwinState` VND (`N1/N2/N3/N2_SLA`), Tail-Anchor Tardiness-Aware Moore-Hodgson, Exact `O(k)` 1-Drop / `O(k^2)` 2-Drop, Exact 2-PE Partition-to-Priority Optimizer, Speed-Tardiness Swap, MI-Conserving 1-for-k Pack Swap, Active DI-Compression Pull, Homotopy MHSA & ε-Constraint, dan **Virtual `1-PE` `FastCoreState` (`_run_fast_core_sa`)** untuk dekomposisi VM multi-PE dengan start-time interleaving eksak.
6. **Phase 4 (`L6881–L7692`):** Residual micro-probe (Step 4A) + **Step 4A-bis terkalibrasi gVisor (`1.7 GHz`)**: `cap_3b` relatif (`+0.20` CPU), VND 1-pass deterministik, 3-sweep Homotopy MHSA (`mhsa_cap=0.875`, `it_4` sesuai `cpu_limit_s`), **2-Rung Selectable-Band ε-Constraint Iso-SLA Compression (`dF <= 0.0052`)**, **Additive `FastCoreState` multi-PE polish** (sebelum Sweep 3 & `ep_f`), Exact Drops & 2-PE Polish + batched quantization-clearing direct polish terjamin (Step 4B `0.875..0.95`) + `select_final_pareto` adaptif.

## Batasan Wajib Saat Mengembangkan `solver.py`

- **Single `.py` file** (`< 1 MB`), **0 print ke `stdout`** (semua log hanya ke `sys.stderr`), **0 disk I/O** (`--read-only`).
- **gVisor sandbox:** `--cpus 1`, `--memory 512m/1024m`, `--pids-limit 128` — pertahankan guard 1-thread `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` sebelum `import numpy/scipy`.
- **Hemat kuota Graded (10/hari):** selalu jalankan `python -u bench.py solver.py --all` secara lokal lalu 1× **Test run gratis** di SOKA Judge sebelum mengirim **Graded run**.
- **Aturan Top 10:** pertahankan nama algoritma milik Tim C-8 (`DeconvID-WF (...)`) saat mengirim peningkatan dari basis ini, dan jaga repository ini tetap **Private**.
