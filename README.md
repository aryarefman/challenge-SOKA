# SOKA Hybrid Task Scheduling 2026 — Team C-8 (`DeconvID-WF`)

Workspace pengembangan Final Project (FP) **Strategi Optimasi Komputasi Awan (SOKA)** — Hybrid Task Scheduling 2026.

## Struktur Repository

| Path | Fungsi |
|---|---|
| `solver.py` | Solver utama **DeconvID-WF v5.9** (single-file `.py`, `244.4 KB`, `5.744` baris, `sha256: fa320186d2ff`, siap upload ke SOKA Judge) |
| `bench.py` | Harness benchmark 3-seed lokal memakai `soka.harness.run_solver` resmi (`PUBLIC-6` + `STRESS-6`) |
| `stress_instances/` | 6 synthetic hidden-like stress instances (`n=1000/m=64`, tight `cost_max`, global `deadline_s`, 4-tier RAM, `±15%` MIPS noise, `deadline=None`) |
| `research/analysis_physics.py` | Skrip analisis fisika instance (Empirical-Bayes deconvolution, quantization sensitivity, system-ID bounds) |
| `soka-kit/soka-kit/` | Kit evaluasi resmi SOKA (`soka_sdk.py`, `judge.py`, `calibration.json`, 6 public instances, dan contoh baseline) |
| `STRATEGY_CARD_AND_ORAL_GUIDE.md` | Isian Strategy Card siap tempel + peta baris kode `solver.py` (`L1–L5744`) dan panduan ujian lisan |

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

### 3. Ringkasan Baseline Terverifikasi (`v5.9`, `sha256 fa320186d2ff`)

| Suite | Nilai | `Q` | `S` | `E` | `K` | Status |
|---|---:|---:|---:|---:|---:|---|
| `PUBLIC-6` (18 run, `--workers 1`) | **97 (A)** (`97.04`) | **99.5** | **100.0** | **98.8** | **83.5** | `18/18 OK`, `401.6s` (`P-R-N=98.1 [Q=100, E=99.9]`, `P-S-T=97.7 [E=99.3]`, `P-G-N=97.6 [K=88.8]`, `P-G-T=97.1 [7.9s]`, `P-R-T Q=100.0`) |
| `STRESS-6` (18 run, `--workers 2`) | **100 (A)** | **100.0** | **100.0** | **99.7** | **100.0** | `18/18 OK`, `303.4s` (`S-R3-RAM F=1.2861 [27.8s]`, `S-G3-CAP F=1.6460 [Pen=0, 10024 FE]`, `S-S3-BIG 10117 FE`, `S-TIGHT-DL F=1.0042`) |

## Arsitektur Singkat `solver.py`

1. **Kernel, Fast Dedup, Anti-Goodhart `E[SLA]` & Pelacak Oracle (`L1–L585`):** Guard 1-thread BLAS/OMP, `canonicalize_prio` fast-path bitmask `O(n)`, `sol_key` pure-C `array("i"/"f")` + blake2b, `_build_robust_dl_margin` (`0.70%` + `sd_log`), `expected_sla_analytic` (Gaussian per-PE `Phi((fin-dl)/sigma_fin)`), dan `OracleTracker.select_final_pareto` bertambat `best_f_det` (`alpha_k=0.24, max_df=0.0048`, `S = 100.0`).
2. **Phase 0 (`L586–L694`):** Empirical-Bayes EM deconvolution pada kernel kuantil 20×26 (`calibration.json`) + anchor Phase 0 (bypass otomatis bila `info_mode == "exact"`).
3. **Phase 1 (`L1520–L2191`):** Symmetry-exact VM-MIPS Canary (6–8 FE, 0% FP) + bridged multi-band system-ID bila terdeteksi noise kecepatan VM.
4. **Phase 2 (`L2192–L2890`):** Interference-free differential task-length ID berperingkat VOI (`O(1)` 24-step bisection + Log-Normal MAP shrinkage) + Wave B adaptif ukuran (`0.25` untuk `n <= 400`, `0.22` untuk `n > 400`) + kalibrasi skala 0-FE terhadap anchor Phase 0.
5. **Phase 3 (`L2891–L5105`):** Water-Filling LP (`scipy.optimize.linprog` HiGHS) + incremental `O(1)` `TwinState` VND (cache `vms_by_B/C`, `elig_sets`, selektif `build_wf_seeds`, fast-path `O(k)` zero-late pada Moore-Hodgson, Tail-Anchor Tardiness-Aware MH) + **Generalized Speed-Tardiness Swap (`k-for-1`)** + **MI-Conserving 1-for-k Pack Swap (`k=1..14`)** + **Wave-1 Risk-Shield QMC (`u_share >= 0.09`)** + **3-Phase Active DI-Compression Pull** (`wI=0` Unlock -> `wI=2.2, wS=2.5, L2-decay` Active Pull -> 2-Point Pareto-Knee Polish) + Fresh `3.20×` Escape Seed.
6. **Phase 4 (`L5106–L5744`):** Residual micro-probe (Step 4A) + deterministic Pull-Knee hanya bila Step 4A mengkalibrasi ulang Twin (`model_recalibrated=True`) + batched quantization-clearing direct polish (Step 4B) + `select_final_pareto`.

## Batasan Wajib Saat Mengembangkan `solver.py`

- **Single `.py` file** (`< 1 MB`), **0 print ke `stdout`** (semua log hanya ke `sys.stderr`), **0 disk I/O** (`--read-only`).
- **gVisor sandbox:** `--cpus 1`, `--memory 512m/1024m`, `--pids-limit 128` — pertahankan guard 1-thread `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` sebelum `import numpy/scipy`.
- **Hemat kuota Graded (10/hari):** selalu jalankan `python -u bench.py solver.py --all` secara lokal lalu 1× **Test run gratis** di SOKA Judge sebelum mengirim **Graded run**.
- **Aturan Top 10:** pertahankan nama algoritma milik Tim C-8 (`DeconvID-WF (...)`) saat mengirim peningkatan dari basis ini, dan jaga repository ini tetap **Private**.
