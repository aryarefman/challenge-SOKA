# SOKA Hybrid Task Scheduling 2026 — Team C-8 (`DeconvID-WF`)

Workspace pengembangan Final Project (FP) **Strategi Optimasi Komputasi Awan (SOKA)** — Hybrid Task Scheduling 2026.

## Struktur Repository

| Path | Fungsi |
|---|---|
| `solver.py` | Solver utama **DeconvID-WF v2.4** (single-file `.py`, `185.6 KB`, siap upload ke SOKA Judge) |
| `bench.py` | Harness benchmark 3-seed lokal memakai `soka.harness.run_solver` resmi (`PUBLIC-6` + `STRESS-6`) |
| `stress_instances/` | 6 synthetic hidden-like stress instances (`n=1000/m=64`, tight `cost_max`, global `deadline_s`, 4-tier RAM, `±15%` MIPS noise, `deadline=None`) |
| `research/analysis_physics.py` | Skrip analisis fisika instance (Empirical-Bayes deconvolution, quantization sensitivity, system-ID bounds) |
| `soka-kit/soka-kit/` | Kit evaluasi resmi SOKA (`soka_sdk.py`, `judge.py`, `calibration.json`, 6 public instances, dan contoh baseline) |
| `STRATEGY_CARD_AND_ORAL_GUIDE.md` | Isian Strategy Card siap tempel + peta baris kode `solver.py` (`L1–L4393`) dan panduan ujian lisan |

## Quickstart untuk Rekan Tim

### 1. Kebutuhan Environment
- Python **3.12+** (menyamai runtime SOKA Judge)
- Dependensi: `numpy`, `scipy` (hanya stdlib + `numpy` + `scipy` + `soka_sdk` yang boleh di-import di `solver.py`)

```bash
pip install numpy scipy
```

### 2. Menjalankan Benchmark Lokal

```bash
# Uji cepat 1-seed pada 6 public instance (~2-3 menit)
python -u bench.py solver.py --quick

# Benchmark resmi 3-seed pada 6 public instance (single-core akurat seperti gVisor --cpus 1)
python -u bench.py solver.py --workers 1

# Benchmark 3-seed pada 6 hidden-like stress instance
python -u bench.py solver.py --stress --workers 2

# Jalankan seluruh 36 run (PUBLIC-6 + STRESS-6) & simpan laporan JSON
python -u bench.py solver.py --all --workers 2 --json bench_report.json

# Uji single instance dengan judge resmi soka-kit
python soka-kit/soka-kit/judge.py solver.py --instance soka-kit/soka-kit/instances/P-S-N.json --seed 1
```

### 3. Ringkasan Baseline Terverifikasi (`v2.4`)

| Suite | Nilai | `Q` | `S` | `E` | `K` | Status |
|---|---:|---:|---:|---:|---:|---|
| `PUBLIC-6` (18 run, `--workers 1`) | **97 (A)** | **99.3** | **100.0** | **98.6** | **82.3** | `18/18 OK` (`P-R-N=98.0`, `P-G-N=97.4`, `P-R-T Q=100.0`) |
| `STRESS-6` (18 run, `--workers 2`) | **100 (A)** | **100.0** | **100.0** | **100.0** | **100.0** | `18/18 OK` (semua 6/6 sempurna `100.0`) |

## Arsitektur Singkat `solver.py`

1. **Phase 0 (`L402–L510`):** Empirical-Bayes EM deconvolution pada kernel kuantil 20×26 (`calibration.json`) + anchor Phase 0 (bypass otomatis bila `info_mode == "exact"`).
2. **Phase 1 (`L1308–L1979`):** Symmetry-exact VM-MIPS Canary (6–8 FE, 0% FP) + bridged multi-band system-ID bila terdeteksi noise kecepatan VM.
3. **Phase 2 (`L1980–L2678`):** Interference-free differential task-length ID berperingkat VOI (`O(1)` 24-step bisection + Log-Normal MAP shrinkage) + kalibrasi skala 0-FE terhadap anchor Phase 0.
4. **Phase 3 (`L2679–L3843`):** Water-Filling LP (`scipy.optimize.linprog` HiGHS) + incremental `O(1)` `TwinState` VND (`N1`, `N2_SLA` 1-for-1 & 1-for-2, `N2`, `N3` 1-for-2 harmonic, `N4` Moore-Hodgson / multi-PE skew-breaker) + 4-mode Iterated Greedy + Dual-Basin K-Booster & `L2`-decay re-centering.
5. **Phase 4 (`L3844–L4393`):** Residual micro-probe (Step 4A) + batched quantization-clearing direct polish (Step 4B) + Oracle-verified `0.60*Q + 0.15*K` deterministic Pareto selector (`select_final_pareto`).

## Batasan Wajib Saat Mengembangkan `solver.py`

- **Single `.py` file** (`< 1 MB`), **0 print ke `stdout`** (semua log hanya ke `sys.stderr`), **0 disk I/O** (`--read-only`).
- **gVisor sandbox:** `--cpus 1`, `--memory 512m/1024m`, `--pids-limit 128` — pertahankan guard 1-thread `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` sebelum `import numpy/scipy`.
- **Hemat kuota Graded (10/hari):** selalu jalankan `python bench.py solver.py --all` secara lokal lalu 1× **Test run gratis** di SOKA Judge sebelum mengirim **Graded run**.
- **Aturan Top 10:** pertahankan nama algoritma milik Tim C-8 (`DeconvID-WF (...)`) saat mengirim peningkatan dari basis ini, dan jaga repository ini tetap **Private**.
