# Cheat Sheet Ujian Lisan SOKA — `DeconvID-WF` (Tim C-8)

> **Inti 1 kalimat:** Daripada menebak jadwal di atas `est_length` yang bias, **DeconvID-WF** menggunakan sebagian kecil FE untuk **mengidentifikasi model fisika asli (Digital Twin)** `(L_twin, mips_hat)`, lalu menjalankan ratusan ribu langkah optimasi offline (`0` FE) dan memverifikasi kandidat elit terbaik ke Oracle asli.
>
> **Hasil Live Leaderboard (`09 Des 2026`):** **Peringkat #2 Gabungan** (`Nilai = 97 | Q = 99.5, S = 100.0, E = 99.1 [#1 tertinggi], K = 81.5`).

---

## 1. Alur Besar 4 Fase (Hafal Ini Dulu!)

```
[Phase 0: 3 FE]  EB-EM Deconvolution (koreksi bias est_length) + Water-Filling LP (HiGHS)
       │         -> 3 jadwal awal (EB-Mean, EB-RiskSLA, EB-CostSafe)
       ▼
[Phase 1: 6-8 FE] Canary label-swap VM sejenis (deteksi noise MIPS, 0% false positive)
       │          -> bila noisy (>= 2%), probe semua VM + jembatan antar-tier
       ▼
[Phase 2: 1 FE/task] Differential Length ID (VOI tertinggi dulu, 1-task-per-source bebas interferensi)
       │             -> Biseksi O(1) + MAP Log-Normal + 0-FE Joint Gauss-Seidel (L <-> mips)
       │             -> Budget ketat: Wave A sebelum cp10, Wave B (High-RAM-First) sebelum cp25
       ▼
[Phase 3: 0 FE]  Optimasi Offline di atas Digital Twin O(1) (TwinState)
       │         -> 6 seed WF -> VND (N1/N2/N3/N2_SLA) -> Exact 1/2-Drop & 2-PE Partition
       │         -> MI-Conserving 1-for-k Pack Swap -> Active DI-Pull -> Iterated Greedy
       ▼
[Phase 4: Sisa FE] Step 4A (micro-probe bila residual > 0.008)
                 -> Step 4A-bis (0 FE): 3-Sweep Homotopy MHSA + 2-Rung ε-Constraint Iso-SLA
                    + Virtual 1-PE FastCoreState SA (khusus multi-PE) -> verifikasi <= 24 elit
                 -> Step 4B: Direct Oracle Polish ber-batch (32/64 unik, blake2b)
                 -> Final (0 FE): select_final_pareto adaptif (A1/R1 + Analytic Gaussian E[SLA])
```

---

## 2. Peta 11 Modul Kecil di `src/` (Baca per Bab, Bukan 7.692 Baris Sekaligus!)

> Semua file di `src/` digabung otomatis oleh `python build_solver.py` menjadi 1 file `solver.py` yang **100% identik byte-per-byte** (`sha256: 195E11C1EA9FADDF`).

| Urutan Baca | Modul `src/` | Baris | Fungsi Utama & Perannya |
|---|---|---:|---|
| 1 | [`src/00_header_and_kernel.py`](src/00_header_and_kernel.py) | 84 | Guard 1-thread BLAS/OMP (syarat gVisor `--cpus 1`) & kernel kuantil `20×26` (`COND_QUANTILES`). |
| 2 | [`src/01_context_and_oracle.py`](src/01_context_and_oracle.py) | 539 | `TimeGuard` (`0.74/0.80`), `ProblemContext`, `sol_key` (`blake2b`), `expected_sla_analytic`, `_estimate_a1_r1_spans`, `OracleTracker.select_final_pareto`. |
| 3 | [`src/02_phase0_deconv_and_lp.py`](src/02_phase0_deconv_and_lp.py) | 291 | `EmpiricalBayesDeconv` (EM 24 iterasi) & `solve_waterfilling_lp` (HiGHS Dinkelbach LP -> `B_target[j]`). |
| 4 | [`src/03_digital_twin.py`](src/03_digital_twin.py) | 648 | `fast_eval_full` (replika eksak Oracle `<= 1.27e-14`), `TwinModel`, `TwinState` (delta `O(1)` 2-VM top-3 `C/B`). |
| 5 | [`src/04_phase1_mips_id.py`](src/04_phase1_mips_id.py) | 592 | `_vm_sim_raw`, `_invert_vm_mips_bisect`, `run_phase1_mips_id` (Canary label-swap + multi-band bridge). |
| 6 | [`src/05_phase2_length_id.py`](src/05_phase2_length_id.py) | 623 | `DifferentialLengthID` (VOI queue, Wave A & Wave B `high_ram_first`, biseksi `O(1)`, `joint_gauss_seidel_refine`). |
| 7 | [`src/06_phase3a_priority_and_seeds.py`](src/06_phase3a_priority_and_seeds.py) | 985 | `_scan_vm_late`, Moore-Hodgson (1-PE/2-PE/Tardiness), Exact `1-Drop`/`2-Drop`, `2-PE Partition`, `build_wf_seeds`. |
| 8 | [`src/07_phase3b_vnd_pack_and_pull.py`](src/07_phase3b_vnd_pack_and_pull.py) | 1,147 | `vnd_polish` (`N1/N2/N3/N2_SLA`), `_ig_ruin_recreate`, `_variance_shield_swap`, `exact_pack_swap_sla`, `_run_di_unlock_pareto`. |
| 9 | [`src/08_phase3c_mhsa_and_eps.py`](src/08_phase3c_mhsa_and_eps.py) | 821 | `_run_homotopy_mhsa` (3-sweep deterministik) & `_run_eps_compress_mhsa` (Iso-SLA compression). |
| 10 | [`src/09_phase3d_fastcore_and_driver.py`](src/09_phase3d_fastcore_and_driver.py) | 1,149 | `FastCoreState` (dekomposisi virtual `1-PE`), `_run_fast_core_sa`, `run_phase3_twin_opt`. |
| 11 | [`src/10_phase4_and_main.py`](src/10_phase4_and_main.py) | 813 | `_gen_direct_candidates`, `run_phase4_direct_polish`, dan entry point `solve()`. |

> **Tips kilat sebelum ujian lisan:** Cukup baca dulu **[`src/10_phase4_and_main.py`](src/10_phase4_and_main.py)** mulai fungsi `solve()` (200 baris terakhir) — itu adalah "daftar isi" yang memanggil seluruh fase 0 sampai 4 secara berurutan!

---

## 3. 10 Pertanyaan Dosen Paling Sering Keluar & Jawaban Siap Pakai

1. **Kenapa perlu Phase 0 Empirical-Bayes EM, tidak langsung pakai `est_length`?**
   Karena di soal ini `est_length` punya error sistematis/asimetris (over/under-estimate tergantung rank panjang task, terlihat dari `calibration.json`). EB-EM mengoreksi prior `(L_eb, sd_log)` dalam `< 60 ms` di **0 FE** (otomatis dilewati kalau `info_mode == "exact"`).
2. **Kenapa Phase 1 Canary memakai *VM label-swap* identik?**
   Dua VM sejenis (`pes, mips, rate, ram` sama) diberi jadwal yang 100% isomorfis (hanya bertukar label VM). Jika `mips` tidak bernoise, `F_obs` kedua probe pasti **identik persis** -> **0% false positive** (tidak boros FE saat `mips` bersih), namun langsung mendeteksi jika ada noise `>= 2%`.
3. **Kenapa Phase 2 memakai 1-task-per-source dan ballast di VM probe `jp`?**
   Membuat `jp` menjadi bottleneck tunggal (`C_jp > max_other_C`) sehingga memindahkan 1 task `t` dari `js -> jp` mengubah makespan `F_probe - F_base` secara monoton terhadap `L_true[t]`. Dengan `b` task di `b` source VM berbeda dalam 1 batch IPC, interferensi antar-task = 0 dan biayanya hanya **~1 FE per task** dengan inversi biseksi `O(1)`.
4. **Apa fungsi 0-FE Gauge-Pinned Joint Gauss-Seidel (`joint_gauss_seidel_refine`)?**
   Saat `mips` bernoise, estimasi `mips_hat` awal masih memakai `L_eb` yang kasar, sehingga `L_twin` dan `mips_hat` sedikit saling mengotori. Dengan menyimpan rekaman probe Phase 1 & Phase 2, kita menyempurnakan `mips_hat -> L_twin -> mips_hat` berulang secara offline (**0 FE tambahan**) sambil mengunci rata-rata geometris (`gm = 1.0`) dan memakai prior asli (`is_reinv=True`) agar tidak terjadi *double-counting*.
5. **Kenapa di budget ketat (`5n`) dibagi Wave A & Wave B (`high_ram_first=True`)?**
   Metrik Efisiensi **`E`** menilai skor di checkpoint `10%`, `25%`, dan `50%` budget. Wave A cepat mengidentifikasi task ringan/1-PE untuk mengunci `cp10`, lalu Wave B memprioritaskan task RAM tinggi (`XLARGE`/`LARGE`, yang pilihan VM-nya paling sempit) sebelum `cp25`.
6. **Bagaimana kalian menangani constraint RAM, `cost_max`, dan `deadline_s`?**
   - **RAM:** Ditegakkan keras (`elig_mat[i, j]`) di setiap seed, probe, VND, Pack Swap, MHSA, dan `FastCoreState` (`elig_core_mat`) — mustahil menghasilkan jadwal tidak layak RAM.
   - **`cost_max` & `deadline_s`:** Masuk sejak relaksasi awal HiGHS LP (`cost_safety = 0.992–0.996`), bobot biaya saat deep unlock, bias `expensive -> cheap` di ε-Constraint, dan penalti eksak di objektif.
7. **Apa bedanya `TwinState` dengan `FastCoreState`?**
   `TwinState` mensimulasikan setiap VM sebagaimana aslinya (termasuk dispatcher greedy 2-PE/k-PE) dengan delta `O(1)` berbasis cache top-3 `C/B`. `FastCoreState` memecah VM multi-PE (misal `2-PE`) menjadi **2 virtual core `1-PE`** sehingga SA bisa berjalan ~50k moves/detik dan memakai Moore-Hodgson 1-PE eksak di setiap core, lalu diekspor kembali ke prioritas asli lewat *start-time interleaving* eksak (`to_solution()`).
8. **Kenapa ada margin deadline `0.70%` dan Analytic Gaussian `E[SLA]`?**
   Untuk mencegah *Goodhart trap* (overfitting ke error kuantisasi 4 angka signifikan `round_sig-4` di Twin). Jadwal yang "pas-pasan" di Twin punya peluang ~50% telat di Oracle asli; margin `0.70%` + `E[SLA]` analitik memilih jadwal yang tetap lolos deadline pada panjang task asli.
9. **Kenapa konsistensi **`S = 100.0`** di semua instance padahal ada Simulated Annealing?**
   Semua SA (`_run_homotopy_mhsa`, `_run_eps_compress_mhsa`, `_run_fast_core_sa`) dan IG memakai **PRNG deterministik tetap** + pendinginan berbasis **indeks iterasi** (`it / max_iters`, bukan jam dinding), dan `select_final_pareto` menambatkan trade-off ke `best_f_det` (kandidat deterministik), sehingga variansi antar-seed mendekati 0.
10. **Kenapa kode akhir dibagi di `src/` & `versions/` sementara yang di-upload `solver.py`?**
    `versions/` mencatat evolusi lengkap dari `v2.4` sampai `v8.0-clean` (setiap fitur lahir dari bottleneck forensik nyata). `src/` memecah versi final menjadi 11 modul kecil agar mudah dibaca & dirawat, dan `build_solver.py` menggabungkannya kembali secara otomatis menjadi 1 file `solver.py` (< 1 MB) sesuai syarat SOKA Judge dengan hash SHA-256 identik.
