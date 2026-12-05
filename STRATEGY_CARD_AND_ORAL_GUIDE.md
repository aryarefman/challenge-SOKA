# Strategy Card & Panduan Ujian Lisan — `DeconvID-WF` (Tim C-8)

Dokumen ini berisi:
1. **Isian Strategy Card singkat siap tempel** untuk **Graded Run #5 (`v5.9`)** di `https://soka.it-its.id/c/hybrid-2026/submit` (jujur, transparan, sesuai Kebijakan AI SOKA).
2. **Panduan Ringkas Ujian Lisan** (peta baris kode `solver.py` `L1–L5744`, `sha256 fa320186d2ff`, alur FE per fase, hasil 36-run 3-seed + simulasi CPU 0.58× gVisor, serta prediksi pertanyaan dosen).

---

## 1. Isian Strategy Card Siap Tempel (Graded Run #5 — `v5.9`)

- **File:** `c:\Users\arya4\challenge-SOKA\solver.py` (`244.4 KB` / `250.263 bytes`, `5.744` baris, `sha256: fa320186d2ff`)
- **Nama algoritma (pertahankan persis sama karena milik Tim C-8 sejak `#87`):** `DeconvID-WF (Empirical-Bayes Deconvolution + Differential Digital-Twin ID + Water-Filling Iterated Greedy)`
- **Kategori:** `Hybrid`
- **Dropdown AI:** `Memakai AI untuk menghasilkan sebagian kode`

### Ide utama algoritma
> Kami merancang **DeconvID-WF**, algoritma hibrid 4-fase yang menggabungkan identifikasi Digital Twin online dengan Water-Filling LP dan Iterated Greedy inkremental:
> 1. **Phase 0 (0 FE):** Empirical-Bayes EM deconvolution pada kernel kuantil 20×26 (`calibration.json`) untuk mengoreksi bias sistematis `est_length` menjadi `(L_eb, sd_log)` tanpa hardcoding instance (otomatis dilewati bila `info_mode == "exact"`).
> 2. **Phase 1:** Canary label-swap identik (6–8 FE, 0% FP) untuk mendeteksi noise kecepatan VM; bila terdeteksi (`>= 2%`), seluruh VM diidentifikasi via probe multi-band + biseksi monoton `O(k)`.
> 3. **Phase 2:** Differential task-length ID berperingkat VOI (`L_eb * sd_log`) pada posisi akhir VM 1-PE -> inversi biseksi eksak `O(1)` + MAP shrinkage Log-Normal + kalibrasi skala 0-FE terhadap anchor Phase 0.
> 4. **Phase 3 & 4:** Relaksasi kontinu HiGHS LP menghasilkan target beban `B_target[j]`, lalu optimasi offline inkremental `O(1)` (dipercepat dengan cache `vms_by_B/C`, `elig_sets`, `array("i"/"f")` pada `sol_key`, bitmask `O(n)` pada `canonicalize_prio`, selektif `build_wf_seeds`, dan fast-path `O(k)` zero-late pada Moore-Hodgson) menjalankan VND (`N1/N2/N3/N2_SLA`), Tail-Anchor Tardiness-Aware Moore-Hodgson, MI-Conserving 1-for-k Pack Swap (`k=1..14`), Generalized Speed-Tardiness Swap, dan **3-Phase Active DI-Compression Pull** (`wI=0` Unlock -> `wI=2.2, wS=2.5, L2-decay` Active Pull -> 2-point Pareto-Knee Polish @ margin anti-Goodhart `0.70%`) + Fresh `3.20×` Escape Seed. Pada Wave 1 ketat dengan beban tak ter-probe `>= 9%` dipakai Wave-1 Risk-Shield (`L_cons` + ranking QMC 8 sampel antitetis). Di akhir run, `select_final_pareto` bertambat `best_f_det` memilih jadwal deterministik terbaik untuk `0.60*Q + 0.15*K` memakai Analytic Gaussian `E[SLA]` (`alpha_k = 0.24`, `max_df <= 0.0048`) sehingga `S = 100.0` tanpa *over-trade* `Q`.

### Bagaimana kalian memakai evaluation budget dan surrogate?
> Kami memakai surrogate lokal eksak (`fast_eval_full` & `TwinState` inkremental 2-VM, galat `<= 1.27e-14` terhadap Oracle) berisi parameter teridentifikasi `(L_twin, mips_hat)`, sehingga puluhan ribu evaluasi kandidat berjalan di 0 FE dan evaluator asli difokuskan pada identifikasi fisik & verifikasi elit:
> - **FE 1–3 (Phase 0):** 1 batch berisi 3 solusi Zero-FE (`EB-Mean`, `EB-RiskSLA`, `EB-CostSafe`); solusi pertama menjadi anchor kalibrasi 0-FE.
> - **FE 4–11 (Phase 1):** 1 batch Canary 6–8 FE (plus 1 batch identifikasi VM hanya bila terdeteksi noise MIPS).
> - **Phase 2 & 3 (pacing checkpoint 10% & 25%):**
>   - *Budget normal (`20n`):* Wave A mengidentifikasi seluruh task ber-SNR jelas (`<= 1.12n` FE) sebelum `cp10 - 14`, lalu mengirim `pure_elites` (interleave robust `0.70%` + raw `0%` + `Pull->Exact 1.0`) sebelum 10% untuk mengunci Efficiency `E`, disusul `pareto_elites` (`<= 16` FE). `cap_3a = 0.78` dengan `k_reserve = 0.28` menjaga kualitas Phase 3 sekaligus menyisakan penuh `17%` CPU untuk Phase 4B.
>   - *Budget ketat (`5n`):* Wave A (`<= cp10 - 14`) -> `pure_elites` (+ Wave-1 Risk-Shield QMC bila `u_share >= 9%`) sebelum 10%; lalu Wave B adaptif ukuran (`0.25*budget` untuk `n <= 400`, `0.22*budget` untuk `n > 400`) sebelum Phase 3B (`cap_3b = 0.82 / 0.80 / 0.78`) dan evaluasi elit sebelum 25%.
> - **Phase 4:** Micro-probe `<= 32` FE bila residual `> 0.008`; K-polish deterministik pasca `cp50` hanya dijalankan ulang bila Step 4A benar-benar mengkalibrasi ulang Digital Twin (`model_recalibrated=True`, menghilangkan duplikasi CPU di server 1-core); lalu direct polish dalam batch `32` (ketat) atau `64` (normal) kandidat unik (`blake2b`) dengan early-stop pasca `cp50`.
> - **Final (0 FE):** `select_final_pareto` memilih jadwal terbaik dari arsip terverifikasi Oracle dengan `E[SLA]` analitik dan batas trade-off ketat `<= min(0.0048, 0.0044 * best_f_det)`.

### Bagaimana kalian menangani deadline (SLA), cost cap, dan constraint RAM?
> - **RAM:** Semua konstruksi seed, operator VND (`N1/N2/N3/N2_SLA`), Pack Swap, Speed-Tardiness Swap, IG recreate, dan pemilihan blok probe Phase 1/2 selalu memfilter matriks eligibilitas `ram_req[i] <= ram[j]` serta mempertahankan task paksa jika ada tier RAM ber-1 VM.
> - **Cost cap & global deadline:** Diselesaikan sejak awal di HiGHS LP (`solve_waterfilling_lp`) dengan margin keamanan `0.992–0.996 * cost_max` sehingga `B_target[j]` otomatis mengisi VM murah lebih dulu (`S-G3-CAP Pen = 0.0000`). Bobot biaya `wC_mult = 1.0` dijaga selama Active Pull dan komponen penalti dipertahankan eksak saat seleksi Pareto.
> - **Deadline (SLA / Compliance `K`):** (1) Speed-Feasibility Guard & Generalized Speed-Tardiness Swap (`k-for-1`) menyelamatkan task yang tak terkejar di VM lambat; (2) Tardiness-Aware Generalized Moore-Hodgson + Tail-Anchor & Max-DL Tail Pinning (aktif hanya saat ter-probe penuh) + early-insert berurut tardiness di tiap VM; (3) MI-Conserving 1-for-k Pack Swap + 3-Phase Active DI-Compression Pull (adaptif ukuran `n <= 400` vs `n > 400`, menembus deadlock DI tanpa meledakkan DI) + Fresh `3.20×` Escape Seed; (4) margin anti-Goodhart `0.70%` + Analytic Gaussian `E[SLA]` + `best_f_det` anchor (`alpha_k = 0.24`) mencegah pengepakan setipis silet dan *over-trade* `Q`.

### Deklarasi penggunaan AI generatif
> Kami menggunakan asisten AI (Antigravity / Gemini) untuk membantu eksplorasi statistik `calibration.json` & public instances, analisis forensik hasil graded run `#87/#96/#146/#165`, diskusi pemodelan matematika (Empirical-Bayes EM, Water-Filling LP, inversi diferensial `O(1)`, Tardiness-Aware Moore-Hodgson, 1-for-k Pack Swap, Active DI-Compression Pull, Wave-1 QMC Shield, dan seleksi Pareto Analytic `E[SLA]`), profiling CPU (`cProfile`) & simulasi CPU `0.58×`, implementasi kode `solver.py`, pembuatan harness benchmark lokal (`bench.py` + 6 stress instance), serta audit regresi dan edge-case independen. Kami mempelajari seluruh kode, memverifikasi sendiri secara lokal (paritas simulator `<= 1.27e-14`, audit QA Pass-3 `APPROVED`, 36/36 run 3-seed OK: `PUBLIC-6 = 97.04 [Q=99.5, S=100.0, E=98.8, K=83.5]` dalam `401.6s`, `PUBLIC-6 @ 0.58× CPU = 97.01`, dan `STRESS-6 = 100 [S-R3-RAM F=1.2861]`), dan siap menjelaskan setiap mekanisme pada ujian lisan.

---

## 2. Peta Kode `solver.py` (`v5.9`, `5.744` baris, `sha256 fa320186d2ff`)

| Bagian | Rentang Baris | Fungsi / Kelas Utama | Inti Penjelasan Lisan |
|---|---:|---|---|
| Kernel, Fast Dedup, Anti-Goodhart `E[SLA]` & Pelacak Oracle | L1–L585 | `COND_QUANTILES`, `TimeGuard`, `ProblemContext` (`elig_sets`), `canonicalize_prio` (O(n) bitmask + `-0.0`/`NaN` guard), `sol_key` (`array("i"/"f")` + blake2b), `_build_robust_dl_margin` (`0.70%`), `expected_sla_analytic`, `OracleTracker.select_final_pareto` | Guard 1-thread BLAS/OMP; kernel 20×26; `sol_key` pure-C 2.7× lebih cepat; `select_final_pareto(alpha_k=0.24, max_df=0.0048)` bertambat `best_f_det` (`<= 0.0044 * best_f_det`) & hanya menerima trade-off `is_det=True` sehingga `S = 100.0` dan bebas *over-trade* `Q`. |
| Phase 0 (EB-EM) | L586–L694 | `EmpiricalBayesDeconv` | Dekonvolusi nonparametrik EM 24 iterasi teredam (`<60 ms`, bypass otomatis jika `info_mode == "exact"`). |
| Water-Filling LP | L695–L871 | `solve_waterfilling_lp` | Relaksasi kontinu 2 iterasi Dinkelbach via SciPy HiGHS (`~5 ms`, `cost_safety = 0.992 -> 0.996`). |
| Digital Twin `O(1)` | L872–L1519 | `fast_eval_full`, `TwinModel` (`with_weights`, `with_custom_weights`), `TwinState` | Simulator eksak (`max |dF| = 1.27e-14` di 12/12 instance) + state inkremental top-3 `C`/`B`; `with_custom_weights` immutable. |
| Phase 1 (MIPS ID) | L1520–L2191 | `run_phase1_mips_id`, `_invert_vm_mips_bisect` | Canary 6–8 FE exact VM label-swap (0% FP) + bridged multi-band system-ID saat noise kecepatan VM `>= 2%`. |
| Phase 2 (Length ID) | L2192–L2890 | `DifferentialLengthID`, `build_cost_balanced_bg`, `_invert_task_o1`, `run_wave` | Probe VOI di posisi akhir 1-PE -> biseksi `O(1)` 24 langkah + MAP shrinkage + kalibrasi skala 0-FE anchor Phase 0. |
| Phase 3 (Fast MH, PackSwap, Active Pull, QMC Shield) | L2891–L5105 | `_moore_hodgson_*` (`edd_sorted` + O(k) `rej_set`), `optimize_vm_order` (`allow_anchor_pin`), `build_wf_seeds(modes=...)`, `_candidate_dest_vms` (cached `vms_by_B/C`), `vnd_polish`, `_variance_shield_swap`, `_mc_expected_fitness`, `exact_pack_swap_sla` (`O(k)` zero-late fast-path), `_generalized_speed_tard_swap`, `_run_di_unlock_pareto` (size-adaptive), `run_phase3_twin_opt` | Selektif `build_wf_seeds` (3× lebih cepat di `n>=800`); `O(k)` zero-late fast-path di PackSwap; Wave-1 QMC Risk-Shield aktif saat `u_share >= 0.09`; 3-Phase Active DI-Compression Pull 2-knee (`k_reserve=0.28`, `s1_cap=0.65`) + Fresh `3.20×` Escape Seed. |
| Phase 4 & Main | L5106–L5744 | `_gen_direct_candidates`, `run_phase4_direct_polish` (`model_recalibrated`), `solve` | Step 4A micro-probe; `det_payload` deterministik hanya berjalan bila `model_recalibrated=True` (bebas duplikasi CPU di server 1-core -> `+350–600` FE Phase 4B); `cap_3a=0.78`, Wave B adaptif ukuran (`0.25/0.22`), `cap_3b=0.82/0.80/0.78`; `select_final_pareto(alpha_k=0.24, max_df=0.0048)`. |

---

## 3. Ringkasan Hasil Verifikasi (`v5.9`, `sha256 fa320186d2ff`, 36/36 `OK`)

| Suite | Nilai | `Q` | `S` | `E` | `K` | Sorotan Kunci |
|---|---:|---:|---:|---:|---:|---|
| **`PUBLIC-6`** (18 run, 3 seed, `--workers 1`) | **97 (A)** (`97.04`) | **99.5** | **100.0** | **98.8** | **83.5** | `18/18 OK`, **`401.6s` (tercepat sepanjang sejarah, -37s vs `v4.4`)**, rekor **`Q=99.49`** (`P-R-N=98.12 [Q=100.0, E=99.94, F=0.8807]`, `P-S-T=97.74 [E=99.28]`, `P-G-N=97.64 [K=88.78]`, `P-G-T=97.07 [7.9s]`, `P-R-T Q=100.0 [13.2s]`, `P-S-N=95.49`) |
| **`PUBLIC-6 @ 0.58×` gVisor CPU** (simulasi server lambat) | **97 (A)** (`97.01`) | **99.4** | **100.0** | **98.7** | **83.6** | Menembus **`97.006`** bahkan di `0.58×` CPU! `P-G-N K=90.0`, `P-R-N=98.05`, `S-R3-RAM F=1.2865 (cp10=1.3005, 2544 FE dalam 12.9s)`, `S-S3-BIG 10.117 FE` |
| **`STRESS-6`** (18 run, 3 seed, `--workers 2`) | **100 (A)** | **100.0** | **100.0** | **99.7** | **100.0** | `18/18 OK` (`303.4s`): **`S-R3-RAM F=1.2861` (`27.8s/40s`, `Pen=0`)**, **`S-G3-CAP F=1.6460` (`10.024 FE`, `Pen=0`)**, `S-TIGHT-DL F=1.0042`, `S-S3-BIG 10.117 FE`, `S-S2-NOISE < A3` |
| **QA, Parity & Code Review** | **APPROVED** | — | — | — | — | `12/12` parity `<= 1.27e-14`, `244.4 KB < 1 MB`, `0` stdout, `0` disk I/O, audit independen `code-reviewer` Pass-3 **APPROVED** (`0` temuan `>= 80`) |
