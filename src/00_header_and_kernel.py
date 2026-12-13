"""DeconvID-WF: Empirical-Bayes Deconvolution & Active Differential Digital-Twin
Identification with Analytic Water-Filling & Incremental Multi-PE Iterated Greedy.

Single-file hybrid cloud task scheduling solver for SOKA Judge (Team C-8).
Allowed libraries only: Python 3.12 stdlib, numpy, scipy, soka_sdk.
All diagnostics are written strictly to stderr; stdout is reserved for soka_sdk.

Architecture overview:
  Phase 0: Universal Empirical-Bayes EM deconvolution (0 FE) -> (L_eb, sd_log),
           continuous-relaxation Water-Filling LP (HiGHS), and 3-elite Zero-FE seed.
  Phase 1: Symmetry-exact same-type VM-MIPS Canary (6-8 FE) + bridged 2-tier
           VM-MIPS active identification + 0-FE gauge-pinned Joint Gauss-Seidel
           refinement (L_twin <-> mips_hat, gm=1.0) after Phase 2 task probing.
  Phase 2: Checkpoint-paced interference-free differential task-length ID
           (1 FE/task, Wave A ascending RAM min_snr=3.2 [1.5 if mips_noisy],
           Wave B high-RAM-first min_snr=1.4 [2.6 if exact MIPS] before cp25,
           O(1) exact monotone bisection + Log-Normal MAP shrinkage + 0-FE
           Joint Gauss-Seidel).
  Phase 3: Incremental delta-cached multi-PE Water-Filling Iterated Greedy
           (full 6-mode LP-WF seeds, N1/N2/N3/N4 VND, Exact 2-PE Partition-to-
           Priority Interleaving, MI-Conserving 1-for-k Pack Swap, Active
           DI-Compression Pull, Fresh 3.20x Escape Seed).
  Phase 4: Residual micro-recalibration + Additive Deterministic Step 4A-bis
           (3-Sweep Homotopy MHSA with Sweep-2 raw-DI guard + Selectable-Band
           Cost-Aware epsilon-Constraint Iso-SLA Compression + Exact 1-Drop/2-Drop
           & 2-PE Partition Polish + final iso-SLA compression + strictly-additive
           Core-Decomposed Virtual 1-PE FastCoreState 2-PE Polish on multi-PE
           instances) + batched direct search + self-adaptive 0-FE A1/R1
           rubric-exact Compliance selector.
"""
from __future__ import annotations

import array
import hashlib
import heapq
import math
import os
import random
import sys
import time
from typing import Sequence

for _blas_env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_blas_env, "1")

import numpy as np
from scipy.optimize import linprog

from soka_sdk import BudgetExhausted, run

LATE_TOL = 0.05

# Compact 20 x 26 conditional error-ratio quantile kernel (r = est / true)
# derived from the public SDSC tempered estimate-error distribution (20 rank bins).
COND_QUANTILES = (
    (0.7558, 0.9256, 1.0926, 1.1015, 1.1107, 1.1306, 1.1306, 1.1413, 1.1413, 1.1525, 1.1525, 1.1643, 1.3001, 1.3345, 1.3603, 1.3743, 1.4210, 1.6057, 1.7521, 1.9798, 2.0884, 2.4619, 3.0444, 3.6228, 3.7843, 4.2125),
    (0.7266, 1.0679, 1.0679, 1.0679, 1.0758, 1.0758, 1.0840, 1.0840, 1.0840, 1.0926, 1.2606, 1.2699, 1.2699, 1.2795, 1.3265, 1.4099, 1.4879, 1.5103, 1.6516, 1.9352, 1.9495, 1.9643, 2.3011, 2.8211, 3.4035, 3.9530),
    (0.8577, 1.0459, 1.0459, 1.0459, 1.0530, 1.0530, 1.0530, 1.0603, 1.0603, 1.0679, 1.2346, 1.2429, 1.2516, 1.2983, 1.3695, 1.4492, 1.4671, 1.5583, 1.6166, 1.8829, 1.9081, 1.9214, 2.2636, 2.8010, 3.3332, 3.8639),
    (1.0081, 1.0139, 1.0199, 1.0199, 1.0261, 1.0325, 1.0325, 1.0391, 1.1899, 1.2039, 1.2112, 1.2265, 1.2575, 1.3345, 1.4045, 1.4296, 1.5357, 1.5952, 1.8373, 1.8481, 1.8710, 2.1178, 2.5598, 3.0344, 3.3049, 3.7596),
    (0.7964, 0.9669, 0.9764, 0.9813, 0.9864, 0.9916, 1.0024, 1.0024, 1.1468, 1.1583, 1.1704, 1.1767, 1.2162, 1.2966, 1.3603, 1.3796, 1.3890, 1.4915, 1.5222, 1.7521, 1.7874, 1.8164, 2.1870, 2.6981, 3.1170, 3.6268),
    (0.9081, 0.9220, 0.9331, 0.9451, 0.9535, 0.9623, 1.0799, 1.0971, 1.1107, 1.1255, 1.1324, 1.1810, 1.2187, 1.2516, 1.2896, 1.3285, 1.4210, 1.4705, 1.6455, 1.6909, 1.7278, 1.9798, 2.4442, 2.8982, 3.1430, 3.4818),
    (0.8446, 0.8540, 0.8615, 0.8775, 0.8983, 0.9996, 1.0139, 1.0362, 1.0566, 1.0665, 1.1115, 1.1449, 1.1725, 1.2149, 1.2472, 1.3225, 1.4428, 1.5565, 1.5912, 1.6278, 1.8090, 2.1947, 2.6643, 2.7763, 2.9165, 3.2735),
    (0.6611, 0.7941, 0.8231, 0.8482, 0.9202, 0.9382, 0.9669, 0.9889, 1.0303, 1.0819, 1.1061, 1.1386, 1.1755, 1.2292, 1.3281, 1.3987, 1.4296, 1.4612, 1.4879, 1.5263, 1.6909, 1.9645, 2.3993, 2.5061, 2.6839, 3.0558),
    (0.6844, 0.7342, 0.8096, 0.8292, 0.8516, 0.8761, 0.8921, 0.9196, 0.9669, 0.9970, 1.0376, 1.0785, 1.1123, 1.1506, 1.2049, 1.2560, 1.2779, 1.3092, 1.3366, 1.3672, 1.4455, 1.5842, 1.7335, 2.0978, 2.3881, 2.7268),
    (0.6138, 0.7008, 0.7382, 0.7522, 0.7830, 0.8060, 0.8619, 0.8720, 0.8851, 0.9048, 0.9358, 0.9516, 1.0008, 1.0382, 1.1053, 1.1272, 1.1459, 1.1602, 1.1790, 1.2015, 1.2200, 1.2966, 1.4219, 1.6833, 2.1246, 2.4678),
    (0.6202, 0.6563, 0.6859, 0.6952, 0.7214, 0.7545, 0.7764, 0.8041, 0.8419, 0.8734, 0.9081, 0.9325, 0.9872, 1.0076, 1.0287, 1.0489, 1.0778, 1.0960, 1.1714, 1.2458, 1.2908, 1.3573, 1.5220, 1.8333, 2.0110, 2.1993),
    (0.6106, 0.6725, 0.6940, 0.7146, 0.7309, 0.7477, 0.7686, 0.7841, 0.7982, 0.8094, 0.8355, 0.8667, 0.8832, 0.8999, 0.9229, 0.9436, 0.9612, 1.0127, 1.0377, 1.0805, 1.1281, 1.2139, 1.3191, 1.4963, 1.7148, 1.9498),
    (0.6277, 0.6736, 0.6886, 0.7199, 0.7478, 0.7753, 0.7870, 0.8040, 0.8228, 0.8482, 0.9194, 0.9523, 0.9801, 1.0020, 1.0103, 1.0212, 1.0273, 1.0350, 1.0397, 1.0446, 1.0523, 1.0623, 1.0893, 1.1991, 1.4671, 1.7012),
    (0.6223, 0.6614, 0.6761, 0.6889, 0.7052, 0.7200, 0.7401, 0.7551, 0.7789, 0.7985, 0.8227, 0.8470, 0.8677, 0.8828, 0.8989, 0.9235, 0.9406, 0.9568, 0.9718, 0.9843, 0.9946, 1.0422, 1.1365, 1.2772, 1.3818, 1.5342),
    (0.6297, 0.6522, 0.6886, 0.7017, 0.7153, 0.7287, 0.7441, 0.7553, 0.7646, 0.7748, 0.7962, 0.8201, 0.8317, 0.8464, 0.8618, 0.8760, 0.8892, 0.9151, 0.9830, 1.0938, 1.1319, 1.1332, 1.1342, 1.1423, 1.2071, 1.3109),
    (0.6292, 0.6448, 0.6511, 0.6578, 0.6661, 0.6763, 0.6831, 0.6876, 0.7051, 0.7175, 0.7234, 0.7335, 0.7493, 0.7626, 0.7753, 0.7888, 0.7986, 0.8074, 0.8294, 0.8483, 0.8719, 0.9053, 0.9611, 1.0018, 1.0669, 1.1624),
    (0.6299, 0.6466, 0.6553, 0.6608, 0.6660, 0.6730, 0.6811, 0.6888, 0.6961, 0.7048, 0.7121, 0.7196, 0.7316, 0.7415, 0.7556, 0.7637, 0.7782, 0.7953, 0.8075, 0.8167, 0.8282, 0.8347, 0.8669, 0.9144, 0.9560, 1.0314),
    (0.6298, 0.6393, 0.6446, 0.6500, 0.6529, 0.6562, 0.6613, 0.6649, 0.6720, 0.6795, 0.6882, 0.6934, 0.7009, 0.7111, 0.7212, 0.7273, 0.7302, 0.7330, 0.7385, 0.7559, 0.7752, 0.7781, 0.7962, 0.8150, 0.8466, 0.8944),
    (0.6297, 0.6335, 0.6376, 0.6448, 0.6486, 0.6513, 0.6556, 0.6591, 0.6636, 0.6684, 0.6743, 0.6781, 0.6819, 0.6845, 0.6875, 0.6918, 0.6947, 0.6994, 0.7055, 0.7113, 0.7162, 0.7267, 0.7361, 0.7506, 0.7662, 0.7889),
    (0.6298, 0.6319, 0.6344, 0.6364, 0.6376, 0.6399, 0.6409, 0.6425, 0.6434, 0.6438, 0.6442, 0.6445, 0.6448, 0.6451, 0.6459, 0.6473, 0.6495, 0.6520, 0.6553, 0.6589, 0.6621, 0.6660, 0.6703, 0.6758, 0.6780, 0.6892),
)


