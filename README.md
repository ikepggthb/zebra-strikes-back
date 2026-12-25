# Zebra Strikes Back

Modern C11 evolution of Gunnar Andersson & Toshihiko Okuhara's open-source Othello/Reversi engine **Zebra** (`GPL v2`).

Designed for **high strength per compute cost** on x86-64 native (`AVX2`/`BMI2`) today, with clean portability toward **ARM64 (`NEON`)** and **WebAssembly (`SIMD128`)** for smartphone browsers.

## License & Attribution

- **Original Zebra**: Copyright (C) 1997–2005 Gunnar Andersson (`gunnar@radagast.se`), contributions by Toshihiko Okuhara.
- **Zebra Strikes Back**: Copyright (C) 2026 Zebra Strikes Back contributors.
- Released under the **GNU General Public License v2** — see [COPYING](COPYING).
- **Training Data**: Evaluation weights in `data/zsb_eval.bin` were trained from scratch on the **Egaroucid 7.4.0 lv.17 & 7.5.1 lv.17** dataset (25,514,097 labeled positions; raw training data is not redistributed):
  - Takuto Yamana, *Egaroucid Free Training Data*, https://www.egaroucid.nyanyan.dev/ja/technology/train-data/

## Key Architectural Upgrades over Original Zebra

1. **64-bit Bitboards + SIMD Abstraction** (`src/platform.h`, `src/bitboard.h`, `src/bitboard.c`):
   - Pure `uint64_t` bitboards replacing Zebra's 32-bit `{high, low}` struct and 10×10 mailbox board.
   - **AVX2 4-direction parallel legal move generation** (`zsb_get_moves_avx2`) and **AVX2 4-direction flip calculation** (`zsb_flip_avx2`).
   - Fast **AVX2-backed `zsb_last_flip`** for 1-empty endgame leaves (+26.7% endgame NPS).
   - Clean `#if` fallback paths for portable C11, ARM64 NEON, and WebAssembly SIMD128.
2. **Z-Embed Nonlinear Multidimensional Pattern Evaluation** (`src/eval.h`, `src/eval.c`, `src/trainer.c`):
   - Authentic Zebra **11 pattern families / 46 instances** (`AFILEX`, `BFILE`, `CFILE`, `DFILE`, `DIAG8..DIAG4`, `CORNER33`, `CORNER42`) — **114,777 entries/stage** (2.6× smaller than Deft Reversi's 298k).
   - **Dual-perspective incremental ternary index updates** (`idx[2][46]` with O(1) side toggle).
   - **12 coarse-stage 4-dim `int8_t` pattern embeddings** (~5.25 MB total) with switchable heads: `linear`, `fm` (Factorization Machine), and `mlp` (quantized `48 → 32 → 1` ReLU MLP using AVX2 `_mm256_maddubs_epi16`).
3. **Modernized Search, Multi-ProbCut, & Endgame Solver** (`src/search.c`, `src/mpc.h`, `src/tt.h`):
   - **Lock-free 4-way set-associative XOR-keyed TT** (16 bytes/slot, domain-separated midgame vs endgame `0x80` bit).
   - **Enhanced Transposition Cutoff (ETC)**, **Zebra Multi-ProbCut (MPC)**, **exact MTD(f) null-window endgame driver**, specialized `1..4` empties solver, `region_parity` + fastest-first ordering, guarded **edge+full stability pruning**, and thread-local endgame TT (`4096 × 6`).
4. **Lazy SMP + Sound Cross-Thread β-Cutoff Propagation** (`src/search.c`):
   - Every 4096 nodes, helper threads re-probe their active ancestor `cut_stack` in the shared TT and unwind redundant subtrees when another thread proved `lower >= beta` with equal-or-deeper `depth`, matching domain, and equal-or-more-exact `selectivity`.

## Build & Run

```bash
make all               # builds zebra-sb (x86-64-v3 AVX2/BMI2) and zebra-sb-train
make zebra-sb-portable # builds portable C11 target (no AVX2/BMI2)
make test              # runs perft(1..8), SIMD parity, EvalState, TT, and SMP tests

./zebra-sb --solve /path/to/fforum-1-19.obf -t 1 -h 64
./zebra-sb --solve /path/to/fforum-20-39.obf -t 4 -h 64
./zebra-sb --eval-mode mlp --model data/zsb_eval.bin -d 10 -s 2 -t 4
```

### Training Pipeline

```bash
./zebra-sb-train --convert-egaroucid data/egaroucid/extracted/0001_egaroucid_7_5_1_lv17 data/egaroucid/egaroucid_25m.bin
./zebra-sb-train data/egaroucid/egaroucid_25m.bin data/zsb_eval.bin 5 3 0 4
```

## Verified Benchmarks (4-core Intel Xeon Haswell @ 2.30GHz)

### Evaluation Accuracy (Validation RMSE in stones)
| Dataset / Model | Train / Val | Validation RMSE |
|---|---:|---:|
| 10k self-play — Linear (Zebra classic) | 519k / 57.7k | `18.9035` |
| 10k self-play — Linear + Z-Embed MLP | 519k / 57.7k | `18.7883` |
| Egaroucid 25.5M (5ep/4M) — Linear | 25.4M / 100k | `6.2347` |
| Egaroucid 25.5M (5ep/4M) — Z-Embed MLP | 25.4M / 100k | `6.1199` |
| **Egaroucid 25.5M (8ep) — Linear** | 25.4M / 100k | **`6.1801`** |
| **Egaroucid 25.5M (8ep/12M) — FM** | 25.4M / 100k | **`6.1759`** |
| **Egaroucid 25.5M (8ep/12M) — Z-Embed MLP** | 25.4M / 100k | **`5.9883`** |

### Endgame Exact Solver: `fforum-1-19.obf` (19 positions, 14–16 empties, 19/19 exact vs Edax 4.7)
| Engine / Config | Nodes | Time | NPS |
|---|---:|---:|---:|
| ZSB portable C11 (1T, no AVX2/BMI2) | 2,656,892 | 0.444s | 5.98 MNPS |
| ZSB v1 heuristic (1T) | 3,714,944 | 0.233s | 15.92 MNPS |
| ZSB v3.1 Z-Embed MLP (1T) | 1,951,073 | 0.167s | 11.69 MNPS |
| **ZSB v5 Z-Embed MLP (1T)** | **1,835,686** | **0.150s** | 12.20 MNPS |
| **ZSB v5 Z-Embed MLP (4T cut-prop)** | 5,182,786 | **0.111s** | **46.82 MNPS** |
| Edax 4.7 reference (1T) | 2,230,985 | 0.080s | 27.89 MNPS |
| Edax 4.7 reference (4T) | 2,640,533 | 0.114s | 23.16 MNPS |

### Endgame Exact Solver: `fforum-20-39.obf` (20 positions, 17–20 empties)
| Engine / Config | Nodes | Time | NPS | β/FL-Props |
|---|---:|---:|---:|---:|
| ZSB v1 (1T) | 731,736,598 | 45.973s | 15.92 MNPS | 0 |
| ZSB v2 MTD(f) (1T) | 565,929,710 | 34.306s | 16.50 MNPS | 0 |
| ZSB v3.1 Z-Embed MLP (1T) | 259,638,213 | 19.453s | 13.35 MNPS | 0 |
| **ZSB v5 Z-Embed MLP (1T)** | **251,553,300** | **16.646s** | **15.11 MNPS** | 0 |
| **ZSB v5 Z-Embed MLP (4T cut-prop)** | 824,144,156 | **11.817s** | **69.74 MNPS** | **1,714** |
| Edax 4.7 reference (1T) | 107,417,741 | 3.708s | 28.97 MNPS | — |
| Edax 4.7 reference (4T) | 123,921,021 | 1.768s | 70.09 MNPS | — |

### Endgame Exact Solver: `fforum-40-59.obf` #1–#7 (20–24 empties, 100% exact, 7/7 exact vs Edax 4.7)
| Engine / Config | Nodes | Time | NPS | β/FL-Props |
|---|---:|---:|---:|---:|
| ZSB v3.1 Z-Embed MLP (4T) | 2,681,700,687 | 39.476s | 67.93 MNPS | 2,973 |
| **ZSB v5 Z-Embed MLP (4T)** | **2,625,382,413** | **32.069s** | **81.87 MNPS** | **2,697** |
| Edax 4.7 reference (4T) | 476,484,708 | 4.731s | 100.72 MNPS | — |

### Duplicate-Opening Matches (Egaroucid-25M 8ep/12M model)
- **`Z-Embed MLP` vs `Linear` (d=6)**: **W=18 D=2 L=10 (63.3%, `+2.60` avg diff)**
- `Z-Embed FM` vs `Linear` (d=6): **W=16 D=0 L=14 (53.3%, `-1.77` avg diff)**
- `Z-Embed MLP` vs `FM` (d=6): **W=15 D=0 L=15 (50.0%, `-0.77` avg diff)**
- `ZSB(d=8)` vs `Edax 4.7(l=6)`: **W=9 D=2 L=9 (50.0%, `+6.00` avg diff)**
- `ZSB(d=8)` vs `Edax 4.7(l=8)`: **W=9 D=2 L=9 (50.0%, `-1.50` avg diff)**
- **`ZSB(d=10)` vs `Edax 4.7(l=8)`**: **W=12 D=1 L=7 (62.5%, `+4.25` avg diff)**
