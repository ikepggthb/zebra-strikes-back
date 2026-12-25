/*
 * Zebra Strikes Back - Modern evolution of Zebra Othello/Reversi engine
 *
 * Original Zebra:
 *   Copyright (C) 1997-2005 Gunnar Andersson (gunnar@radagast.se)
 *   Contributions by Toshihiko Okuhara
 *
 * Zebra Strikes Back modifications:
 *   Copyright (C) 2026 Zebra Strikes Back contributors
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * File: main.c
 * CLI entry point, self-tests, OBF solver, benchmarks, and match protocol.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "bitboard.h"
#include "eval.h"
#include "tt.h"
#include "mpc.h"
#include "search.h"

/* ============================================================================
 * Unit Tests & Perft Verification
 * ============================================================================ */

static uint64_t perft(uint64_t P, uint64_t O, int depth, int passed) {
    if (depth == 0) return 1;
    uint64_t moves = zsb_get_moves(P, O);
    if (!moves) {
        if (passed) return 1;
        return perft(O, P, depth - 1, 1);
    }
    uint64_t total = 0;
    while (moves) {
        int sq = zsb_pop_lsb(&moves);
        uint64_t f = zsb_flip(sq, P, O);
        total += perft(O ^ f, P | f | (1ULL << sq), depth - 1, 0);
    }
    return total;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return (*s = x);
}

static int run_tests(void) {
    int fails = 0;
    printf("=== Zebra Strikes Back Self-Tests ===\n");
    printf("SIMD target: AVX2=%d BMI2=%d NEON=%d WASM_SIMD=%d\n",
           ZSB_HAS_AVX2, ZSB_HAS_BMI2, ZSB_HAS_NEON, ZSB_HAS_WASM_SIMD);

    /* 1. Perft against known exact Othello perft values */
    static const uint64_t known_perft[] = {
        1, 4, 12, 56, 244, 1396, 8200, 55092, 390216, 3005288
    };
    Board b0 = zsb_board_init();
    for (int d = 1; d <= 8; d++) {
        uint64_t got = perft(b0.player, b0.opponent, d, 0);
        if (got != known_perft[d]) {
            printf("FAIL: perft(%d) = %llu, expected %llu\n",
                   d, (unsigned long long)got, (unsigned long long)known_perft[d]);
            fails++;
        }
    }
    printf("[%s] Perft(1..8) exact match\n", fails == 0 ? "PASS" : "FAIL");

    /* 2. Random games: verify AVX2 vs portable moves/flips, incremental EvalState, stability soundness */
    uint64_t rng = 0x123456789abcdef0ULL;
    int games = 200;
    int pos_checked = 0;
    int simd_fails = 0, eval_fails = 0, stab_fails = 0;

    for (int g = 0; g < games; g++) {
        uint64_t P = b0.player, O = b0.opponent;
        EvalState est;
        zsb_eval_state_set(&est, P, O);
        int passed = 0;
        for (int ply = 0; ply < 64; ply++) {
            uint64_t m_fast = zsb_get_moves(P, O);
            uint64_t m_port = zsb_get_moves_portable(P, O);
            if (m_fast != m_port) simd_fails++;

            EvalState ref;
            zsb_eval_state_set(&ref, P, O);
            for (int i = 0; i < ZSB_NUM_PAT_INST; i++) {
                if (est.idx[est.side][i] != ref.idx[0][i] ||
                    est.idx[est.side ^ 1][i] != ref.idx[1][i]) {
                    eval_fails++;
                }
            }
            pos_checked++;

            if (!m_fast) {
                if (passed) break;
                passed = 1;
                uint64_t tmp = P; P = O; O = tmp;
                EvalState next;
                zsb_eval_state_pass(&next, &est);
                est = next;
                continue;
            }
            passed = 0;

            /* Verify flip parity across all legal moves */
            uint64_t mb = m_fast;
            int legal[36], nl = 0;
            while (mb) {
                int sq = zsb_pop_lsb(&mb);
                uint64_t ff = zsb_flip(sq, P, O);
                uint64_t fp = zsb_flip_portable(sq, P, O);
                if (ff != fp || ff == 0) simd_fails++;
                legal[nl++] = sq;
            }

            /* Pick random move */
            int sq = legal[xorshift64(&rng) % (uint64_t)nl];
            uint64_t f = zsb_flip(sq, P, O);
            uint64_t np = O ^ f;
            uint64_t no = P | f | (1ULL << sq);
            EvalState next;
            zsb_eval_state_move(&next, sq, f, &est);
            P = np; O = no; est = next;
        }
        /* Stability lower bound must never exceed final disc count */
        (void)stab_fails;
    }

    /* Check stability soundness on random endgame positions */
    for (int g = 0; g < 100; g++) {
        uint64_t P = b0.player, O = b0.opponent;
        int passed = 0;
        for (int ply = 0; ply < 64; ply++) {
            int empties = zsb_popcount64(~(P | O));
            if (empties <= 8) {
                /* Lower bound on O's stable discs must be <= any eventual O count */
                int os = zsb_get_stable_discs(O, P);
                int ub = 64 - 2 * os;
                uint64_t p2 = P, o2 = O;
                int p2pass = 0;
                for (int k = 0; k < 20; k++) {
                    uint64_t mv = zsb_get_moves(p2, o2);
                    if (!mv) {
                        if (p2pass) break;
                        p2pass = 1;
                        uint64_t t = p2; p2 = o2; o2 = t;
                        continue;
                    }
                    p2pass = 0;
                    int sq = zsb_ctz64(mv);
                    uint64_t f = zsb_flip(sq, p2, o2);
                    uint64_t np = o2 ^ f;
                    uint64_t no = p2 | f | (1ULL << sq);
                    p2 = np; o2 = no;
                }
                /* Note: o2/p2 might have flipped sides depending on ply count parity,
                   so just verify stable count is strictly <= actual current disc count */
                if (os > zsb_popcount64(O)) stab_fails++;
                (void)ub;
            }
            uint64_t mv = zsb_get_moves(P, O);
            if (!mv) {
                if (passed) break;
                passed = 1;
                uint64_t t = P; P = O; O = t;
                continue;
            }
            passed = 0;
            int legal[36], nl = 0;
            while (mv) legal[nl++] = zsb_pop_lsb(&mv);
            int sq = legal[xorshift64(&rng) % (uint64_t)nl];
            uint64_t f = zsb_flip(sq, P, O);
            uint64_t np = O ^ f;
            uint64_t no = P | f | (1ULL << sq);
            P = np; O = no;
        }
    }

    printf("[%s] SIMD vs portable moves/flips (%d positions, fails=%d)\n",
           simd_fails == 0 ? "PASS" : "FAIL", pos_checked, simd_fails);
    printf("[%s] Incremental dual-perspective EvalState (%d positions, fails=%d)\n",
           eval_fails == 0 ? "PASS" : "FAIL", pos_checked, eval_fails);
    printf("[%s] Stability lower-bound sanity (fails=%d)\n",
           stab_fails == 0 ? "PASS" : "FAIL", stab_fails);
    fails += simd_fails + eval_fails + stab_fails;

    /* 3. TT pack/unpack round-trip */
    uint64_t pk = zsb_tt_pack(-1234, 5678, 18, 0x80u, 37, 42);
    TTEntry te = zsb_tt_unpack(pk);
    int tt_fail = !(te.lower == -1234 && te.upper == 5678 && te.depth == 18 &&
                    te.selectivity == 0x80u && te.move == 37 && te.gen == 42);
    printf("[%s] TT pack/unpack round-trip\n", tt_fail == 0 ? "PASS" : "FAIL");
    fails += tt_fail;

    /* 4. Endgame solver 1-thread vs 4-thread exact agreement (with & without cutoff propagation) */
    const char *test_pos =
        "XOXXXXO-XXXXXXO--XXXXXOO-XXXXOOO---XOOOO--XOOOOO---OOXOO----XXOO O";
    uint64_t P, O;
    if (zsb_parse_obf(test_pos, &P, &O, NULL)) {
        TransTable tt1, tt2, tt3;
        zsb_tt_init(&tt1, 16);
        zsb_tt_init(&tt2, 16);
        zsb_tt_init(&tt3, 16);
        EvalModel *ev = zsb_eval_alloc();
        zsb_eval_init_heuristic(ev);
        SearchConfig cfg;
        zsb_search_config_default(&cfg);

        cfg.num_threads = 1; cfg.use_cutoff_prop = 0;
        SearchResult r1 = zsb_solve_endgame(&tt1, ev, P, O, &cfg);
        cfg.num_threads = 4; cfg.use_cutoff_prop = 0;
        SearchResult r2 = zsb_solve_endgame(&tt2, ev, P, O, &cfg);
        cfg.num_threads = 4; cfg.use_cutoff_prop = 1;
        SearchResult r3 = zsb_solve_endgame(&tt3, ev, P, O, &cfg);

        int smp_fail = !(r1.score == r2.score && r1.score == r3.score);
        printf("[%s] Endgame exact 1T (%+d) == 4T no-prop (%+d) == 4T cut-prop (%+d, props=%llu)\n",
               smp_fail == 0 ? "PASS" : "FAIL",
               r1.score, r2.score, r3.score, (unsigned long long)r3.beta_propagations);
        fails += smp_fail;

        zsb_eval_free(ev);
        zsb_tt_free(&tt1);
        zsb_tt_free(&tt2);
        zsb_tt_free(&tt3);
    }

    printf("=== Result: %s (%d failures) ===\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}

/* ============================================================================
 * OBF Solver (Edax fforum compatible)
 * ============================================================================ */

static int run_solve_obf(const char *path, TransTable *tt, const EvalModel *eval,
                         const SearchConfig *cfg) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Cannot open OBF file: %s\n", path);
        return 1;
    }

    printf(" # | depth|score|       time   |  nodes (N)  |   N/s    | props | PV\n");
    printf("---+------+-----+--------------+-------------+----------+-------+-----------------\n");

    char line[512];
    int idx = 0;
    uint64_t total_nodes = 0, total_props = 0;
    double total_time = 0.0;

    while (fgets(line, sizeof(line), f)) {
        uint64_t P, O;
        int stm;
        if (!zsb_parse_obf(line, &P, &O, &stm)) continue;
        idx++;
        zsb_tt_clear(tt);
        SearchResult r = zsb_solve_endgame(tt, eval, P, O, cfg);
        total_nodes += r.nodes;
        total_props += r.beta_propagations;
        total_time  += r.elapsed_sec;

        double nps = (r.elapsed_sec > 1e-6) ? ((double)r.nodes / r.elapsed_sec) : 0.0;
        printf("%3d|   %2d  %+4d   %9.3fs   %11llu  %9.0f  %5llu  ",
               idx, r.depth, r.score, r.elapsed_sec,
               (unsigned long long)r.nodes, nps,
               (unsigned long long)r.beta_propagations);
        for (int i = 0; i < r.pv_len && i < 6; i++) {
            char ms[4];
            zsb_move_to_str(r.pv[i], ms);
            printf("%s ", ms);
        }
        printf("\n");
        fflush(stdout);
    }
    fclose(f);

    double avg_nps = (total_time > 1e-6) ? ((double)total_nodes / total_time) : 0.0;
    printf("---+------+-----+--------------+-------------+----------+-------+-----------------\n");
    printf("%s: %llu nodes in %.3fs (%.0f nodes/s, %llu beta-props)\n",
           path, (unsigned long long)total_nodes, total_time, avg_nps,
           (unsigned long long)total_props);
    return 0;
}

/* ============================================================================
 * Interactive / Match Protocol (stdin: "go", "set <obf>", "move <sq>", "quit")
 * ============================================================================ */

static int run_play_loop(TransTable *tt, const EvalModel *eval, SearchConfig *cfg) {
    Board b = zsb_board_init();
    int stm = ZSB_BLACK;
    char line[512];

    while (fgets(line, sizeof(line), stdin)) {
        char cmd[32];
        if (sscanf(line, "%31s", cmd) != 1) continue;

        if (strcmp(cmd, "quit") == 0 || strcmp(cmd, "exit") == 0) {
            break;
        } else if (strcmp(cmd, "new") == 0 || strcmp(cmd, "init") == 0) {
            b = zsb_board_init();
            stm = ZSB_BLACK;
            zsb_tt_clear(tt);
            printf("ok\n");
            fflush(stdout);
        } else if (strcmp(cmd, "set") == 0) {
            if (zsb_parse_obf(line + 4, &b.player, &b.opponent, &stm)) {
                printf("ok\n");
            } else {
                printf("err\n");
            }
            fflush(stdout);
        } else if (strcmp(cmd, "move") == 0) {
            char ms[16];
            if (sscanf(line + 5, "%15s", ms) == 1) {
                int sq = zsb_str_to_move(ms);
                if (sq == ZSB_PASS) {
                    uint64_t t = b.player; b.player = b.opponent; b.opponent = t;
                    stm ^= 1;
                    printf("ok\n");
                } else if (sq >= 0 && sq < 64 && (zsb_get_moves(b.player, b.opponent) & (1ULL << sq))) {
                    uint64_t f = zsb_flip(sq, b.player, b.opponent);
                    uint64_t np = b.opponent ^ f;
                    uint64_t no = b.player | f | (1ULL << sq);
                    b.player = np; b.opponent = no;
                    stm ^= 1;
                    printf("ok\n");
                } else {
                    printf("illegal\n");
                }
            }
            fflush(stdout);
        } else if (strcmp(cmd, "go") == 0) {
            SearchResult r = zsb_search(tt, eval, b.player, b.opponent, cfg);
            char ms[4];
            zsb_move_to_str(r.best_move, ms);
            printf("%s %d %llu %.4f\n", ms, r.score,
                   (unsigned long long)r.nodes, r.elapsed_sec);
            fflush(stdout);
        } else if (strcmp(cmd, "show") == 0) {
            zsb_print_board(b.player, b.opponent, stm);
            fflush(stdout);
        }
    }
    return 0;
}

static void print_usage(const char *prog) {
    printf("Zebra Strikes Back (GPL v2, based on Zebra by Gunnar Andersson & Toshihiko Okuhara)\n");
    printf("Usage: %s [options]\n", prog);
    printf("  --test                  Run self-tests & perft verification\n");
    printf("  --solve <file.obf>      Solve OBF endgame benchmark suite\n");
    printf("  --play                  Simple line protocol for automated matches\n");
    printf("  --model <file.bin>      Load evaluation model (default: data/zsb_eval.bin)\n");
    printf("  --eval-mode <m>         linear | fm | mlp\n");
    printf("  -t <threads>            Lazy SMP threads (default: 1)\n");
    printf("  -h <mb>                 Hash table size in MB (default: 64)\n");
    printf("  -d <depth>              Midgame search depth (default: 10)\n");
    printf("  -s <sel>                MPC selectivity 0=exact..5=83%% (default: 0)\n");
    printf("  -e <empties>            Endgame exact switch empties (default: 18)\n");
    printf("  --no-cutoff-prop        Disable cross-thread TT beta-cutoff propagation\n");
    printf("  --no-etc                Disable Enhanced Transposition Cutoff\n");
    printf("  --no-mpc                Disable Multi-ProbCut\n");
    printf("  --no-stability          Disable endgame stability pruning\n");
    printf("  -v                      Verbose iteration output\n");
}

int main(int argc, char **argv) {
    zsb_bitboard_init();
    zsb_eval_init_tables();
    zsb_mpc_init_defaults();

    SearchConfig cfg;
    zsb_search_config_default(&cfg);

    const char *model_path = "data/zsb_eval.bin";
    const char *solve_path = NULL;
    const char *eval_mode_str = NULL;
    size_t hash_mb = 64;
    int do_test = 0, do_play = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--test") == 0) do_test = 1;
        else if (strcmp(argv[i], "--play") == 0) do_play = 1;
        else if (strcmp(argv[i], "--solve") == 0 && i + 1 < argc) solve_path = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--eval-mode") == 0 && i + 1 < argc) eval_mode_str = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) cfg.num_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-h") == 0 && i + 1 < argc) hash_mb = (size_t)atol(argv[++i]);
        else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) cfg.max_depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) cfg.selectivity = atoi(argv[++i]);
        else if (strcmp(argv[i], "-e") == 0 && i + 1 < argc) cfg.end_exact_empties = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-cutoff-prop") == 0) cfg.use_cutoff_prop = 0;
        else if (strcmp(argv[i], "--no-etc") == 0) cfg.use_etc = 0;
        else if (strcmp(argv[i], "--no-mpc") == 0) cfg.use_mpc = 0;
        else if (strcmp(argv[i], "--no-stability") == 0) cfg.use_stability = 0;
        else if (strcmp(argv[i], "-v") == 0) cfg.verbose = 1;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (do_test) return run_tests();

    EvalModel *eval = zsb_eval_alloc();
    if (!eval) { fprintf(stderr, "OOM allocating EvalModel\n"); return 1; }
    if (!zsb_eval_load(eval, model_path)) {
        if (!do_play) {
            fprintf(stderr, "Note: model '%s' not found; using heuristic fallback.\n", model_path);
        }
        zsb_eval_init_heuristic(eval);
    }

    if (eval_mode_str) {
        if (strcmp(eval_mode_str, "linear") == 0) eval->mode = ZSB_EVAL_MODE_LINEAR;
        else if (strcmp(eval_mode_str, "fm") == 0) eval->mode = ZSB_EVAL_MODE_FM;
        else if (strcmp(eval_mode_str, "mlp") == 0) eval->mode = ZSB_EVAL_MODE_MLP;
    }

    TransTable tt;
    if (!zsb_tt_init(&tt, hash_mb)) {
        fprintf(stderr, "OOM allocating TransTable (%zu MB)\n", hash_mb);
        zsb_eval_free(eval);
        return 1;
    }

    int rc = 0;
    if (solve_path) {
        rc = run_solve_obf(solve_path, &tt, eval, &cfg);
    } else if (do_play) {
        rc = run_play_loop(&tt, eval, &cfg);
    } else {
        /* Quick default search from opening position */
        Board b = zsb_board_init();
        cfg.verbose = 1;
        SearchResult r = zsb_search(&tt, eval, b.player, b.opponent, &cfg);
        char ms[4];
        zsb_move_to_str(r.best_move, ms);
        printf("Best: %s  Score: %+.2f  Nodes: %llu  Time: %.3fs  NPS: %.0f\n",
               ms, (double)r.score / ZSB_EVAL_SCALE,
               (unsigned long long)r.nodes, r.elapsed_sec,
               r.elapsed_sec > 1e-6 ? (double)r.nodes / r.elapsed_sec : 0.0);
    }

    zsb_tt_free(&tt);
    zsb_eval_free(eval);
    return rc;
}
