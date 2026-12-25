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
 * File: search.h
 * Modernized Zebra search: PVS, Iterative Deepening, Aspiration Window,
 * Enhanced Transposition Cutoff (ETC), Multi-ProbCut (MPC),
 * fast endgame exact solver (empties <= 13), and Lazy SMP with
 * sound cross-thread beta-cutoff propagation via shared TT.
 */

#ifndef ZSB_SEARCH_H
#define ZSB_SEARCH_H

#include "platform.h"
#include "bitboard.h"
#include "eval.h"
#include "tt.h"
#include "mpc.h"

#define ZSB_MAX_PLY         72
#define ZSB_ABORT_SENTINEL  (-32500)
#define ZSB_CHECK_MASK      4095ULL  /* check stop & TT cutoffs every 4096 nodes */

/* Active ancestor frame for bidirectional cross-thread TT cutoff propagation */
typedef struct {
    uint64_t hash;
    int16_t  alpha;
    int16_t  beta;
    uint8_t  depth;
    uint8_t  selectivity;
    uint8_t  is_endgame;
    uint8_t  active;
} CutFrame;

typedef struct {
    int      best_move;
    int      score;          /* 1/128-stone for midgame, exact disc diff for endgame */
    int      depth;
    int      selectivity;
    uint64_t nodes;
    uint64_t beta_propagations;
    double   elapsed_sec;
    int      is_endgame;
    int      pv[16];
    int      pv_len;
} SearchResult;

typedef struct {
    int max_depth;           /* midgame depth limit */
    int end_exact_empties;   /* switch to exact solve when empties <= this (e.g. 16..24) */
    int selectivity;         /* 0 = exact, 1..5 = Zebra MPC levels */
    int num_threads;         /* Lazy SMP thread count (1..64) */
    int use_cutoff_prop;     /* 1 = enable cross-thread TT beta-cutoff propagation */
    int use_etc;             /* 1 = enable Enhanced Transposition Cutoff */
    int use_mpc;             /* 1 = enable Multi-ProbCut */
    int use_stability;       /* 1 = enable stability pruning in endgame */
    double time_limit_sec;   /* 0 = unlimited */
    int verbose;             /* 1 = print iteration info */
} SearchConfig;

typedef struct SearchCtx {
    TransTable      *tt;
    const EvalModel *eval;
    LocalTT          ltt;

    int              thread_id;
    int              num_threads;
    int              use_cutoff_prop;
    int              use_etc;
    int              use_mpc;
    int              use_stability;

    uint64_t         nodes;
    uint64_t         beta_propagations;
    double           start_time;
    double           time_limit_sec;

    _Atomic int     *stop_flag;

    /* Ancestor stack for cross-thread TT beta-cutoff propagation */
    CutFrame         cut_stack[ZSB_MAX_PLY];
    int              abort_to_ply;
    int              abort_score;

    /* Best move hint returned by root helper */
    int              best_move;
    int              best_score;
} SearchCtx;

/* Default search config */
void zsb_search_config_default(SearchConfig *cfg);

/* Main midgame / hybrid search entry point (spawns Lazy SMP helpers if num_threads > 1) */
SearchResult zsb_search(TransTable *tt, const EvalModel *eval,
                        uint64_t P, uint64_t O, const SearchConfig *cfg);

/* Direct endgame exact solver (solve empties to exact disc diff [-64..+64]) */
SearchResult zsb_solve_endgame(TransTable *tt, const EvalModel *eval,
                               uint64_t P, uint64_t O, const SearchConfig *cfg);

/* Direct single-thread midgame search helper (also used by trainer / MPC calibrator) */
int zsb_midgame_eval_depth(TransTable *tt, const EvalModel *eval,
                           uint64_t P, uint64_t O, int depth, int sel,
                           uint64_t *nodes_out);

#endif /* ZSB_SEARCH_H */
