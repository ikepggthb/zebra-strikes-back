/*
   File:          search.c

   Created:       July 1, 1997 (original Zebra midgame.c / end.c)

   Modified:      December 25, 2026 (Zebra Strikes Back)

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Zebra Strikes Back contributors

   Contents:      [Zebra-derived] PVS, iterative deepening, Multi-ProbCut (MPC),
                  4-quadrant region_parity, fastest-first, stability pruning.
                  [ZSB] 64-bit endgame solver (empties <= 13), ETC, MTD(f) driver,
                  persistent Lazy SMP pool, root TT pre-skip, and bidirectional
                  cross-thread TT cutoff propagation (beta cutoff + fail-low).

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#include "search.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

MPCParams zsb_mpc_params;

void zsb_mpc_init_defaults(void) {
    memset(&zsb_mpc_params, 0, sizeof(zsb_mpc_params));
    zsb_mpc_params.mid_sigma_base      = 2.6;
    zsb_mpc_params.mid_sigma_per_ply   = 0.85;
    zsb_mpc_params.end_sigma_base      = 2.2;
    zsb_mpc_params.end_sigma_per_empty = 0.65;
    zsb_mpc_params.enabled             = 1;
}

void zsb_search_config_default(SearchConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_depth         = 10;
    cfg->end_exact_empties = 18;
    cfg->selectivity       = 0;
    cfg->num_threads       = 1;
    cfg->use_cutoff_prop   = 1;
    cfg->use_etc           = 1;
    cfg->use_mpc           = 1;
    cfg->use_stability     = 1;
    cfg->time_limit_sec    = 0.0;
    cfg->verbose           = 0;
}

static inline int clamp_score(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* [ZSB BEGIN] Bidirectional cross-thread TT cutoff propagation */

/*
   CHECK_ABORT_AND_CUTOFFS
   [ZSB] Invoked only every 4096 nodes ((ctx->nodes & ZSB_CHECK_MASK) == 0).
   Checks the global stop flag, optional time limit, and active ancestor
   frames in the shared lock-free TT. If another thread proved either:
     - lower >= f->beta  (beta cutoff), or
     - upper <= f->alpha (fail-low),
   with matching domain bit (0x80), depth >= f->depth, and equal or stricter
   selectivity, this unwinds cleanly to ply K without writing intermediate
   aborted frames to the TT.
*/

static bool
check_abort_and_cutoffs( SearchCtx *ctx, int ply ) {
    if (atomic_load_explicit(ctx->stop_flag, memory_order_relaxed)) {
        ctx->abort_to_ply = 0;
        ctx->abort_score  = 0;
        return true;
    }
    if (ctx->time_limit_sec > 0.0 && (ctx->nodes & 16383ULL) == 0) {
        if (zsb_now_sec() - ctx->start_time >= ctx->time_limit_sec) {
            atomic_store_explicit(ctx->stop_flag, 1, memory_order_relaxed);
            ctx->abort_to_ply = 0;
            ctx->abort_score  = 0;
            return true;
        }
    }
    if (ctx->num_threads > 1 && ctx->use_cutoff_prop) {
        TTEntry te;
        /* Check shallowest active ancestors first for maximal subtree pruning! */
        for (int k = 0; k < ply; k++) {
            const CutFrame *f = &ctx->cut_stack[k];
            if (!f->active) continue;
            if (zsb_tt_probe(ctx->tt, f->hash, &te)) {
                if ((te.selectivity & 0x80u) == (f->selectivity & 0x80u) &&
                    te.depth >= f->depth &&
                    (te.selectivity & 0x7fu) <= (f->selectivity & 0x7fu)) {
                    if (te.lower >= f->beta) {
                        /* Proven beta-cutoff by another thread! */
                        ctx->abort_to_ply = k;
                        ctx->abort_score  = te.lower;
                        ctx->beta_propagations++;
                        return true;
                    }
                    if (te.upper <= f->alpha) {
                        /* Proven fail-low by another thread! */
                        ctx->abort_to_ply = k;
                        ctx->abort_score  = te.upper;
                        ctx->beta_propagations++;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

/* Helper macro to handle unwinding when an ancestor was cut or time expired */
#define CHECK_UNWIND(ctx, ply) do { \
    if (ZSB_UNLIKELY((ctx)->abort_to_ply >= 0)) { \
        if ((ply) == (ctx)->abort_to_ply) { \
            int _s = (ctx)->abort_score; \
            (ctx)->abort_to_ply = -1; \
            return _s; \
        } \
        return ZSB_ABORT_SENTINEL; \
    } \
} while (0)

typedef struct {
    int sq;
    int score;
    uint64_t flips;
    uint64_t np;
    uint64_t no;
} MoveItem;

/* ============================================================================
 * Specialized Endgame Solver (empties <= 13)
 * ============================================================================ */

static int endgame_last1(SearchCtx *ctx, uint64_t P, uint64_t O, int sq,
                         int alpha, int beta) {
    (void)alpha; (void)beta;
    ctx->nodes++;
    int flips = zsb_last_flip(sq, P);
    int my_d  = zsb_popcount64(P);
    int opp_d = 63 - my_d;
    if (flips > 0) {
        return (my_d + flips + 1) - (opp_d - flips);
    }
    /* Pass: try opponent playing sq */
    int oflips = zsb_last_flip(sq, O);
    if (oflips > 0) {
        return (my_d - oflips) - (opp_d + oflips + 1);
    }
    return zsb_exact_terminal(P, O);
}

static int
endgame_last2( SearchCtx *ctx, uint64_t P, uint64_t O,
               uint64_t empties, int alpha, int beta, int passed ) {
    ctx->nodes++;
    int sq1 = zsb_ctz64(empties);
    int sq2 = zsb_ctz64(zsb_clear_lsb(empties));
    int best = -65;
    int played = 0;

    if (zsb_neighbor_mask[sq1] & O) {
        uint64_t f1 = zsb_flip(sq1, P, O);
        if (f1) {
            played = 1;
            uint64_t np = O ^ f1;
            uint64_t no = P | f1 | (1ULL << sq1);
            int s = -endgame_last1(ctx, np, no, sq2, -beta, -alpha);
            if (s >= beta) return s;
            if (s > best) { best = s; if (s > alpha) alpha = s; }
        }
    }
    if (zsb_neighbor_mask[sq2] & O) {
        uint64_t f2 = zsb_flip(sq2, P, O);
        if (f2) {
            played = 1;
            uint64_t np = O ^ f2;
            uint64_t no = P | f2 | (1ULL << sq2);
            int s = -endgame_last1(ctx, np, no, sq1, -beta, -alpha);
            if (s > best) best = s;
        }
    }
    if (!played) {
        if (passed) return zsb_exact_terminal(P, O);
        return -endgame_last2(ctx, O, P, empties, -beta, -alpha, 1);
    }
    return best;
}

static int
endgame_last3( SearchCtx *ctx, uint64_t P, uint64_t O,
               uint64_t empties, int alpha, int beta, int passed ) {
    ctx->nodes++;
    uint64_t b = empties;
    int sqs[3];
    sqs[0] = zsb_pop_lsb(&b);
    sqs[1] = zsb_pop_lsb(&b);
    sqs[2] = zsb_pop_lsb(&b);

    int best = -65;
    int played = 0;
    for (int i = 0; i < 3; i++) {
        int sq = sqs[i];
        if (!(zsb_neighbor_mask[sq] & O)) continue;
        uint64_t f = zsb_flip(sq, P, O);
        if (!f) continue;
        played = 1;
        uint64_t bit = 1ULL << sq;
        int s = -endgame_last2(ctx, O ^ f, P | f | bit, empties ^ bit, -beta, -alpha, 0);
        if (s >= beta) return s;
        if (s > best) { best = s; if (s > alpha) alpha = s; }
    }
    if (!played) {
        if (passed) return zsb_exact_terminal(P, O);
        return -endgame_last3(ctx, O, P, empties, -beta, -alpha, 1);
    }
    return best;
}

static int
endgame_last4( SearchCtx *ctx, uint64_t P, uint64_t O,
               uint64_t empties, uint32_t parity,
               int alpha, int beta, int passed ) {
    ctx->nodes++;
    /* Partition into odd-parity quadrant empties first (Zebra region_parity!) */
    int sqs[4];
    int n_odd = 0, n_even = 0;
    int even_sqs[4];
    uint64_t b = empties;
    while (b) {
        int sq = zsb_pop_lsb(&b);
        if (parity & zsb_quadrant_bit[sq])
            sqs[n_odd++] = sq;
        else
            even_sqs[n_even++] = sq;
    }
    for (int i = 0; i < n_even; i++) sqs[n_odd + i] = even_sqs[i];

    int best = -65;
    int played = 0;
    for (int i = 0; i < 4; i++) {
        int sq = sqs[i];
        if (!(zsb_neighbor_mask[sq] & O)) continue;
        uint64_t f = zsb_flip(sq, P, O);
        if (!f) continue;
        played = 1;
        uint64_t bit = 1ULL << sq;
        int s = -endgame_last3(ctx, O ^ f, P | f | bit, empties ^ bit, -beta, -alpha, 0);
        if (s >= beta) return s;
        if (s > best) { best = s; if (s > alpha) alpha = s; }
    }
    if (!played) {
        if (passed) return zsb_exact_terminal(P, O);
        return -endgame_last4(ctx, O, P, empties, parity, -beta, -alpha, 1);
    }
    return best;
}

/* Endgame exact solver for 5..13 empties (no eval state needed!) */
static int endgame_search(SearchCtx *ctx, uint64_t P, uint64_t O, uint64_t empties,
                          uint64_t hash, int num_empties, uint32_t parity,
                          int alpha, int beta, int ply, int passed) {
    if (num_empties <= 4) {
        if (num_empties == 4) return endgame_last4(ctx, P, O, empties, parity, alpha, beta, passed);
        if (num_empties == 3) return endgame_last3(ctx, P, O, empties, alpha, beta, passed);
        if (num_empties == 2) return endgame_last2(ctx, P, O, empties, alpha, beta, passed);
        if (num_empties == 1) return endgame_last1(ctx, P, O, zsb_ctz64(empties), alpha, beta);
        return zsb_exact_terminal(P, O);
    }

    ctx->nodes++;
    if (ZSB_UNLIKELY((ctx->nodes & ZSB_CHECK_MASK) == 0)) {
        if (check_abort_and_cutoffs(ctx, ply)) {
            if (ply == ctx->abort_to_ply) {
                int s = ctx->abort_score;
                ctx->abort_to_ply = -1;
                return s;
            }
            return ZSB_ABORT_SENTINEL;
        }
    }

    /* Sound stability pruning (only when alpha is high enough to justify check cost) */
    if (ctx->use_stability && num_empties <= 12 && num_empties >= 8 && alpha >= 0) {
        int opp_stable = zsb_get_stable_discs(O, P);
        int ub = 64 - 2 * opp_stable;
        if (ub <= alpha) return ub;
        if (ub < beta)   beta = ub;
    }

    int orig_alpha = alpha;
    int orig_beta  = beta;
    int tt_move = ZSB_NO_MOVE;
    bool use_shared_tt = (num_empties >= 9);
    bool use_local_tt  = (num_empties >= ZSB_LTT_BASE && num_empties < 9 && alpha + 1 == beta);

    if (use_shared_tt) {
        TTEntry te;
        if (zsb_tt_probe(ctx->tt, hash, &te)) {
            if (te.selectivity == 0x80u && te.depth >= num_empties) {
                if (te.lower >= beta)  return te.lower;
                if (te.upper <= alpha) return te.upper;
                if (te.lower > alpha)  alpha = te.lower;
                if (te.upper < beta)   beta  = te.upper;
                if (alpha >= beta)     return alpha;
            }
            if (te.move < 64) tt_move = te.move;
        }
    } else if (use_local_tt) {
        LTTEntry le;
        if (zsb_ltt_probe(&ctx->ltt, num_empties, hash, &le)) {
            if (le.lower >= beta)  return le.lower;
            if (le.upper <= alpha) return le.upper;
            if (le.move < 64) tt_move = le.move;
        }
    }

    uint64_t moves = zsb_get_moves(P, O);
    if (!moves) {
        if (passed) return zsb_exact_terminal(P, O);
        return -endgame_search(ctx, O, P, empties, zsb_hash_fast(O, P),
                               num_empties, parity, -beta, -alpha, ply + 1, 1);
    }

    /* Fast path for 5..6 empties: isolated empties + region parity, no full move sort */
    if (num_empties <= 6) {
        int sqs[6];
        int scores[6];
        int nm = 0;
        uint64_t mb = moves;
        while (mb) {
            int sq = zsb_pop_lsb(&mb);
            int sc = 0;
            if (sq == tt_move) sc += 10000;
            if ((zsb_neighbor_mask[sq] & empties) == 0) sc += 4000; /* isolated empty */
            if (parity & zsb_quadrant_bit[sq]) sc += 2000;
            int idx = nm++;
            while (idx > 0 && sc > scores[idx - 1]) {
                sqs[idx]    = sqs[idx - 1];
                scores[idx] = scores[idx - 1];
                idx--;
            }
            sqs[idx]    = sq;
            scores[idx] = sc;
        }

        int best = -65;
        int best_move = sqs[0];
        for (int i = 0; i < nm; i++) {
            int sq = sqs[i];
            uint64_t bit = 1ULL << sq;
            uint64_t f = zsb_flip(sq, P, O);
            uint64_t np = O ^ f;
            uint64_t no = P | f | bit;
            uint64_t nh = (num_empties == 6) ? zsb_hash_fast(np, no) : 0ULL;
            int s;
            if (i == 0 || alpha + 1 >= beta) {
                s = -endgame_search(ctx, np, no, empties ^ bit, nh,
                                    num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                    -beta, -alpha, ply + 1, 0);
            } else {
                s = -endgame_search(ctx, np, no, empties ^ bit, nh,
                                    num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                    -alpha - 1, -alpha, ply + 1, 0);
                if (s > alpha && s < beta && ctx->abort_to_ply < 0) {
                    s = -endgame_search(ctx, np, no, empties ^ bit, nh,
                                        num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                        -beta, -alpha, ply + 1, 0);
                }
            }
            CHECK_UNWIND(ctx, ply);
            if (s > best) {
                best = s;
                best_move = sq;
                if (s >= beta) {
                    if (use_local_tt) zsb_ltt_store(&ctx->ltt, num_empties, hash, (int8_t)s, 64, (uint8_t)sq);
                    return s;
                }
                if (s > alpha) alpha = s;
            }
        }
        if (use_local_tt) {
            int8_t l = (best > orig_alpha) ? (int8_t)best : -64;
            int8_t u = (best < orig_beta)  ? (int8_t)best :  64;
            zsb_ltt_store(&ctx->ltt, num_empties, hash, l, u, (uint8_t)best_move);
        }
        return best;
    }

    /* 7..13 empties: Zebra fastest-first + quadrant parity + ETC + shared TT */
    MoveItem list[36];
    int nm = 0;
    uint64_t mb = moves;
    while (mb) {
        int sq = zsb_pop_lsb(&mb);
        uint64_t bit = 1ULL << sq;
        uint64_t f = zsb_flip(sq, P, O);
        uint64_t np = O ^ f;
        uint64_t no = P | f | bit;
        int sc = 0;
        if (sq == tt_move) sc += 100000;
        if (bit & ZSB_CORNER_MASK) sc += 2000;
        if (parity & zsb_quadrant_bit[sq]) sc += 1500;
        /* [ZSB] Zebra fastest-first + quadrant parity + cheap potential mobility */
        uint64_t next_empties = empties ^ bit;
        int omob = zsb_popcount64(zsb_get_moves(np, no));
        sc -= omob * 512;
        if (num_empties >= 12) {
            uint64_t adj = ((no << 1) & 0xfefefefefefefefeULL) | ((no >> 1) & 0x7f7f7f7f7f7f7f7fULL)
                         | (no << 8) | (no >> 8)
                         | ((no << 7) & 0x7f7f7f7f7f7f7f00ULL) | ((no >> 7) & 0x00fefefefefefefeULL)
                         | ((no << 9) & 0xfefefefefefefe00ULL) | ((no >> 9) & 0x007f7f7f7f7f7f7fULL);
            sc -= zsb_popcount64(adj & next_empties) * 96; /* fewer frontier discs -> better */
        }
        if (ctx->thread_id > 0) sc += (int)(((uint32_t)sq * 2654435761u ^ (uint32_t)ctx->thread_id) & 31u);

        int idx = nm++;
        while (idx > 0 && sc > list[idx - 1].score) {
            list[idx] = list[idx - 1];
            idx--;
        }
        list[idx].sq    = sq;
        list[idx].score = sc;
        list[idx].flips = f;
        list[idx].np    = np;
        list[idx].no    = no;
    }

    /* [ZSB] Compute child hashes & run ETC with beta-cutoff, fail-low pruning,
       and TT-guided reordering of remaining moves. */
    uint64_t chash[36];
    uint64_t skip_mask = 0;
    int best = -65;
    int best_move = list[0].sq;
    bool have_chash = (use_shared_tt && ctx->use_etc && num_empties >= 10);
    if (have_chash) {
        int remaining = nm;
        bool need_resort = false;
        for (int i = 0; i < nm; i++) {
            uint64_t nh = zsb_hash_fast(list[i].np, list[i].no);
            chash[i] = nh;
            TTEntry cte;
            if (zsb_tt_probe(ctx->tt, nh, &cte)) {
                if (cte.selectivity == 0x80u && cte.depth >= num_empties - 1) {
                    int lo = -cte.upper;
                    int hi = -cte.lower;
                    if (lo >= beta) {
                        zsb_tt_store(ctx->tt, hash, (int16_t)lo, 64,
                                     (uint8_t)num_empties, 0x80u, (uint8_t)list[i].sq);
                        return lo;
                    }
                    if (hi <= alpha) {
                        if (hi > best) { best = hi; best_move = list[i].sq; }
                        skip_mask |= 1ULL << i;
                        remaining--;
                        continue;
                    }
                }
                /* Boost child ordering using existing TT entry */
                int bonus = (int)cte.depth * 32;
                if (cte.selectivity == 0x80u) {
                    int mid = -(cte.lower + cte.upper);
                    bonus += clamp_score(mid * 32, -2048, 2048);
                } else if (!(cte.selectivity & 0x80u)) {
                    int mid = -((cte.lower + cte.upper) >> 1);
                    bonus += clamp_score(mid >> 3, -2048, 2048);
                }
                if (bonus != 0) {
                    list[i].score += bonus;
                    need_resort = true;
                }
            }
        }
        if (remaining == 0) {
            int16_t l = (best > orig_alpha) ? (int16_t)best : -64;
            int16_t u = (best < orig_beta)  ? (int16_t)best :  64;
            zsb_tt_store(ctx->tt, hash, l, u, (uint8_t)num_empties, 0x80u, (uint8_t)best_move);
            return best;
        }
        if (need_resort && nm > 1) {
            /* Insertion sort non-skipped moves together with chash/skip bit */
            uint64_t new_skip = 0;
            for (int i = 1; i < nm; i++) {
                MoveItem tm = list[i];
                uint64_t th = chash[i];
                int tsk = (int)((skip_mask >> i) & 1ULL);
                int j = i;
                while (j > 0 && tm.score > list[j - 1].score) {
                    list[j]  = list[j - 1];
                    chash[j] = chash[j - 1];
                    if ((skip_mask >> (j - 1)) & 1ULL) skip_mask |= (1ULL << j);
                    else skip_mask &= ~(1ULL << j);
                    j--;
                }
                list[j]  = tm;
                chash[j] = th;
                if (tsk) skip_mask |= (1ULL << j);
                else     skip_mask &= ~(1ULL << j);
            }
            (void)new_skip;
        }
    }

    /* Push ancestor frame for bidirectional cross-thread TT cutoff propagation */
    bool push_frame = (ctx->num_threads > 1 && ctx->use_cutoff_prop && num_empties >= 11);
    if (push_frame && ply < ZSB_MAX_PLY) {
        ctx->cut_stack[ply].hash        = hash;
        ctx->cut_stack[ply].alpha       = (int16_t)alpha;
        ctx->cut_stack[ply].beta        = (int16_t)beta;
        ctx->cut_stack[ply].depth       = (uint8_t)num_empties;
        ctx->cut_stack[ply].selectivity = 0x80u;
        ctx->cut_stack[ply].is_endgame  = 1;
        ctx->cut_stack[ply].active      = 1;
    }

    int searched = 0;
    for (int i = 0; i < nm; i++) {
        if (skip_mask & (1ULL << i)) continue;
        int sq = list[i].sq;
        uint64_t bit = 1ULL << sq;
        uint64_t nh = have_chash ? chash[i] : zsb_hash_fast(list[i].np, list[i].no);
        int s;
        if (searched++ == 0 || alpha + 1 >= beta) {
            s = -endgame_search(ctx, list[i].np, list[i].no, empties ^ bit, nh,
                                num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                -beta, -alpha, ply + 1, 0);
        } else {
            s = -endgame_search(ctx, list[i].np, list[i].no, empties ^ bit, nh,
                                num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                -alpha - 1, -alpha, ply + 1, 0);
            if (s > alpha && s < beta && ctx->abort_to_ply < 0) {
                s = -endgame_search(ctx, list[i].np, list[i].no, empties ^ bit, nh,
                                    num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                    -beta, -alpha, ply + 1, 0);
            }
        }
        if (ZSB_UNLIKELY(ctx->abort_to_ply >= 0)) {
            if (push_frame && ply < ZSB_MAX_PLY) ctx->cut_stack[ply].active = 0;
            CHECK_UNWIND(ctx, ply);
        }
        if (s > best) {
            best = s;
            best_move = sq;
            if (s >= beta) {
                if (use_shared_tt)
                    zsb_tt_store(ctx->tt, hash, (int16_t)s, 64,
                                 (uint8_t)num_empties, 0x80u, (uint8_t)sq);
                else if (use_local_tt)
                    zsb_ltt_store(&ctx->ltt, num_empties, hash, (int8_t)s, 64, (uint8_t)sq);
                if (push_frame && ply < ZSB_MAX_PLY) ctx->cut_stack[ply].active = 0;
                return s;
            }
            if (s > alpha) alpha = s;
        }
    }

    if (push_frame && ply < ZSB_MAX_PLY) ctx->cut_stack[ply].active = 0;

    if (use_shared_tt) {
        int16_t l = (best > orig_alpha) ? (int16_t)best : -64;
        int16_t u = (best < orig_beta)  ? (int16_t)best :  64;
        zsb_tt_store(ctx->tt, hash, l, u, (uint8_t)num_empties, 0x80u, (uint8_t)best_move);
    } else if (use_local_tt) {
        int8_t l = (best > orig_alpha) ? (int8_t)best : -64;
        int8_t u = (best < orig_beta)  ? (int8_t)best :  64;
        zsb_ltt_store(&ctx->ltt, num_empties, hash, l, u, (uint8_t)best_move);
    }
    return best;
}

/* ============================================================================
 * Midgame Search (PVS + ETC + Multi-ProbCut + Z-Embed Eval)
 * ============================================================================ */

static int midgame_search(SearchCtx *ctx, uint64_t P, uint64_t O,
                          const EvalState *est, uint64_t hash,
                          int depth, int sel, int alpha, int beta,
                          int ply, int passed, int empties) {
    if (depth <= 0) {
        ctx->nodes++;
        return zsb_eval(ctx->eval, est, P, O);
    }

    ctx->nodes++;
    if (ZSB_UNLIKELY((ctx->nodes & ZSB_CHECK_MASK) == 0)) {
        if (check_abort_and_cutoffs(ctx, ply)) {
            if (ply == ctx->abort_to_ply) {
                int s = ctx->abort_score;
                ctx->abort_to_ply = -1;
                return s;
            }
            return ZSB_ABORT_SENTINEL;
        }
    }

    int orig_alpha = alpha;
    int orig_beta  = beta;
    int tt_move = ZSB_NO_MOVE;

    if (depth >= 2) {
        TTEntry te;
        if (zsb_tt_probe(ctx->tt, hash, &te)) {
            if (!(te.selectivity & 0x80u) && te.depth >= depth && te.selectivity <= sel) {
                if (te.lower >= beta)  return te.lower;
                if (te.upper <= alpha) return te.upper;
                if (te.lower > alpha)  alpha = te.lower;
                if (te.upper < beta)   beta  = te.upper;
                if (alpha >= beta)     return alpha;
            }
            if (te.move < 64) tt_move = te.move;
        }
    }

    uint64_t moves = zsb_get_moves(P, O);
    if (!moves) {
        if (passed) {
            return zsb_eval_terminal(P, O);
        }
        EvalState next_est;
        zsb_eval_state_pass(&next_est, est);
        return -midgame_search(ctx, O, P, &next_est, zsb_hash_fast(O, P),
                               depth, sel, -beta, -alpha, ply + 1, 1, empties);
    }

    /* Multi-ProbCut (Zebra's signature pruning technique!) */
    if (ctx->use_mpc && sel > 0 && depth >= 4 && depth <= 20 && alpha + 1 == beta) {
        int shallow = zsb_mpc_shallow_depth(depth);
        if (shallow >= 1) {
            int win = zsb_mpc_mid_window(depth, shallow, sel);
            int beta_cut  = beta + win;
            int alpha_cut = alpha - win;
            if (beta_cut < ZSB_EVAL_WIN) {
                int s = midgame_search(ctx, P, O, est, hash, shallow, 0,
                                       beta_cut - 1, beta_cut, ply, passed, empties);
                CHECK_UNWIND(ctx, ply);
                if (s >= beta_cut) return beta;
            }
            if (alpha_cut > -ZSB_EVAL_WIN) {
                int s = midgame_search(ctx, P, O, est, hash, shallow, 0,
                                       alpha_cut, alpha_cut + 1, ply, passed, empties);
                CHECK_UNWIND(ctx, ply);
                if (s <= alpha_cut) return alpha;
            }
        }
    }

    /* Move generation & ordering */
    MoveItem list[36];
    int nm = 0;
    uint64_t mb = moves;
    uint64_t chash[36];
    while (mb) {
        int sq = zsb_pop_lsb(&mb);
        uint64_t bit = 1ULL << sq;
        uint64_t f = zsb_flip(sq, P, O);
        uint64_t np = O ^ f;
        uint64_t no = P | f | bit;
        uint64_t nh = zsb_hash_fast(np, no);

        int sc = 0;
        if (sq == tt_move) sc += 200000;
        if (bit & ZSB_CORNER_MASK) sc += 30000;
        else if ((bit & ZSB_X_MASK) && !((P | O) & ZSB_CORNER_MASK)) sc -= 10000;
        else if (bit & ZSB_C_MASK) sc -= 2500;

        if (depth >= 2) {
            int omob = zsb_popcount64(zsb_get_moves(np, no));
            sc -= omob * 600;
        }
        if (depth >= 6 && sq != tt_move) {
            EvalState cest;
            zsb_eval_state_move(&cest, sq, f, est);
            int omob_c = zsb_popcount64(zsb_get_moves(np, no));
            int mmob_c = zsb_popcount64(zsb_get_moves(no, np));
            sc -= zsb_eval_full(ctx->eval, &cest, np, no, omob_c, mmob_c, empties - 1) >> 1;
        }
        if (ctx->thread_id > 0 && sq != tt_move) {
            sc += (int)(((uint32_t)sq * 2654435761u ^ (uint32_t)ctx->thread_id) & 127u);
        }

        int idx = nm++;
        while (idx > 0 && sc > list[idx - 1].score) {
            list[idx]  = list[idx - 1];
            chash[idx] = chash[idx - 1];
            idx--;
        }
        list[idx].sq    = sq;
        list[idx].score = sc;
        list[idx].flips = f;
        list[idx].np    = np;
        list[idx].no    = no;
        chash[idx]      = nh;
    }

    /* ETC (Enhanced Transposition Cutoff) */
    if (ctx->use_etc && depth >= 5) {
        for (int i = 0; i < nm; i++) {
            TTEntry cte;
            if (zsb_tt_probe(ctx->tt, chash[i], &cte) &&
                !(cte.selectivity & 0x80u) &&
                cte.depth >= depth - 1 && cte.selectivity <= sel) {
                if (-cte.upper >= beta) {
                    zsb_tt_store(ctx->tt, hash, (int16_t)(-cte.upper), ZSB_TT_SCORE_MAX,
                                 (uint8_t)depth, (uint8_t)sel, (uint8_t)list[i].sq);
                    return -cte.upper;
                }
            }
        }
    }

    bool push_frame = (ctx->num_threads > 1 && ctx->use_cutoff_prop && depth >= 4);
    if (push_frame && ply < ZSB_MAX_PLY) {
        ctx->cut_stack[ply].hash        = hash;
        ctx->cut_stack[ply].alpha       = (int16_t)alpha;
        ctx->cut_stack[ply].beta        = (int16_t)beta;
        ctx->cut_stack[ply].depth       = (uint8_t)depth;
        ctx->cut_stack[ply].selectivity = (uint8_t)sel;
        ctx->cut_stack[ply].is_endgame  = 0;
        ctx->cut_stack[ply].active      = 1;
    }

    int best = -ZSB_EVAL_WIN - 10;
    int best_move = list[0].sq;
    EvalState next_est;

    for (int i = 0; i < nm; i++) {
        zsb_eval_state_move(&next_est, list[i].sq, list[i].flips, est);
        int s;
        if (i == 0 || alpha + 1 >= beta) {
            s = -midgame_search(ctx, list[i].np, list[i].no, &next_est, chash[i],
                                depth - 1, sel, -beta, -alpha, ply + 1, 0, empties - 1);
        } else {
            s = -midgame_search(ctx, list[i].np, list[i].no, &next_est, chash[i],
                                depth - 1, sel, -alpha - 1, -alpha, ply + 1, 0, empties - 1);
            if (s > alpha && s < beta && ctx->abort_to_ply < 0) {
                s = -midgame_search(ctx, list[i].np, list[i].no, &next_est, chash[i],
                                    depth - 1, sel, -beta, -alpha, ply + 1, 0, empties - 1);
            }
        }
        if (ZSB_UNLIKELY(ctx->abort_to_ply >= 0)) {
            if (push_frame && ply < ZSB_MAX_PLY) ctx->cut_stack[ply].active = 0;
            CHECK_UNWIND(ctx, ply);
        }
        if (s > best) {
            best = s;
            best_move = list[i].sq;
            if (s >= beta) {
                if (depth >= 2)
                    zsb_tt_store(ctx->tt, hash, (int16_t)s, ZSB_TT_SCORE_MAX,
                                 (uint8_t)depth, (uint8_t)sel, (uint8_t)list[i].sq);
                if (push_frame && ply < ZSB_MAX_PLY) ctx->cut_stack[ply].active = 0;
                return s;
            }
            if (s > alpha) alpha = s;
        }
    }

    if (push_frame && ply < ZSB_MAX_PLY) ctx->cut_stack[ply].active = 0;

    if (depth >= 2) {
        int16_t l = (best > orig_alpha) ? (int16_t)best : ZSB_TT_SCORE_MIN;
        int16_t u = (best < orig_beta)  ? (int16_t)best : ZSB_TT_SCORE_MAX;
        zsb_tt_store(ctx->tt, hash, l, u, (uint8_t)depth, (uint8_t)sel, (uint8_t)best_move);
    }
    return best;
}

/* Extract principal variation from shared TT */
static int extract_pv(const TransTable *tt, uint64_t P, uint64_t O, int *pv, int max_len) {
    int len = 0;
    uint64_t hash = zsb_board_hash(P, O);
    while (len < max_len) {
        TTEntry te;
        if (!zsb_tt_probe(tt, hash, &te) || te.move >= 64) break;
        uint64_t moves = zsb_get_moves(P, O);
        if (!(moves & (1ULL << te.move))) break;
        pv[len++] = te.move;
        uint64_t f = zsb_flip(te.move, P, O);
        uint64_t bit = 1ULL << te.move;
        uint64_t np = O ^ f;
        uint64_t no = P | f | bit;
        P = np; O = no;
        hash = zsb_hash_fast(P, O);
        if (!zsb_get_moves(P, O)) {
            if (!zsb_get_moves(O, P)) break;
            uint64_t tmp = P; P = O; O = tmp;
            hash = zsb_hash_fast(P, O);
        }
    }
    return len;
}

/* ============================================================================
 * Lazy SMP Worker Harness
 * ============================================================================ */

typedef struct {
    SearchCtx         ctx;
    uint64_t          P, O;
    const SearchConfig *cfg;
    int               is_endgame;
    int               target_depth;
} WorkerArg;

static int root_midgame(SearchCtx *ctx, uint64_t P, uint64_t O, int depth, int sel,
                        int *best_move_out, int prev_score) {
    EvalState est;
    zsb_eval_state_set(&est, P, O);
    uint64_t hash = zsb_board_hash(P, O);
    uint64_t moves = zsb_get_moves(P, O);
    int empties = zsb_popcount64(~(P | O));
    if (!moves) { *best_move_out = ZSB_PASS; return -midgame_search(ctx, O, P, &est, zsb_hash_fast(O, P), depth, sel, -ZSB_EVAL_WIN, ZSB_EVAL_WIN, 1, 1, empties); }

    int tt_move = ZSB_NO_MOVE;
    TTEntry te;
    if (zsb_tt_probe(ctx->tt, hash, &te) && te.move < 64) tt_move = te.move;

    MoveItem list[36];
    int nm = 0;
    uint64_t mb = moves;
    while (mb) {
        int sq = zsb_pop_lsb(&mb);
        uint64_t bit = 1ULL << sq;
        uint64_t f = zsb_flip(sq, P, O);
        uint64_t np = O ^ f;
        uint64_t no = P | f | bit;
        int sc = (sq == tt_move) ? 200000 : 0;
        if (bit & ZSB_CORNER_MASK) sc += 30000;
        sc -= zsb_popcount64(zsb_get_moves(np, no)) * 500;
        if (ctx->thread_id > 0 && sq != tt_move)
            sc += (int)(((uint32_t)sq * 2654435761u ^ (uint32_t)ctx->thread_id) & 255u);
        int idx = nm++;
        while (idx > 0 && sc > list[idx - 1].score) {
            list[idx] = list[idx - 1];
            idx--;
        }
        list[idx].sq = sq; list[idx].score = sc; list[idx].flips = f;
        list[idx].np = np; list[idx].no = no;
    }

    int alpha = -ZSB_EVAL_WIN, beta = ZSB_EVAL_WIN;
    if (depth >= 8 && prev_score > -ZSB_EVAL_WIN + 1000 && prev_score < ZSB_EVAL_WIN - 1000) {
        alpha = prev_score - 384;
        beta  = prev_score + 384;
    }

    int best = -ZSB_EVAL_WIN - 10;
    int best_move = list[0].sq;
    EvalState next_est;

    for (int retry = 0; retry < 3; retry++) {
        int cur_a = alpha, cur_b = beta;
        best = -ZSB_EVAL_WIN - 10;
        for (int i = 0; i < nm; i++) {
            uint64_t nh = zsb_hash_fast(list[i].np, list[i].no);
            zsb_eval_state_move(&next_est, list[i].sq, list[i].flips, &est);

            int s;
            if (i == 0) {
                s = -midgame_search(ctx, list[i].np, list[i].no, &next_est, nh,
                                    depth - 1, sel, -cur_b, -cur_a, 1, 0, empties - 1);
            } else {
                s = -midgame_search(ctx, list[i].np, list[i].no, &next_est, nh,
                                    depth - 1, sel, -cur_a - 1, -cur_a, 1, 0, empties - 1);
                if (s > cur_a && s < cur_b && ctx->abort_to_ply < 0) {
                    s = -midgame_search(ctx, list[i].np, list[i].no, &next_est, nh,
                                        depth - 1, sel, -cur_b, -cur_a, 1, 0, empties - 1);
                }
            }
            if (ctx->abort_to_ply >= 0) return ZSB_ABORT_SENTINEL;
            if (s > best) {
                best = s;
                best_move = list[i].sq;
                if (s > cur_a) cur_a = s;
                if (s >= cur_b) break;
            }
        }
        if (best <= alpha && alpha > -ZSB_EVAL_WIN) {
            alpha = -ZSB_EVAL_WIN;
        } else if (best >= beta && beta < ZSB_EVAL_WIN) {
            beta = ZSB_EVAL_WIN;
        } else {
            break;
        }
    }

    *best_move_out = best_move;
    zsb_tt_store(ctx->tt, hash, (int16_t)best, (int16_t)best,
                 (uint8_t)depth, (uint8_t)sel, (uint8_t)best_move);
    return best;
}

static int root_endgame(SearchCtx *ctx, uint64_t P, uint64_t O,
                        int *best_move_out, int alpha, int beta) {
    uint64_t empties = ~(P | O);
    int num_empties = zsb_popcount64(empties);
    uint64_t hash = zsb_board_hash(P, O);
    uint32_t parity = zsb_region_parity(empties);
    uint64_t moves = zsb_get_moves(P, O);
    if (!moves) {
        *best_move_out = ZSB_PASS;
        return -endgame_search(ctx, O, P, empties, zsb_hash_fast(O, P),
                               num_empties, parity, -beta, -alpha, 1, 1);
    }

    int tt_move = ZSB_NO_MOVE;
    TTEntry te;
    if (zsb_tt_probe(ctx->tt, hash, &te) && te.move < 64) tt_move = te.move;

    MoveItem list[36];
    int nm = 0;
    uint64_t mb = moves;
    while (mb) {
        int sq = zsb_pop_lsb(&mb);
        uint64_t bit = 1ULL << sq;
        uint64_t f = zsb_flip(sq, P, O);
        uint64_t np = O ^ f;
        uint64_t no = P | f | bit;
        int sc = (sq == tt_move) ? 100000 : 0;
        if (bit & ZSB_CORNER_MASK) sc += 2000;
        if (parity & zsb_quadrant_bit[sq]) sc += 1500;
        sc -= zsb_popcount64(zsb_get_moves(np, no)) * 512;
        int idx = nm++;
        while (idx > 0 && sc > list[idx - 1].score) {
            list[idx] = list[idx - 1];
            idx--;
        }
        list[idx].sq = sq; list[idx].score = sc; list[idx].flips = f;
        list[idx].np = np; list[idx].no = no;
    }

    /* Lazy SMP diversity: rotate helper starting order slightly */
    int start_rot = (ctx->thread_id > 0 && nm > 1) ? (ctx->thread_id % nm) : 0;

    int best = -65;
    int best_move = list[0].sq;
    for (int k = 0; k < nm; k++) {
        int i = (k + start_rot) % nm;
        int sq = list[i].sq;
        uint64_t bit = 1ULL << sq;
        uint64_t nh = zsb_hash_fast(list[i].np, list[i].no);

        /* Pre-check shared TT to skip root moves already solved by another thread */
        if (ctx->num_threads > 1) {
            TTEntry cte;
            if (zsb_tt_probe(ctx->tt, nh, &cte) &&
                cte.selectivity == 0x80u && cte.depth >= num_empties - 1) {
                int lo = -cte.upper;
                int hi = -cte.lower;
                if (lo >= beta) {
                    best = lo;
                    best_move = sq;
                    ctx->beta_propagations++;
                    break;
                }
                if (hi <= alpha) {
                    if (hi > best) { best = hi; best_move = sq; }
                    ctx->beta_propagations++;
                    continue;
                }
            }
        }

        int s;
        if (k == 0 || alpha + 1 >= beta) {
            s = -endgame_search(ctx, list[i].np, list[i].no, empties ^ bit, nh,
                                num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                -beta, -alpha, 1, 0);
        } else {
            s = -endgame_search(ctx, list[i].np, list[i].no, empties ^ bit, nh,
                                num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                -alpha - 1, -alpha, 1, 0);
            if (s > alpha && s < beta && ctx->abort_to_ply < 0) {
                s = -endgame_search(ctx, list[i].np, list[i].no, empties ^ bit, nh,
                                    num_empties - 1, parity ^ zsb_quadrant_bit[sq],
                                    -beta, -alpha, 1, 0);
            }
        }
        if (ctx->abort_to_ply >= 0) return ZSB_ABORT_SENTINEL;
        if (s > best) {
            best = s;
            best_move = sq;
            if (s >= beta) break;
            if (s > alpha) alpha = s;
        }
    }

    *best_move_out = best_move;
    zsb_tt_store(ctx->tt, hash, (int16_t)best, (int16_t)best,
                 (uint8_t)num_empties, 0x80u, (uint8_t)best_move);
    return best;
}

/* [ZSB BEGIN] Exact MTD(f) null-window endgame driver */

/*
   ROOT_ENDGAME_MTDF
   [ZSB] Drives root_endgame with null-window probes [beta-1, beta] seeded
   from the warm-up midgame estimate GUESS, tightening [lo, hi] until exact.
*/

static int
root_endgame_mtdf( SearchCtx *ctx, uint64_t P, uint64_t O,
                   int *best_move_out, int guess ) {
    int lo = -64, hi = 64;
    int g = clamp_score(guess, -64, 64) & ~1;
    int bm = ZSB_NO_MOVE;
    while (lo < hi) {
        int beta;
        if (g <= lo)      beta = lo + 1;
        else if (g > hi)  beta = hi;
        else              beta = g;
        int s = root_endgame(ctx, P, O, &bm, beta - 1, beta);
        if (s == ZSB_ABORT_SENTINEL || atomic_load_explicit(ctx->stop_flag, memory_order_relaxed))
            return ZSB_ABORT_SENTINEL;
        if (s < beta) hi = s;
        else          lo = s;
        g = s;
    }
    *best_move_out = bm;
    return lo;
}

/* [ZSB END] Exact MTD(f) null-window endgame driver */



/* [ZSB BEGIN] Persistent Lazy SMP thread pool (zero create/join per move) */

#define ZSB_MAX_THREADS 64

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    pthread_t       threads[ZSB_MAX_THREADS];
    WorkerArg       args[ZSB_MAX_THREADS];
    int             n_helpers;   /* active spawned helper threads (nt - 1) */
    int             active_nt;   /* threads participating in current search */
    uint64_t        epoch;       /* incremented on each search dispatch */
    int             done_count;
    int             shutdown;
} ThreadPool;

static ThreadPool g_pool = {
    .mu       = PTHREAD_MUTEX_INITIALIZER,
    .cv_start = PTHREAD_COND_INITIALIZER,
    .cv_done  = PTHREAD_COND_INITIALIZER,
    .n_helpers = 0,
    .active_nt = 0,
    .epoch     = 0,
    .done_count = 0,
    .shutdown  = 0
};

static void run_helper_work(WorkerArg *wa) {
    SearchCtx *ctx = &wa->ctx;
    zsb_ltt_clear(&ctx->ltt);
    ctx->abort_to_ply = -1;

    if (wa->is_endgame) {
        int bm = ZSB_NO_MOVE;
        int empties = zsb_popcount64(~(wa->P | wa->O));
        int guess = 0;
        if (empties >= 14) {
            int max_wd = (ctx->thread_id & 1) ? 4 : 6;
            int ps = 0;
            for (int wd = 4; wd <= max_wd; wd += 2) {
                int sel = (wd >= 6) ? 2 : 0;
                ps = root_midgame(ctx, wa->P, wa->O, wd, sel, &bm, ps);
                if (ps == ZSB_ABORT_SENTINEL || atomic_load_explicit(ctx->stop_flag, memory_order_relaxed))
                    break;
            }
            if (ps != ZSB_ABORT_SENTINEL) guess = ps / ZSB_EVAL_SCALE;
        }
        if (!atomic_load_explicit(ctx->stop_flag, memory_order_relaxed)) {
            int s = (empties >= 14)
                ? root_endgame_mtdf(ctx, wa->P, wa->O, &bm, guess + ((ctx->thread_id & 1) ? 2 : -2))
                : root_endgame(ctx, wa->P, wa->O, &bm, -64, 64);
            if (s != ZSB_ABORT_SENTINEL) {
                ctx->best_move  = bm;
                ctx->best_score = s;
            }
        }
    } else {
        int prev_s = 0;
        int start_d = (ctx->thread_id & 1) ? 3 : 2;
        for (int d = start_d; d <= wa->target_depth; d += 2) {
            int bm = ZSB_NO_MOVE;
            int s = root_midgame(ctx, wa->P, wa->O, d, wa->cfg->selectivity, &bm, prev_s);
            if (s == ZSB_ABORT_SENTINEL || atomic_load_explicit(ctx->stop_flag, memory_order_relaxed))
                break;
            prev_s = s;
            ctx->best_move  = bm;
            ctx->best_score = s;
        }
    }
}

static void *pool_worker_loop(void *argp) {
    int tid = (int)(intptr_t)argp;
    uint64_t seen_epoch = 0;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.shutdown && g_pool.epoch == seen_epoch) {
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        }
        if (g_pool.shutdown) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_epoch = g_pool.epoch;
        int participate = (tid < g_pool.active_nt);
        pthread_mutex_unlock(&g_pool.mu);

        if (participate) {
            run_helper_work(&g_pool.args[tid]);
            pthread_mutex_lock(&g_pool.mu);
            g_pool.done_count++;
            if (g_pool.done_count >= g_pool.active_nt - 1) {
                pthread_cond_signal(&g_pool.cv_done);
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
    return NULL;
}

static void pool_ensure_helpers(int nt) {
    int need = nt - 1;
    if (need <= g_pool.n_helpers) return;
    for (int t = g_pool.n_helpers + 1; t < nt; t++) {
        pthread_create(&g_pool.threads[t], NULL, pool_worker_loop, (void *)(intptr_t)t);
    }
    g_pool.n_helpers = need;
}

static SearchResult run_search_internal(TransTable *tt, const EvalModel *eval,
                                        uint64_t P, uint64_t O,
                                        const SearchConfig *cfg, int force_endgame) {
    SearchResult res;
    memset(&res, 0, sizeof(res));

    double t0 = zsb_now_sec();
    zsb_tt_new_search(tt);

    int empties = zsb_popcount64(~(P | O));
    int is_endgame = force_endgame || (empties <= cfg->end_exact_empties);
    int nt = cfg->num_threads < 1 ? 1 : (cfg->num_threads > ZSB_MAX_THREADS ? ZSB_MAX_THREADS : cfg->num_threads);

    _Atomic int stop_flag = 0;

    for (int t = 0; t < nt; t++) {
        memset(&g_pool.args[t].ctx, 0, sizeof(SearchCtx));
        g_pool.args[t].ctx.tt              = tt;
        g_pool.args[t].ctx.eval            = eval;
        g_pool.args[t].ctx.thread_id       = t;
        g_pool.args[t].ctx.num_threads     = nt;
        g_pool.args[t].ctx.use_cutoff_prop = cfg->use_cutoff_prop;
        g_pool.args[t].ctx.use_etc         = cfg->use_etc;
        g_pool.args[t].ctx.use_mpc         = cfg->use_mpc;
        g_pool.args[t].ctx.use_stability   = cfg->use_stability;
        g_pool.args[t].ctx.start_time      = t0;
        g_pool.args[t].ctx.time_limit_sec  = cfg->time_limit_sec;
        g_pool.args[t].ctx.stop_flag       = &stop_flag;
        g_pool.args[t].ctx.abort_to_ply    = -1;
        g_pool.args[t].ctx.best_move       = ZSB_NO_MOVE;
        g_pool.args[t].P                   = P;
        g_pool.args[t].O                   = O;
        g_pool.args[t].cfg                 = cfg;
        g_pool.args[t].is_endgame          = is_endgame;
        g_pool.args[t].target_depth        = is_endgame ? empties : cfg->max_depth;
    }

    if (nt > 1) {
        pthread_mutex_lock(&g_pool.mu);
        pool_ensure_helpers(nt);
        g_pool.active_nt  = nt;
        g_pool.done_count = 0;
        g_pool.epoch++;
        pthread_cond_broadcast(&g_pool.cv_start);
        pthread_mutex_unlock(&g_pool.mu);
    }

    /* Master thread runs directly */
    SearchCtx *mctx = &g_pool.args[0].ctx;
    zsb_ltt_clear(&mctx->ltt);
    if (is_endgame) {
        int bm = ZSB_NO_MOVE;
        int guess = 0;
        /* Staged selective warm-up (Zebra/Edax style: fills TT with tight bounds & ordering) */
        if (empties >= 15) {
            int max_wd = (empties >= 19) ? 12 : (empties >= 17 ? 10 : 8);
            int ps = 0;
            for (int wd = 4; wd <= max_wd; wd += 2) {
                int sel = (wd >= 12) ? 1 : ((wd >= 10) ? 2 : ((wd >= 6) ? 3 : 0));
                ps = root_midgame(mctx, P, O, wd, sel, &bm, ps);
                if (ps == ZSB_ABORT_SENTINEL || atomic_load_explicit(&stop_flag, memory_order_relaxed))
                    break;
            }
            if (ps != ZSB_ABORT_SENTINEL) guess = ps / ZSB_EVAL_SCALE;
        } else if (empties >= 10) {
            int ps = root_midgame(mctx, P, O, 4, 0, &bm, 0);
            if (ps != ZSB_ABORT_SENTINEL) guess = ps / ZSB_EVAL_SCALE;
        }
        int s = 0;
        if (!atomic_load_explicit(&stop_flag, memory_order_relaxed)) {
            s = (empties >= 14)
                ? root_endgame_mtdf(mctx, P, O, &bm, guess)
                : root_endgame(mctx, P, O, &bm, -64, 64);
        }
        if (s != ZSB_ABORT_SENTINEL) {
            res.best_move = bm;
            res.score     = s;
        }
        res.depth       = empties;
        res.selectivity = 0;
        res.is_endgame  = 1;
    } else {
        int prev_s = 0;
        int target = cfg->max_depth;
        for (int d = (target & 1) ? 1 : 2; d <= target; d += 2) {
            int bm = ZSB_NO_MOVE;
            int s = root_midgame(mctx, P, O, d, cfg->selectivity, &bm, prev_s);
            if (s == ZSB_ABORT_SENTINEL || atomic_load_explicit(&stop_flag, memory_order_relaxed))
                break;
            prev_s = s;
            res.best_move   = bm;
            res.score       = s;
            res.depth       = d;
            res.selectivity = cfg->selectivity;
            if (cfg->verbose) {
                char ms[4];
                zsb_move_to_str(bm, ms);
                printf("  d=%2d sel=%d score=%+6.2f best=%s nodes=%llu (%.3fs)\n",
                       d, cfg->selectivity, (double)s / ZSB_EVAL_SCALE, ms,
                       (unsigned long long)mctx->nodes, zsb_now_sec() - t0);
            }
        }
        if (res.best_move == 0 && !(zsb_get_moves(P, O) & 1ULL)) {
            res.best_move = mctx->best_move;
        }
    }

    /* Signal stop and wait for participating helpers (no thread destruction!) */
    atomic_store_explicit(&stop_flag, 1, memory_order_relaxed);
    if (nt > 1) {
        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.done_count < nt - 1) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }

    uint64_t total_nodes = 0;
    uint64_t total_prop  = 0;
    for (int t = 0; t < nt; t++) {
        total_nodes += g_pool.args[t].ctx.nodes;
        total_prop  += g_pool.args[t].ctx.beta_propagations;
    }

    res.nodes             = total_nodes;
    res.beta_propagations = total_prop;
    res.elapsed_sec       = zsb_now_sec() - t0;
    res.pv_len            = extract_pv(tt, P, O, res.pv, 16);
    return res;
}

SearchResult zsb_search(TransTable *tt, const EvalModel *eval,
                        uint64_t P, uint64_t O, const SearchConfig *cfg) {
    return run_search_internal(tt, eval, P, O, cfg, 0);
}

SearchResult zsb_solve_endgame(TransTable *tt, const EvalModel *eval,
                               uint64_t P, uint64_t O, const SearchConfig *cfg) {
    return run_search_internal(tt, eval, P, O, cfg, 1);
}

int zsb_midgame_eval_depth(TransTable *tt, const EvalModel *eval,
                           uint64_t P, uint64_t O, int depth, int sel,
                           uint64_t *nodes_out) {
    SearchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.tt = tt;
    ctx.eval = eval;
    ctx.num_threads = 1;
    ctx.use_etc = 1;
    ctx.use_mpc = (sel > 0);
    ctx.use_stability = 1;
    ctx.abort_to_ply = -1;
    _Atomic int stop = 0;
    ctx.stop_flag = &stop;

    int bm = ZSB_NO_MOVE;
    int s = root_midgame(&ctx, P, O, depth, sel, &bm, 0);
    if (nodes_out) *nodes_out = ctx.nodes;
    return s;
}
