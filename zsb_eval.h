/*
   File:          eval.h

   Created:       July 4, 1997 (original Zebra patterns)

   Modified:      December 25, 2026 (Zebra Strikes Back)

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Zebra Strikes Back contributors

   Contents:      [Zebra-derived] 11-type / 46-instance pattern geometry.
                  [ZSB] Dual-perspective incremental ternary index updates,
                  60-stage scalar linear table, and Z-Embed 12-stage 4-dim
                  int8 embeddings with FM and quantized MLP (48->32->1) heads.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#ifndef ZSB_EVAL_H
#define ZSB_EVAL_H

#include "zsb_platform.h"
#include "zsb_simd.h"

#define ZSB_NUM_PAT_TYPES   11
#define ZSB_NUM_PAT_INST    46
#define ZSB_PAT_TABLE_SIZE  114777  /* 3^10 + 4*3^8 + 3^7 + 3^6 + 3^5 + 3^4 + 3^9 + 3^8 */
#define ZSB_NUM_STAGES      60      /* stage = clamp(60 - empties, 0, 59) */

#define ZSB_EMB_STAGES      12      /* coarse stage = stage / 5 */
#define ZSB_EMB_DIM         4       /* 4-dim int8 embedding per pattern entry */
#define ZSB_MLP_IN          48      /* 11 * 4 = 44 pattern dims + 4 global features */
#define ZSB_MLP_HIDDEN      32      /* compact hidden layer (multiple of 32 for AVX2) */

#define ZSB_EVAL_SCALE      128     /* 1 stone = 128 eval units */
#define ZSB_EVAL_WIN        (64 * ZSB_EVAL_SCALE)

typedef enum {
    ZSB_EVAL_MODE_LINEAR = 0,
    ZSB_EVAL_MODE_FM     = 1,
    ZSB_EVAL_MODE_MLP    = 2
} EvalMode;

/* Dual-perspective incremental pattern indices */
typedef struct {
    uint32_t idx[2][ZSB_NUM_PAT_INST];
    int      side; /* 0 or 1: idx[side] is side-to-move perspective */
} EvalState;

/* Compact square-to-pattern update entry */
typedef struct {
    uint8_t  inst;  /* 0..45 */
    uint16_t pow3;  /* 1..19683 */
} PatUpdate;

/* Global pattern geometry tables (initialized by zsb_eval_init_tables) */
extern const uint8_t  zsb_pat_type[ZSB_NUM_PAT_INST];
extern const uint32_t zsb_pat_offset[ZSB_NUM_PAT_TYPES];
extern const uint32_t zsb_pat_size[ZSB_NUM_PAT_TYPES];
extern const uint8_t  zsb_pat_len[ZSB_NUM_PAT_TYPES];
extern PatUpdate      zsb_sq_updates[64][10];
extern uint8_t        zsb_sq_update_count[64];

/* Loaded evaluation model (read-only during search, safe across all SMP threads) */
typedef struct {
    int      loaded;
    EvalMode mode;

    /* Linear head: 60 stages */
    int16_t  pat_w[ZSB_NUM_STAGES][ZSB_PAT_TABLE_SIZE];
    int16_t  mob_w[ZSB_NUM_STAGES][128];   /* index: 64 + (my_mob - opp_mob) */
    int16_t  disc_w[ZSB_NUM_STAGES][129];  /* index: 64 + (my_discs - opp_discs) */
    int16_t  bias[ZSB_NUM_STAGES];

    /* Z-Embed nonlinear head: 12 coarse stages (total ~5.25 MB) */
    int      has_embed;
    int8_t   emb[ZSB_EMB_STAGES][ZSB_PAT_TABLE_SIZE][ZSB_EMB_DIM];

    /* FM interaction weights per coarse stage (for ZSB_EVAL_FM) */
    int32_t  fm_w[ZSB_EMB_STAGES][ZSB_EMB_DIM];
    int32_t  fm_bias[ZSB_EMB_STAGES];

    /* Quantized MLP residual head: 48 -> 32 -> 1 (for ZSB_EVAL_MLP) */
    /* Layout: [hidden][in] aligned for SIMD dot products */
    ZSB_ALIGN(32) int8_t  mlp_w1[ZSB_EMB_STAGES][ZSB_MLP_HIDDEN][ZSB_MLP_IN];
    ZSB_ALIGN(32) int32_t mlp_b1[ZSB_EMB_STAGES][ZSB_MLP_HIDDEN];
    ZSB_ALIGN(32) int16_t mlp_w2[ZSB_EMB_STAGES][ZSB_MLP_HIDDEN];
    int32_t               mlp_b2[ZSB_EMB_STAGES];
} EvalModel;

#define ZSB_MODEL_MAGIC   0x3142535Au /* "ZSB1" */
#define ZSB_MODEL_VERSION 1

/* Initialize pattern geometry & incremental update tables */
void zsb_eval_init_tables(void);

/* Initialize a clean handcrafted heuristic fallback model (used before training) */
void zsb_eval_init_heuristic(EvalModel *m);

/* Allocate/free EvalModel on heap (64-byte aligned, ~19 MB) */
EvalModel *zsb_eval_alloc(void);
void       zsb_eval_free(EvalModel *m);

/* Load / save model binary file */
bool zsb_eval_load(EvalModel *m, const char *path);
bool zsb_eval_save(const EvalModel *m, const char *path);

/* Build EvalState from full bitboard (O(64) setup at root / fallback) */
void zsb_eval_state_set(EvalState *st, uint64_t P, uint64_t O);

/* Incremental update when side-to-move plays `sq` flipping `flips` (leaves side swapped) */
ZSB_INLINE void zsb_eval_state_move(EvalState *st, int sq, uint64_t flips,
                                    const EvalState *prev) {
    int me  = prev->side;
    int opp = me ^ 1;
    uint32_t *dst_me  = st->idx[me];
    uint32_t *dst_opp = st->idx[opp];
    const uint32_t *src_me  = prev->idx[me];
    const uint32_t *src_opp = prev->idx[opp];

    for (int i = 0; i < ZSB_NUM_PAT_INST; i++) {
        dst_me[i]  = src_me[i];
        dst_opp[i] = src_opp[i];
    }

    /* Placed square: empty (0) -> me (2 in me-view, 1 in opp-view) */
    int n = zsb_sq_update_count[sq];
    const PatUpdate *u = zsb_sq_updates[sq];
    for (int i = 0; i < n; i++) {
        uint32_t p3 = u[i].pow3;
        dst_me[u[i].inst]  += p3 + p3;
        dst_opp[u[i].inst] += p3;
    }

    /* Flipped squares: opp->me (+p3 in me-view, -p3 in opp-view) */
    uint64_t b = flips;
    while (b) {
        int fsq = zsb_pop_lsb(&b);
        int fn = zsb_sq_update_count[fsq];
        const PatUpdate *fu = zsb_sq_updates[fsq];
        for (int i = 0; i < fn; i++) {
            uint32_t p3 = fu[i].pow3;
            dst_me[fu[i].inst]  += p3;
            dst_opp[fu[i].inst] -= p3;
        }
    }

    st->side = opp;
}

/* Zero-copy pass update */
ZSB_INLINE void zsb_eval_state_pass(EvalState *st, const EvalState *prev) {
    *st = *prev;
    st->side ^= 1;
}

/* Fast evaluation returning score in 1/128-stone units from side-to-move perspective */
int zsb_eval(const EvalModel *m, const EvalState *st, uint64_t P, uint64_t O);

/* Fast evaluation when caller already has mobility/empties */
int zsb_eval_full(const EvalModel *m, const EvalState *st,
                  uint64_t P, uint64_t O, int my_mob, int opp_mob, int empties);

/* Fast terminal evaluation returning exact disc difference * ZSB_EVAL_SCALE */
ZSB_INLINE int zsb_eval_terminal(uint64_t P, uint64_t O) {
    int my_d  = zsb_popcount64(P);
    int opp_d = zsb_popcount64(O);
    int diff;
    if (my_d > opp_d)      diff = 64 - 2 * opp_d;
    else if (opp_d > my_d) diff = 2 * my_d - 64;
    else                   diff = 0;
    return diff * ZSB_EVAL_SCALE;
}

/* Fast integer disc diff from side-to-move perspective (-64..+64) */
ZSB_INLINE int zsb_exact_terminal(uint64_t P, uint64_t O) {
    int my_d  = zsb_popcount64(P);
    int opp_d = zsb_popcount64(O);
    if (my_d > opp_d)      return 64 - 2 * opp_d;
    else if (opp_d > my_d) return 2 * my_d - 64;
    else                   return 0;
}

/* [ZSB BEGIN] Original Zebra bridge API */
extern EvalModel g_zsb_model;
int zsb_eval_zebra_init( const char *path );
int zsb_eval_is_loaded( void );
void zsb_eval_set_fast_linear( int enable );
int zsb_eval_zebra_board( const int *zboard, int side_to_move );
int zsb_eval_zebra_patterns( const int *z_row_pattern,
                             int side_to_move,
                             int empties );
/* [ZSB END] */

#endif /* ZSB_EVAL_H */
