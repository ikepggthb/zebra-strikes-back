/*
   File:          eval.c

   Created:       July 4, 1997 (original Zebra patterns.c)

   Modified:      December 25, 2026 (Zebra Strikes Back)

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Zebra Strikes Back contributors

   Contents:      [Zebra-derived] Authentic 11-type / 46-instance pattern geometry.
                  [ZSB] Incremental dual-perspective ternary index updates,
                  Z-Embed FM bilinear head, and AVX2 quantized MLP head.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#include "zsb_eval.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const uint8_t zsb_pat_type[ZSB_NUM_PAT_INST] = {
    0, 0, 0, 0,                   /* AFILEX  (0..3)   */
    1, 1, 1, 1,                   /* BFILE   (4..7)   */
    2, 2, 2, 2,                   /* CFILE   (8..11)  */
    3, 3, 3, 3,                   /* DFILE   (12..15) */
    4, 4,                         /* DIAG8   (16..17) */
    5, 5, 5, 5,                   /* DIAG7   (18..21) */
    6, 6, 6, 6,                   /* DIAG6   (22..25) */
    7, 7, 7, 7,                   /* DIAG5   (26..29) */
    8, 8, 8, 8,                   /* DIAG4   (30..33) */
    9, 9, 9, 9,                   /* CORNER33 (34..37) */
    10, 10, 10, 10, 10, 10, 10, 10 /* CORNER42 (38..45) */
};

const uint32_t zsb_pat_size[ZSB_NUM_PAT_TYPES] = {
    59049, 6561, 6561, 6561, 6561, 2187, 729, 243, 81, 19683, 6561
};

const uint32_t zsb_pat_offset[ZSB_NUM_PAT_TYPES] = {
    0,
    59049,
    59049 + 6561,
    59049 + 6561 * 2,
    59049 + 6561 * 3,
    59049 + 6561 * 4,
    59049 + 6561 * 4 + 2187,
    59049 + 6561 * 4 + 2187 + 729,
    59049 + 6561 * 4 + 2187 + 729 + 243,
    59049 + 6561 * 4 + 2187 + 729 + 243 + 81,
    59049 + 6561 * 4 + 2187 + 729 + 243 + 81 + 19683
};

const uint8_t zsb_pat_len[ZSB_NUM_PAT_TYPES] = {
    10, 8, 8, 8, 8, 7, 6, 5, 4, 9, 8
};

PatUpdate zsb_sq_updates[64][10];
uint8_t   zsb_sq_update_count[64];

static const uint16_t k_pow3[10] = { 1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683 };

static uint8_t g_pat_pos[ZSB_NUM_PAT_INST];

static void add_pat_sq(int inst, int r, int c) {
    int sq = (((r)<<3)|( c));
    int k = g_pat_pos[inst]++;
    int n = zsb_sq_update_count[sq]++;
    zsb_sq_updates[sq][n].inst = (uint8_t)inst;
    zsb_sq_updates[sq][n].pow3 = k_pow3[k];
}

static void add_line(int inst, int r0, int c0, int dr, int dc, int len) {
    for (int i = 0; i < len; i++) {
        add_pat_sq(inst, r0 + i * dr, c0 + i * dc);
    }
}

void zsb_eval_init_tables(void) {
    static bool done = false;
    if (done) return;
    done = true;

    memset(zsb_sq_updates, 0, sizeof(zsb_sq_updates));
    memset(zsb_sq_update_count, 0, sizeof(zsb_sq_update_count));
    memset(g_pat_pos, 0, sizeof(g_pat_pos));

    /* AFILEX: 8 edge squares + 2 adjacent X-squares (exact Zebra definition) */
    add_line(0, 0, 0, 1, 0, 8); add_pat_sq(0, 1, 1); add_pat_sq(0, 6, 1);
    add_line(1, 0, 7, 1, 0, 8); add_pat_sq(1, 1, 6); add_pat_sq(1, 6, 6);
    add_line(2, 0, 0, 0, 1, 8); add_pat_sq(2, 1, 1); add_pat_sq(2, 1, 6);
    add_line(3, 7, 0, 0, 1, 8); add_pat_sq(3, 6, 1); add_pat_sq(3, 6, 6);

    /* BFILE */
    add_line(4, 0, 1, 1, 0, 8);
    add_line(5, 0, 6, 1, 0, 8);
    add_line(6, 1, 0, 0, 1, 8);
    add_line(7, 6, 0, 0, 1, 8);

    /* CFILE */
    add_line(8,  0, 2, 1, 0, 8);
    add_line(9,  0, 5, 1, 0, 8);
    add_line(10, 2, 0, 0, 1, 8);
    add_line(11, 5, 0, 0, 1, 8);

    /* DFILE */
    add_line(12, 0, 3, 1, 0, 8);
    add_line(13, 0, 4, 1, 0, 8);
    add_line(14, 3, 0, 0, 1, 8);
    add_line(15, 4, 0, 0, 1, 8);

    /* DIAG8 */
    add_line(16, 0, 0, 1,  1, 8);
    add_line(17, 0, 7, 1, -1, 8);

    /* DIAG7 */
    add_line(18, 0, 1, 1,  1, 7);
    add_line(19, 1, 0, 1,  1, 7);
    add_line(20, 0, 6, 1, -1, 7);
    add_line(21, 1, 7, 1, -1, 7);

    /* DIAG6 */
    add_line(22, 0, 2, 1,  1, 6);
    add_line(23, 2, 0, 1,  1, 6);
    add_line(24, 0, 5, 1, -1, 6);
    add_line(25, 2, 7, 1, -1, 6);

    /* DIAG5 */
    add_line(26, 0, 3, 1,  1, 5);
    add_line(27, 3, 0, 1,  1, 5);
    add_line(28, 0, 4, 1, -1, 5);
    add_line(29, 3, 7, 1, -1, 5);

    /* DIAG4 */
    add_line(30, 0, 4, 1,  1, 4);
    add_line(31, 4, 0, 1,  1, 4);
    add_line(32, 0, 3, 1, -1, 4);
    add_line(33, 4, 7, 1, -1, 4);

    /* CORNER33 (4 corners) */
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) add_pat_sq(34, r, c);
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) add_pat_sq(35, 7 - r, c);
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) add_pat_sq(36, r, 7 - c);
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) add_pat_sq(37, 7 - r, 7 - c);

    /* CORNER42 (8 shapes, matching Zebra patterns.c) */
    add_line(38, 0, 0, 0,  1, 4); add_line(38, 1, 0, 0,  1, 4);
    add_line(39, 7, 0, 0,  1, 4); add_line(39, 6, 0, 0,  1, 4);
    add_line(40, 0, 7, 0, -1, 4); add_line(40, 1, 7, 0, -1, 4);
    add_line(41, 7, 7, 0, -1, 4); add_line(41, 6, 7, 0, -1, 4);
    add_line(42, 0, 0,  1, 0, 4); add_line(42, 0, 1,  1, 0, 4);
    add_line(43, 0, 7,  1, 0, 4); add_line(43, 0, 6,  1, 0, 4);
    add_line(44, 7, 0, -1, 0, 4); add_line(44, 7, 1, -1, 0, 4);
    add_line(45, 7, 7, -1, 0, 4); add_line(45, 7, 6, -1, 0, 4);
}

EvalModel *zsb_eval_alloc(void) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, sizeof(EvalModel)) != 0 || !ptr)
        return NULL;
    memset(ptr, 0, sizeof(EvalModel));
    return (EvalModel *)ptr;
}

void zsb_eval_free(EvalModel *m) {
    free(m);
}

void zsb_eval_init_heuristic(EvalModel *m) {
    memset(m, 0, sizeof(*m));
    m->loaded = 1;
    m->mode = ZSB_EVAL_MODE_LINEAR;
    m->has_embed = 0;

    /* Simple classic Othello positional heuristic encoded into pattern tables
       so the engine plays sensibly even before loading a trained model. */
    static const int corner_val = 200;
    for (int st = 0; st < ZSB_NUM_STAGES; st++) {
        int mob_scale = (st < 40) ? 90 : (60 - st) * 4;
        int disc_scale = (st < 42) ? -6 : (st - 42) * 8;
        for (int i = 0; i < 128; i++) {
            m->mob_w[st][i] = (int16_t)((i - 64) * mob_scale);
        }
        for (int i = 0; i < 129; i++) {
            m->disc_w[st][i] = (int16_t)((i - 64) * disc_scale);
        }
        /* Corner33: reward corner occupancy, penalize X/C squares when corner empty */
        uint32_t off = zsb_pat_offset[9];
        for (uint32_t idx = 0; idx < 19683; idx++) {
            int c0 = idx % 3;            /* corner */
            int c1 = (idx / 3) % 3;      /* C square */
            int c3 = (idx / 27) % 3;     /* C square */
            int c4 = (idx / 81) % 3;     /* X square */
            int v = 0;
            if (c0 == 2) v += corner_val * 6;
            else if (c0 == 1) v -= corner_val * 6;
            else {
                if (c4 == 2) v -= 420;
                else if (c4 == 1) v += 420;
                if (c1 == 2) v -= 140;
                else if (c1 == 1) v += 140;
                if (c3 == 2) v -= 140;
                else if (c3 == 1) v += 140;
            }
            m->pat_w[st][off + idx] = (int16_t)(v * (60 - st / 2) / 60);
        }
    }
}

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t pat_table_size;
    uint32_t num_stages;
    uint32_t emb_stages;
    uint32_t emb_dim;
    uint32_t mlp_in;
    uint32_t mlp_hidden;
    uint32_t has_embed;
    uint32_t mode;
} ModelHeader;

bool zsb_eval_save(const EvalModel *m, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    ModelHeader h;
    h.magic          = ZSB_MODEL_MAGIC;
    h.version        = ZSB_MODEL_VERSION;
    h.pat_table_size = ZSB_PAT_TABLE_SIZE;
    h.num_stages     = ZSB_NUM_STAGES;
    h.emb_stages     = ZSB_EMB_STAGES;
    h.emb_dim        = ZSB_EMB_DIM;
    h.mlp_in         = ZSB_MLP_IN;
    h.mlp_hidden     = ZSB_MLP_HIDDEN;
    h.has_embed      = (uint32_t)m->has_embed;
    h.mode           = (uint32_t)m->mode;

    bool ok = (fwrite(&h, sizeof(h), 1, f) == 1);
    ok &= (fwrite(m->pat_w,  sizeof(m->pat_w),  1, f) == 1);
    ok &= (fwrite(m->mob_w,  sizeof(m->mob_w),  1, f) == 1);
    ok &= (fwrite(m->disc_w, sizeof(m->disc_w), 1, f) == 1);
    ok &= (fwrite(m->bias,   sizeof(m->bias),   1, f) == 1);
    if (m->has_embed) {
        ok &= (fwrite(m->emb,     sizeof(m->emb),     1, f) == 1);
        ok &= (fwrite(m->fm_w,    sizeof(m->fm_w),    1, f) == 1);
        ok &= (fwrite(m->fm_bias, sizeof(m->fm_bias), 1, f) == 1);
        ok &= (fwrite(m->mlp_w1,  sizeof(m->mlp_w1),  1, f) == 1);
        ok &= (fwrite(m->mlp_b1,  sizeof(m->mlp_b1),  1, f) == 1);
        ok &= (fwrite(m->mlp_w2,  sizeof(m->mlp_w2),  1, f) == 1);
        ok &= (fwrite(m->mlp_b2,  sizeof(m->mlp_b2),  1, f) == 1);
    }
    fclose(f);
    return ok;
}

bool zsb_eval_load(EvalModel *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    ModelHeader h;
    if (fread(&h, sizeof(h), 1, f) != 1) { fclose(f); return false; }
    if (h.magic != ZSB_MODEL_MAGIC || h.version != ZSB_MODEL_VERSION ||
        h.pat_table_size != ZSB_PAT_TABLE_SIZE || h.num_stages != ZSB_NUM_STAGES ||
        h.emb_stages != ZSB_EMB_STAGES || h.emb_dim != ZSB_EMB_DIM ||
        h.mlp_in != ZSB_MLP_IN || h.mlp_hidden != ZSB_MLP_HIDDEN) {
        fclose(f);
        return false;
    }
    bool ok = (fread(m->pat_w,  sizeof(m->pat_w),  1, f) == 1);
    ok &= (fread(m->mob_w,  sizeof(m->mob_w),  1, f) == 1);
    ok &= (fread(m->disc_w, sizeof(m->disc_w), 1, f) == 1);
    ok &= (fread(m->bias,   sizeof(m->bias),   1, f) == 1);
    m->has_embed = (int)h.has_embed;
    m->mode = (EvalMode)h.mode;
    if (m->has_embed) {
        ok &= (fread(m->emb,     sizeof(m->emb),     1, f) == 1);
        ok &= (fread(m->fm_w,    sizeof(m->fm_w),    1, f) == 1);
        ok &= (fread(m->fm_bias, sizeof(m->fm_bias), 1, f) == 1);
        ok &= (fread(m->mlp_w1,  sizeof(m->mlp_w1),  1, f) == 1);
        ok &= (fread(m->mlp_b1,  sizeof(m->mlp_b1),  1, f) == 1);
        ok &= (fread(m->mlp_w2,  sizeof(m->mlp_w2),  1, f) == 1);
        ok &= (fread(m->mlp_b2,  sizeof(m->mlp_b2),  1, f) == 1);
    }
    fclose(f);
    m->loaded = ok ? 1 : 0;
    return ok;
}

void zsb_eval_state_set(EvalState *st, uint64_t P, uint64_t O) {
    memset(st, 0, sizeof(*st));
    uint64_t b = P;
    while (b) {
        int sq = zsb_pop_lsb(&b);
        int n = zsb_sq_update_count[sq];
        const PatUpdate *u = zsb_sq_updates[sq];
        for (int i = 0; i < n; i++) {
            uint32_t p3 = u[i].pow3;
            st->idx[0][u[i].inst] += p3 + p3;
            st->idx[1][u[i].inst] += p3;
        }
    }
    b = O;
    while (b) {
        int sq = zsb_pop_lsb(&b);
        int n = zsb_sq_update_count[sq];
        const PatUpdate *u = zsb_sq_updates[sq];
        for (int i = 0; i < n; i++) {
            uint32_t p3 = u[i].pow3;
            st->idx[0][u[i].inst] += p3;
            st->idx[1][u[i].inst] += p3 + p3;
        }
    }
    st->side = 0;
}

ZSB_INLINE int clamp_i(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* [ZSB BEGIN] Z-Embed nonlinear multidimensional embedding heads */

/*
   EVAL_MLP_HEAD
   [ZSB] Quantized 48 -> 32 -> 1 Clamped-ReLU residual MLP head using
   4-dim int8 pattern embeddings (11 types x 4 dims = 44) plus 4 global
   board features (my_mob, opp_mob, my_discs, corner_diff).
   Uses AVX2 _mm256_maddubs_epi16 / _mm256_madd_epi16 when available.
*/

static int
eval_mlp_head( const EvalModel *m, int estage, const uint32_t *idx,
               int my_mob, int opp_mob, int my_discs, int corner_diff ) {
    int16_t acc[ZSB_NUM_PAT_TYPES * ZSB_EMB_DIM];
    memset(acc, 0, sizeof(acc));

    const int8_t (*emb_tbl)[ZSB_EMB_DIM] = m->emb[estage];
    for (int i = 0; i < ZSB_NUM_PAT_INST; i++) {
        int t = zsb_pat_type[i];
        const int8_t *e = emb_tbl[zsb_pat_offset[t] + idx[i]];
        int16_t *a = &acc[t * ZSB_EMB_DIM];
        a[0] += e[0];
        a[1] += e[1];
        a[2] += e[2];
        a[3] += e[3];
    }

    /* Pack shifted uint8 inputs [0..127] (0 => -64, 64 => 0, 127 => +63) */
    ZSB_ALIGN(32) uint8_t x[ZSB_MLP_IN];
    for (int k = 0; k < ZSB_NUM_PAT_TYPES * ZSB_EMB_DIM; k++) {
        x[k] = (uint8_t)clamp_i((acc[k] >> 1) + 64, 0, 127);
    }
    x[44] = (uint8_t)clamp_i(my_mob * 4, 0, 127);
    x[45] = (uint8_t)clamp_i(opp_mob * 4, 0, 127);
    x[46] = (uint8_t)clamp_i(my_discs * 2, 0, 127);
    x[47] = (uint8_t)clamp_i(64 + corner_diff * 12, 0, 127);

    int32_t out = m->mlp_b2[estage];

#if ZSB_HAS_AVX2
    const __m256i vx0 = _mm256_load_si256((const __m256i *)(x + 0));
    const __m128i vx1 = _mm_load_si128((const __m128i *)(x + 32));
    const __m256i ones = _mm256_set1_epi16(1);

    for (int h = 0; h < ZSB_MLP_HIDDEN; h++) {
        const int8_t *w = m->mlp_w1[estage][h];
        __m256i vw0 = _mm256_load_si256((const __m256i *)(w + 0));
        __m256i p0  = _mm256_maddubs_epi16(vx0, vw0);
        __m256i s0  = _mm256_madd_epi16(p0, ones);

        __m128i vw1 = _mm_load_si128((const __m128i *)(w + 32));
        __m128i p1  = _mm_maddubs_epi16(vx1, vw1);
        __m128i s1  = _mm_madd_epi16(p1, _mm256_castsi256_si128(ones));

        __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
        sum = _mm_add_epi32(sum, s1);
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        int32_t act = _mm_cvtsi128_si32(sum) + m->mlp_b1[estage][h];
        if (act > 0) {
            int32_t q = act >> 7;
            if (q > 127) q = 127;
            out += q * m->mlp_w2[estage][h];
        }
    }
#else
    for (int h = 0; h < ZSB_MLP_HIDDEN; h++) {
        const int8_t *w = m->mlp_w1[estage][h];
        int32_t acc_h = m->mlp_b1[estage][h];
        for (int k = 0; k < ZSB_MLP_IN; k++) {
            acc_h += (int32_t)x[k] * (int32_t)w[k];
        }
        if (acc_h > 0) {
            int32_t q = acc_h >> 7;
            if (q > 127) q = 127;
            out += q * m->mlp_w2[estage][h];
        }
    }
#endif
    return out >> 6;
}



/*
   EVAL_FM_HEAD
   [ZSB] Lightweight Factorization Machine residual head (no hidden matrix):
   0.5 * sum_d ( (sum_i e_{i,d})^2 - sum_i e_{i,d}^2 ).
*/

static int
eval_fm_head( const EvalModel *m, int estage, const uint32_t *idx ) {
    int32_t sum_v[ZSB_EMB_DIM] = {0, 0, 0, 0};
    int32_t sum_sq[ZSB_EMB_DIM] = {0, 0, 0, 0};

    const int8_t (*emb_tbl)[ZSB_EMB_DIM] = m->emb[estage];
    for (int i = 0; i < ZSB_NUM_PAT_INST; i++) {
        int t = zsb_pat_type[i];
        const int8_t *e = emb_tbl[zsb_pat_offset[t] + idx[i]];
        for (int d = 0; d < ZSB_EMB_DIM; d++) {
            int32_t v = e[d];
            sum_v[d]  += v;
            sum_sq[d] += v * v;
        }
    }

    int32_t out = m->fm_bias[estage];
    for (int d = 0; d < ZSB_EMB_DIM; d++) {
        int32_t inter = (sum_v[d] * sum_v[d] - sum_sq[d]) >> 1;
        out += (inter * m->fm_w[estage][d]) >> 10;
    }
    return out;
}

/* [ZSB END] Z-Embed nonlinear multidimensional embedding heads */



/* [ZSB] When non-zero, skip the Z-Embed MLP/FM residual head (fast ordering). */
static int g_zsb_fast_linear = 0;

/*
   ZSB_EVAL_FULL
   [Zebra-derived / ZSB] Evaluates the board in 1/128-stone units from the
   side-to-move perspective using precomputed mobility and empty counts.
*/

int
zsb_eval_full( const EvalModel *m, const EvalState *st,
               uint64_t P, uint64_t O, int my_mob, int opp_mob, int empties ) {
    int stage = 60 - empties;
    if (stage < 0) stage = 0;
    if (stage >= ZSB_NUM_STAGES) stage = ZSB_NUM_STAGES - 1;

    const uint32_t *idx = st->idx[st->side];
    const int16_t *pw = m->pat_w[stage];

    int score = m->bias[stage];
    /* Unrolled 46 pattern lookups (compiler auto-schedules independent loads!) */
    for (int i = 0; i < ZSB_NUM_PAT_INST; i++) {
        score += pw[zsb_pat_offset[zsb_pat_type[i]] + idx[i]];
    }

    int my_discs  = zsb_popcount64(P);
    int opp_discs = zsb_popcount64(O);
    int mob_idx   = clamp_i(64 + my_mob - opp_mob, 0, 127);
    int disc_idx  = clamp_i(64 + my_discs - opp_discs, 0, 128);
    score += m->mob_w[stage][mob_idx];
    score += m->disc_w[stage][disc_idx];

    /* [ZSB] Optional Z-Embed nonlinear residual head (skipped in fast linear mode) */
    if (m->has_embed && !g_zsb_fast_linear) {
        int estage = stage / (ZSB_NUM_STAGES / ZSB_EMB_STAGES);
        if (estage >= ZSB_EMB_STAGES) estage = ZSB_EMB_STAGES - 1;
        if (m->mode == ZSB_EVAL_MODE_MLP) {
            int corner_diff = zsb_popcount64(P & 0x8100000000000081ULL) -
                              zsb_popcount64(O & 0x8100000000000081ULL);
            score += eval_mlp_head(m, estage, idx, my_mob, opp_mob, my_discs, corner_diff);
        } else if (m->mode == ZSB_EVAL_MODE_FM) {
            score += eval_fm_head(m, estage, idx);
        }
    }

    return clamp_i(score, -ZSB_EVAL_WIN + 1, ZSB_EVAL_WIN - 1);
}



/*
   ZSB_EVAL
   [Zebra-derived / ZSB] Convenience wrapper computing mobilities and empties.
*/

int
zsb_eval( const EvalModel *m, const EvalState *st, uint64_t P, uint64_t O ) {
    int my_mob  = zsb_popcount64(zsb_gen_moves(P, O));
    int opp_mob = zsb_popcount64(zsb_gen_moves(O, P));
    int empties = zsb_popcount64(~(P | O));
    return zsb_eval_full(m, st, P, O, my_mob, opp_mob, empties);
}


/* [ZSB BEGIN] Original Zebra bridge (plugs Z-Embed into Zebra's getcoeff.c) */
EvalModel g_zsb_model;


/*
   ZSB_EVAL_SET_FAST_LINEAR
   [ZSB] Toggles fast linear-only evaluation (skips Z-Embed MLP/FM head).
*/

void
zsb_eval_set_fast_linear( int enable ) {
  g_zsb_fast_linear = enable ? 1 : 0;
}

/* 13 KB L1-resident lookup: Zebra base-3 row_pattern -> 8-bit disc mask.
   Zebra encoding: EMPTY_PATTERN=0, BLACK_PATTERN=1, WHITE_PATTERN=2. */
static uint8_t zsb_pat8_to_black[6561];
static uint8_t zsb_pat8_to_white[6561];


/*
   ZSB_INIT_PAT8_TABLES
   [ZSB] Builds direct lookup tables from Zebra's base-3 row_pattern[0..7]
   encoding to 8-bit Black/White bitboard row bytes.
*/

static void
zsb_init_pat8_tables( void ) {
  int pat, i, t, d;
  uint8_t bm, wm;

  for ( pat = 0; pat < 6561; pat++ ) {
    t = pat;
    bm = 0;
    wm = 0;
    for ( i = 0; i < 8; i++ ) {
      d = t % 3;
      t /= 3;
      if ( d == 1 )
        bm |= (uint8_t)( 1u << i );
      else if ( d == 2 )
        wm |= (uint8_t)( 1u << i );
    }
    zsb_pat8_to_black[pat] = bm;
    zsb_pat8_to_white[pat] = wm;
  }
}


/*
   ZSB_EVAL_ZEBRA_INIT
   [ZSB] Initializes pattern geometry, row_pattern lookup tables, and loads
   the Z-Embed model file.
*/

int
zsb_eval_zebra_init( const char *path ) {
  zsb_eval_init_tables();
  zsb_init_pat8_tables();
  if ( !path || !path[0] )
    path = "data/zsb_eval.bin";
  if ( !zsb_eval_load( &g_zsb_model, path ) )
    return -1;
  return 0;
}


/*
   ZSB_EVAL_IS_LOADED
   [ZSB] Returns non-zero if a Z-Embed evaluation model is loaded.
*/

int
zsb_eval_is_loaded( void ) {
  return g_zsb_model.loaded;
}


/*
   ZSB_EVAL_SINGLE_PERSPECTIVE
   [ZSB] Computes only the side-to-move perspective indices (idx[0]),
   avoiding half of the work performed by zsb_eval_state_set().
*/

static void
zsb_eval_single_perspective( uint32_t idx[ZSB_NUM_PAT_INST],
                             uint64_t P,
                             uint64_t O ) {
  uint64_t b;
  int sq, n, i;
  const PatUpdate *u;
  uint32_t p3;

  memset( idx, 0, ZSB_NUM_PAT_INST * sizeof( uint32_t ) );

  b = P;
  while ( b ) {
    sq = zsb_pop_lsb( &b );
    n = zsb_sq_update_count[sq];
    u = zsb_sq_updates[sq];
    for ( i = 0; i < n; i++ ) {
      p3 = u[i].pow3;
      idx[u[i].inst] += p3 + p3;
    }
  }

  b = O;
  while ( b ) {
    sq = zsb_pop_lsb( &b );
    n = zsb_sq_update_count[sq];
    u = zsb_sq_updates[sq];
    for ( i = 0; i < n; i++ ) {
      idx[u[i].inst] += u[i].pow3;
    }
  }
}


/*
   ZSB_EVAL_ZEBRA_PATTERNS
   [ZSB] Fast Z-Embed evaluation directly from Zebra's maintained
   row_pattern[0..7] array (8 lookups -> P, O bitboards).
*/

int
zsb_eval_zebra_patterns( const int *z_row_pattern,
                         int side_to_move,
                         int empties ) {
  uint64_t B = 0ULL;
  uint64_t W = 0ULL;
  uint64_t P, O;
  int r, my_mob, opp_mob;
  EvalState st;

  for ( r = 0; r < 8; r++ ) {
    int rp = z_row_pattern[r];
    B |= (uint64_t)zsb_pat8_to_black[rp] << ( r << 3 );
    W |= (uint64_t)zsb_pat8_to_white[rp] << ( r << 3 );
  }

  /* Zebra: BLACKSQ=0, WHITESQ=2 */
  if ( side_to_move == 0 ) {
    P = B;
    O = W;
  }
  else {
    P = W;
    O = B;
  }

  zsb_eval_single_perspective( st.idx[0], P, O );
  st.side = 0;
  my_mob  = zsb_popcount64( zsb_gen_moves( P, O ) );
  opp_mob = zsb_popcount64( zsb_gen_moves( O, P ) );

  return zsb_eval_full( &g_zsb_model, &st, P, O, my_mob, opp_mob, empties );
}


/* [ZSB BEGIN] Thread-local XOR-diff incremental EvalState cache */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  define ZSB_EVAL_TLS _Thread_local
#elif defined(__GNUC__) || defined(__clang__)
#  define ZSB_EVAL_TLS __thread
#else
#  define ZSB_EVAL_TLS
#endif

static ZSB_EVAL_TLS uint64_t g_zsb_prev_B = 0ULL;
static ZSB_EVAL_TLS uint64_t g_zsb_prev_W = 0ULL;
static ZSB_EVAL_TLS int g_zsb_cache_valid = 0;
static ZSB_EVAL_TLS EvalState g_zsb_cached_st;


/*
   ZSB_APPLY_PAT_DELTA
   [ZSB] Applies incremental ternary index deltas (db for Black perspective,
   dw for White perspective) for every square set in MASK.
*/

static void
zsb_apply_pat_delta( EvalState *st, uint64_t mask, int db, int dw ) {
  int sq, n, i;
  const PatUpdate *u;

  while ( mask ) {
    sq = zsb_pop_lsb( &mask );
    n = zsb_sq_update_count[sq];
    u = zsb_sq_updates[sq];
    for ( i = 0; i < n; i++ ) {
      int p3 = (int)u[i].pow3;
      int inst = u[i].inst;
      st->idx[0][inst] = (uint32_t)( (int)st->idx[0][inst] + db * p3 );
      st->idx[1][inst] = (uint32_t)( (int)st->idx[1][inst] + dw * p3 );
    }
  }
}
/* [ZSB END] */


/*
   ZSB_EVAL_ZEBRA_BOARD
   [ZSB] Evaluates a Zebra board array using thread-local XOR-diff
   incremental pattern index updates (zero sync bugs across make/unmake).
*/

int
zsb_eval_zebra_board( const int *zboard, int side_to_move ) {
  uint64_t B = 0ULL, W = 0ULL;
  uint64_t P, O;
  int r;
  const uint32_t *idx;

  /* [ZSB] Zebra board[] -> (B, W) bitboard conversion (BLACKSQ=0, WHITESQ=2) */
#if ZSB_HAS_AVX2
  {
    const __m256i v0 = _mm256_setzero_si256();
    const __m256i v2 = _mm256_set1_epi32( 2 );

    for ( r = 0; r < 8; r++ ) {
      __m256i rv = _mm256_loadu_si256( (const __m256i *)( zboard + 10 * ( r + 1 ) + 1 ) );
      uint64_t bm = (uint64_t)(unsigned int)_mm256_movemask_ps(
                      _mm256_castsi256_ps( _mm256_cmpeq_epi32( rv, v0 ) ) );
      uint64_t wm = (uint64_t)(unsigned int)_mm256_movemask_ps(
                      _mm256_castsi256_ps( _mm256_cmpeq_epi32( rv, v2 ) ) );
      B |= bm << ( r << 3 );
      W |= wm << ( r << 3 );
    }
  }
#else
  for ( r = 0; r < 8; r++ ) {
    const int *row = zboard + 10 * ( r + 1 ) + 1;
    uint64_t bm = 0ULL, wm = 0ULL;
    int c;
    for ( c = 0; c < 8; c++ ) {
      int v = row[c];
      uint64_t bit = 1ULL << c;
      if ( v == 0 )
        bm |= bit;
      else if ( v == 2 )
        wm |= bit;
    }
    B |= bm << ( r << 3 );
    W |= wm << ( r << 3 );
  }
#endif

  /* [ZSB BEGIN] Incremental XOR-diff update of dual-perspective EvalState */
  if ( !g_zsb_cache_valid ) {
    zsb_eval_state_set( &g_zsb_cached_st, B, W );
    g_zsb_prev_B = B;
    g_zsb_prev_W = W;
    g_zsb_cache_valid = 1;
  }
  else {
    uint64_t B_add = B & ~g_zsb_prev_B;
    uint64_t B_rem = g_zsb_prev_B & ~B;
    uint64_t W_add = W & ~g_zsb_prev_W;
    uint64_t W_rem = g_zsb_prev_W & ~W;
    uint64_t any_chg = B_add | B_rem | W_add | W_rem;

    if ( any_chg ) {
      if ( zsb_popcount64( any_chg ) > 16 ) {
        zsb_eval_state_set( &g_zsb_cached_st, B, W );
      }
      else {
        uint64_t flip_to_b = B_add & W_rem;
        uint64_t flip_to_w = W_add & B_rem;
        uint64_t pure_b_add = B_add & ~W_rem;
        uint64_t pure_b_rem = B_rem & ~W_add;
        uint64_t pure_w_add = W_add & ~B_rem;
        uint64_t pure_w_rem = W_rem & ~B_add;

        if ( flip_to_b )  zsb_apply_pat_delta( &g_zsb_cached_st, flip_to_b,  +1, -1 );
        if ( flip_to_w )  zsb_apply_pat_delta( &g_zsb_cached_st, flip_to_w,  -1, +1 );
        if ( pure_b_add ) zsb_apply_pat_delta( &g_zsb_cached_st, pure_b_add, +2, +1 );
        if ( pure_b_rem ) zsb_apply_pat_delta( &g_zsb_cached_st, pure_b_rem, -2, -1 );
        if ( pure_w_add ) zsb_apply_pat_delta( &g_zsb_cached_st, pure_w_add, +1, +2 );
        if ( pure_w_rem ) zsb_apply_pat_delta( &g_zsb_cached_st, pure_w_rem, -1, -2 );
      }
      g_zsb_prev_B = B;
      g_zsb_prev_W = W;
    }
  }
  /* [ZSB END] */

  if ( side_to_move == 0 ) {
    P = B;
    O = W;
    g_zsb_cached_st.side = 0;
  }
  else {
    P = W;
    O = B;
    g_zsb_cached_st.side = 1;
  }
  idx = g_zsb_cached_st.idx[g_zsb_cached_st.side];

  int my_mob  = zsb_popcount64( zsb_gen_moves( P, O ) );
  int opp_mob = zsb_popcount64( zsb_gen_moves( O, P ) );
  int empties = zsb_popcount64( ~( P | O ) );

  if ( g_zsb_fast_linear ) {
    int stage = 60 - empties;
    int i, score, my_discs, opp_discs, mob_idx, disc_idx;
    const int16_t *pw;

    if ( stage < 0 ) stage = 0;
    if ( stage >= ZSB_NUM_STAGES ) stage = ZSB_NUM_STAGES - 1;

    pw = g_zsb_model.pat_w[stage];
    score = g_zsb_model.bias[stage];
    for ( i = 0; i < ZSB_NUM_PAT_INST; i++ )
      score += pw[zsb_pat_offset[zsb_pat_type[i]] + idx[i]];

    my_discs  = zsb_popcount64( P );
    opp_discs = zsb_popcount64( O );
    mob_idx   = clamp_i( 64 + my_mob - opp_mob, 0, 127 );
    disc_idx  = clamp_i( 64 + my_discs - opp_discs, 0, 128 );
    score += g_zsb_model.mob_w[stage][mob_idx];
    score += g_zsb_model.disc_w[stage][disc_idx];
    return clamp_i( score, -ZSB_EVAL_WIN + 1, ZSB_EVAL_WIN - 1 );
  }

  return zsb_eval_full( &g_zsb_model, &g_zsb_cached_st, P, O, my_mob, opp_mob, empties );
}
/* [ZSB END] */
