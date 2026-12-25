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
 * File: trainer.c
 * High-speed evaluation trainer for Zebra Strikes Back:
 *   - Supports game transcript conversion (--convert-games)
 *   - Supports Egaroucid labeled board format (--convert-egaroucid)
 *   - Stage 1: Multi-threaded (Hogwild) AdaGrad for 60-stage Linear Zebra
 *              pattern table + mobility + disc diff + bias with L2 shrinkage
 *   - Stage 2: Residual training for Z-Embed 4-dim embeddings + FM head
 *              and quantized 48 -> 32 -> 1 ReLU MLP head
 *   - Validation-best checkpointing for every head (Linear, FM, Z-Embed MLP)
 */

#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "bitboard.h"
#include "eval.h"

typedef struct {
    uint64_t P;
    uint64_t O;
    int16_t  target_stones; /* from P's perspective, -64..+64 */
    uint8_t  empties;
    uint8_t  pad;
} TrainSample;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static uint64_t splitmix_rng(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float randf(uint64_t *s) {
    return (float)(splitmix_rng(s) >> 40) * (1.0f / 16777216.0f);
}

static int cmp_str(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

/* Parse Egaroucid labeled text files: "<64 chars X/O/-> <int score>" */
static size_t convert_egaroucid_dir(const char *dir_path, const char *out_path, size_t max_samples) {
    DIR *d = opendir(dir_path);
    if (!d) {
        fprintf(stderr, "Cannot open directory: %s\n", dir_path);
        return 0;
    }

    char *files[1024];
    int nfiles = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && nfiles < 1024) {
        size_t len = strlen(ent->d_name);
        if (len > 4 && strcmp(ent->d_name + len - 4, ".txt") == 0) {
            size_t plen = strlen(dir_path) + 1 + len + 1;
            char *full = (char *)malloc(plen);
            snprintf(full, plen, "%s/%s", dir_path, ent->d_name);
            files[nfiles++] = full;
        }
    }
    closedir(d);
    qsort(files, (size_t)nfiles, sizeof(char *), cmp_str);

    FILE *out = fopen(out_path, "wb");
    if (!out) {
        fprintf(stderr, "Cannot open output file: %s\n", out_path);
        for (int i = 0; i < nfiles; i++) free(files[i]);
        return 0;
    }

    printf("Converting %d Egaroucid text files from %s -> %s...\n", nfiles, dir_path, out_path);
    const size_t BUF_CAP = 65536;
    TrainSample *buf = (TrainSample *)malloc(BUF_CAP * sizeof(TrainSample));
    size_t buf_n = 0, total = 0;
    char line[256];
    double t0 = zsb_now_sec();

    for (int fi = 0; fi < nfiles && (max_samples == 0 || total < max_samples); fi++) {
        FILE *f = fopen(files[fi], "r");
        if (!f) continue;
        while (fgets(line, sizeof(line), f)) {
            if (max_samples > 0 && total >= max_samples) break;
            /* Fast inline parse of 64-char board string */
            uint64_t P = 0, O = 0;
            int valid = 1;
            for (int sq = 0; sq < 64; sq++) {
                char c = line[sq];
                if (c == 'X' || c == 'x' || c == '*') {
                    P |= 1ULL << sq;
                } else if (c == 'O' || c == 'o') {
                    O |= 1ULL << sq;
                } else if (c != '-' && c != '.') {
                    valid = 0;
                    break;
                }
            }
            if (!valid || line[64] != ' ') continue;
            int score = atoi(line + 65);
            if (score < -64 || score > 64) continue;
            int emp = zsb_popcount64(~(P | O));
            if (emp < 1 || emp > 60) continue;

            buf[buf_n].P = P;
            buf[buf_n].O = O;
            buf[buf_n].target_stones = (int16_t)score;
            buf[buf_n].empties = (uint8_t)emp;
            buf[buf_n].pad = 0;
            buf_n++;
            total++;

            if (buf_n == BUF_CAP) {
                fwrite(buf, sizeof(TrainSample), buf_n, out);
                buf_n = 0;
            }
        }
        fclose(f);
        if ((fi + 1) % 5 == 0 || fi + 1 == nfiles) {
            printf("  [%2d/%d] %zu positions (%.1fs)\n", fi + 1, nfiles, total, zsb_now_sec() - t0);
            fflush(stdout);
        }
    }

    if (buf_n > 0) fwrite(buf, sizeof(TrainSample), buf_n, out);
    fclose(out);
    free(buf);
    for (int i = 0; i < nfiles; i++) free(files[i]);
    return total;
}

static size_t load_games_txt(const char *path, TrainSample **out_samples, size_t max_samples) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Cannot open games file: %s\n", path);
        return 0;
    }

    size_t cap = max_samples > 0 ? max_samples : 1000000;
    TrainSample *arr = (TrainSample *)malloc(cap * sizeof(TrainSample));
    size_t n = 0;

    char line[512];
    while (fgets(line, sizeof(line), f) && n < cap) {
        int moves[64], nm = 0;
        for (const char *p = line; *p && nm < 64; p++) {
            char c0 = *p;
            if ((c0 >= 'a' && c0 <= 'h') || (c0 >= 'A' && c0 <= 'H')) {
                char c1 = p[1];
                if (c1 >= '1' && c1 <= '8') {
                    int col = (c0 >= 'a') ? (c0 - 'a') : (c0 - 'A');
                    int row = c1 - '1';
                    moves[nm++] = ZSB_SQ(row, col);
                    p++;
                }
            }
        }
        if (nm < 20) continue;

        Board b = zsb_board_init();
        int stm = ZSB_BLACK;
        uint64_t hist_P[64], hist_O[64];
        int hist_stm[64], hist_emp[64], nh = 0;

        for (int i = 0; i < nm; i++) {
            uint64_t legal = zsb_get_moves(b.player, b.opponent);
            if (!legal) {
                uint64_t t = b.player; b.player = b.opponent; b.opponent = t;
                stm ^= 1;
                legal = zsb_get_moves(b.player, b.opponent);
                if (!legal) break;
            }
            int sq = moves[i];
            if (!(legal & (1ULL << sq))) break;
            hist_P[nh] = b.player; hist_O[nh] = b.opponent;
            hist_stm[nh] = stm;
            hist_emp[nh] = zsb_popcount64(~(b.player | b.opponent));
            nh++;
            uint64_t fl = zsb_flip(sq, b.player, b.opponent);
            uint64_t np = b.opponent ^ fl;
            uint64_t no = b.player | fl | (1ULL << sq);
            b.player = np; b.opponent = no;
            stm ^= 1;
        }
        if (nh < 20) continue;
        uint64_t black = (stm == ZSB_BLACK) ? b.player : b.opponent;
        uint64_t white = (stm == ZSB_BLACK) ? b.opponent : b.player;
        int bd = zsb_popcount64(black), wd = zsb_popcount64(white);
        int black_diff = (bd > wd) ? (64 - 2 * wd) : ((wd > bd) ? (2 * bd - 64) : 0);

        for (int i = 0; i < nh && n < cap; i++) {
            if (hist_emp[i] < 1 || hist_emp[i] > 58) continue;
            arr[n].P = hist_P[i];
            arr[n].O = hist_O[i];
            arr[n].target_stones = (int16_t)((hist_stm[i] == ZSB_BLACK) ? black_diff : -black_diff);
            arr[n].empties = (uint8_t)hist_emp[i];
            arr[n].pad = 0;
            n++;
        }
    }
    fclose(f);
    *out_samples = arr;
    return n;
}

static size_t load_bin(const char *path, TrainSample **out_samples, size_t max_samples) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(TrainSample);
    if (max_samples > 0 && n > max_samples) n = max_samples;
    TrainSample *arr = (TrainSample *)malloc(n * sizeof(TrainSample));
    if (!arr) { fclose(f); return 0; }
    size_t got = fread(arr, sizeof(TrainSample), n, f);
    fclose(f);
    *out_samples = arr;
    return got;
}

static bool save_bin(const char *path, const TrainSample *arr, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = (fwrite(arr, sizeof(TrainSample), n, f) == n);
    fclose(f);
    return ok;
}

static inline void extract_features(const TrainSample *s, uint32_t idx[ZSB_NUM_PAT_INST],
                                    int *stage_out, int *mob_diff_out, int *disc_diff_out,
                                    int *my_mob_out, int *opp_mob_out, int *my_discs_out,
                                    int *corner_diff_out) {
    EvalState est;
    zsb_eval_state_set(&est, s->P, s->O);
    for (int i = 0; i < ZSB_NUM_PAT_INST; i++) idx[i] = est.idx[0][i];

    int st = 60 - (int)s->empties;
    if (st < 0) st = 0;
    if (st >= ZSB_NUM_STAGES) st = ZSB_NUM_STAGES - 1;
    *stage_out = st;

    int mm = zsb_popcount64(zsb_get_moves(s->P, s->O));
    int om = zsb_popcount64(zsb_get_moves(s->O, s->P));
    int md = zsb_popcount64(s->P);
    int od = zsb_popcount64(s->O);
    *my_mob_out   = mm;
    *opp_mob_out  = om;
    *my_discs_out = md;
    int mob_i = 64 + mm - om;
    if (mob_i < 0) mob_i = 0; else if (mob_i > 127) mob_i = 127;
    int disc_i = 64 + md - od;
    if (disc_i < 0) disc_i = 0; else if (disc_i > 128) disc_i = 128;
    *mob_diff_out    = mob_i;
    *disc_diff_out   = disc_i;
    *corner_diff_out = zsb_popcount64(s->P & ZSB_CORNER_MASK) -
                       zsb_popcount64(s->O & ZSB_CORNER_MASK);
}

static double eval_model_rmse(const EvalModel *m, const TrainSample *samples, size_t n) {
    double se = 0.0;
    for (size_t i = 0; i < n; i++) {
        EvalState est;
        zsb_eval_state_set(&est, samples[i].P, samples[i].O);
        int pred = zsb_eval(m, &est, samples[i].P, samples[i].O);
        double diff = (double)pred / (double)ZSB_EVAL_SCALE - (double)samples[i].target_stones;
        se += diff * diff;
    }
    return sqrt(se / (double)(n > 0 ? n : 1));
}

/* ============================================================================
 * Parallel Hogwild AdaGrad for Stage 1 (Linear Zebra Pattern Table)
 * ============================================================================ */

typedef struct {
    const TrainSample *train;
    size_t start;
    size_t end;
    float *w_pat, *g2_pat;
    float *w_mob, *g2_mob;
    float *w_disc, *g2_disc;
    float *w_bias, *g2_bias;
    float lr;
    float l2;
    double se_out;
} LinWorkerArg;

static void *lin_worker_fn(void *argp) {
    LinWorkerArg *a = (LinWorkerArg *)argp;
    const float eps = 1e-3f;
    const float lr = a->lr;
    const float l2 = a->l2;
    double se = 0.0;

    for (size_t i = a->start; i < a->end; i++) {
        uint32_t idx[ZSB_NUM_PAT_INST];
        int st, mob_i, disc_i, mm, om, md, cd;
        extract_features(&a->train[i], idx, &st, &mob_i, &disc_i, &mm, &om, &md, &cd);

        float *wp = a->w_pat  + (size_t)st * ZSB_PAT_TABLE_SIZE;
        float *gp = a->g2_pat + (size_t)st * ZSB_PAT_TABLE_SIZE;
        float pred = a->w_bias[st] + a->w_mob[st * 128 + mob_i] + a->w_disc[st * 129 + disc_i];
        for (int k = 0; k < ZSB_NUM_PAT_INST; k++) {
            pred += wp[zsb_pat_offset[zsb_pat_type[k]] + idx[k]];
        }

        float err = pred - (float)a->train[i].target_stones;
        se += (double)err * (double)err;
        float g = clampf(err, -20.0f, 20.0f);

        a->g2_bias[st] += g * g;
        a->w_bias[st]  -= lr * g / sqrtf(a->g2_bias[st] + eps);

        int mi = st * 128 + mob_i;
        a->g2_mob[mi] += g * g;
        a->w_mob[mi]  -= lr * (g + l2 * a->w_mob[mi]) / sqrtf(a->g2_mob[mi] + eps);

        int di = st * 129 + disc_i;
        a->g2_disc[di] += g * g;
        a->w_disc[di]  -= lr * (g + l2 * a->w_disc[di]) / sqrtf(a->g2_disc[di] + eps);

        for (int k = 0; k < ZSB_NUM_PAT_INST; k++) {
            uint32_t off = zsb_pat_offset[zsb_pat_type[k]] + idx[k];
            float gk = g + l2 * wp[off];
            gp[off] += gk * gk;
            wp[off] -= lr * gk / sqrtf(gp[off] + eps);
        }
    }
    a->se_out = se;
    return NULL;
}

static void quantize_linear(EvalModel *m, const float *w_pat, const float *w_mob,
                            const float *w_disc, const float *w_bias) {
    for (int st = 0; st < ZSB_NUM_STAGES; st++) {
        m->bias[st] = (int16_t)clampf(w_bias[st] * ZSB_EVAL_SCALE, -32000, 32000);
        for (int k = 0; k < 128; k++)
            m->mob_w[st][k] = (int16_t)clampf(w_mob[st * 128 + k] * ZSB_EVAL_SCALE, -32000, 32000);
        for (int k = 0; k < 129; k++)
            m->disc_w[st][k] = (int16_t)clampf(w_disc[st * 129 + k] * ZSB_EVAL_SCALE, -32000, 32000);
        const float *wp = w_pat + (size_t)st * ZSB_PAT_TABLE_SIZE;
        for (uint32_t k = 0; k < ZSB_PAT_TABLE_SIZE; k++) {
            m->pat_w[st][k] = (int16_t)clampf(wp[k] * ZSB_EVAL_SCALE, -32000, 32000);
        }
    }
}

static void quantize_embed(EvalModel *m, const float *f_emb, const float *f_w1,
                           const float *f_b1, const float *f_w2, const float *f_b2,
                           const float f_fm_w[ZSB_EMB_STAGES][ZSB_EMB_DIM],
                           const float f_fm_b[ZSB_EMB_STAGES]) {
    for (int es = 0; es < ZSB_EMB_STAGES; es++) {
        const float *eb = f_emb + (size_t)es * ZSB_PAT_TABLE_SIZE * ZSB_EMB_DIM;
        for (uint32_t k = 0; k < ZSB_PAT_TABLE_SIZE; k++) {
            for (int d = 0; d < ZSB_EMB_DIM; d++) {
                m->emb[es][k][d] = (int8_t)clampf(eb[k * ZSB_EMB_DIM + d] * 63.0f, -127.0f, 127.0f);
            }
        }
        const float *w1 = f_w1 + (size_t)es * ZSB_MLP_HIDDEN * ZSB_MLP_IN;
        const float *b1 = f_b1 + (size_t)es * ZSB_MLP_HIDDEN;
        const float *w2 = f_w2 + (size_t)es * ZSB_MLP_HIDDEN;
        for (int hh = 0; hh < ZSB_MLP_HIDDEN; hh++) {
            int32_t wsum = 0;
            for (int k = 0; k < ZSB_MLP_IN; k++) {
                int8_t wq = (int8_t)clampf(w1[hh * ZSB_MLP_IN + k] * 63.0f, -127.0f, 127.0f);
                m->mlp_w1[es][hh][k] = wq;
                wsum += wq;
            }
            int32_t unshifted = m->mlp_w1[es][hh][44] + m->mlp_w1[es][hh][45] + m->mlp_w1[es][hh][46];
            m->mlp_b1[es][hh] = (int32_t)(b1[hh] * 4032.0f) - 64 * (wsum - unshifted);
            m->mlp_w2[es][hh] = (int16_t)clampf(w2[hh] * 260.0f, -32000.0f, 32000.0f);
        }
        m->mlp_b2[es] = (int32_t)(f_b2[es] * 8192.0f);
        m->fm_bias[es] = (int32_t)(f_fm_b[es] * 128.0f);
        for (int d = 0; d < ZSB_EMB_DIM; d++) {
            m->fm_w[es][d] = (int32_t)(f_fm_w[es][d] * 33.0f);
        }
    }
    m->has_embed = 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Usage:\n");
        printf("  %s --convert-games <games.txt> <dataset.bin> [max_samples]\n", argv[0]);
        printf("  %s --convert-egaroucid <dir> <dataset.bin> [max_samples]\n", argv[0]);
        printf("  %s <dataset.bin> <out_model.bin> [epochs_lin=5] [epochs_emb=3] [max_samples=0] [threads=4]\n", argv[0]);
        return 1;
    }

    zsb_bitboard_init();
    zsb_eval_init_tables();

    if (strcmp(argv[1], "--convert-games") == 0 && argc >= 4) {
        size_t max_s = (argc >= 5) ? (size_t)atol(argv[4]) : 1000000;
        TrainSample *arr = NULL;
        size_t n = load_games_txt(argv[2], &arr, max_s);
        if (n == 0) return 1;
        printf("Loaded %zu positions from %s -> saving to %s\n", n, argv[2], argv[3]);
        save_bin(argv[3], arr, n);
        free(arr);
        return 0;
    }

    if (strcmp(argv[1], "--convert-egaroucid") == 0 && argc >= 4) {
        size_t max_s = (argc >= 5) ? (size_t)atol(argv[4]) : 0;
        size_t n = convert_egaroucid_dir(argv[2], argv[3], max_s);
        if (n == 0) return 1;
        printf("Done! Total Egaroucid positions written: %zu\n", n);
        return 0;
    }

    const char *data_path = argv[1];
    const char *out_path  = argv[2];
    int epochs_lin = (argc >= 4) ? atoi(argv[3]) : 5;
    int epochs_emb = (argc >= 5) ? atoi(argv[4]) : 3;
    size_t max_s   = (argc >= 6) ? (size_t)atol(argv[5]) : 0;
    int nthreads   = (argc >= 7) ? atoi(argv[6]) : 4;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    TrainSample *all = NULL;
    size_t n_all = load_bin(data_path, &all, max_s);
    if (n_all < 1000) {
        fprintf(stderr, "Dataset too small or unreadable: %zu samples\n", n_all);
        return 1;
    }

    /* Deterministic shuffle before split */
    uint64_t rng = 0xdeadbeefcafebabeULL;
    for (size_t i = n_all - 1; i > 0; i--) {
        size_t j = (size_t)(splitmix_rng(&rng) % (uint64_t)(i + 1));
        TrainSample tmp = all[i]; all[i] = all[j]; all[j] = tmp;
    }

    size_t n_val = n_all / 20;
    if (n_val > 100000) n_val = 100000;
    size_t n_train = n_all - n_val;
    TrainSample *train = all;
    TrainSample *val   = all + n_train;
    printf("Dataset: %zu total (%zu train, %zu val, %d threads)\n", n_all, n_train, n_val, nthreads);

    EvalModel *m = zsb_eval_alloc();
    memset(m, 0, sizeof(*m));
    m->loaded = 1;

    /* ========================================================================
     * Stage 1: Linear Zebra Pattern Table (4-thread Hogwild AdaGrad)
     * ======================================================================== */
    size_t lin_sz = (size_t)ZSB_NUM_STAGES * ZSB_PAT_TABLE_SIZE;
    float *w_pat  = (float *)calloc(lin_sz, sizeof(float));
    float *g2_pat = (float *)calloc(lin_sz, sizeof(float));
    float *w_mob  = (float *)calloc(ZSB_NUM_STAGES * 128, sizeof(float));
    float *g2_mob = (float *)calloc(ZSB_NUM_STAGES * 128, sizeof(float));
    float *w_disc = (float *)calloc(ZSB_NUM_STAGES * 129, sizeof(float));
    float *g2_disc= (float *)calloc(ZSB_NUM_STAGES * 129, sizeof(float));
    float *w_bias = (float *)calloc(ZSB_NUM_STAGES, sizeof(float));
    float *g2_bias= (float *)calloc(ZSB_NUM_STAGES, sizeof(float));

    const float lr_lin_0 = 0.25f;
    const float l2_lin   = (n_train > 2000000) ? 0.0005f : 0.003f;

    int16_t *best_pat_w  = (int16_t *)malloc(sizeof(m->pat_w));
    int16_t *best_mob_w  = (int16_t *)malloc(sizeof(m->mob_w));
    int16_t *best_disc_w = (int16_t *)malloc(sizeof(m->disc_w));
    int16_t *best_bias   = (int16_t *)malloc(sizeof(m->bias));
    double best_lin_rmse = 1e9;

    printf("Training Stage 1: Linear Zebra Pattern Table (%d epochs, %d threads, l2=%.5f)...\n",
           epochs_lin, nthreads, l2_lin);
    double t0 = zsb_now_sec();

    for (int ep = 1; ep <= epochs_lin; ep++) {
        float lr = lr_lin_0 / (1.0f + 0.15f * (float)(ep - 1));
        pthread_t th[16];
        LinWorkerArg args[16];
        size_t chunk = n_train / (size_t)nthreads;
        for (int t = 0; t < nthreads; t++) {
            args[t].train   = train;
            args[t].start   = (size_t)t * chunk;
            args[t].end     = (t == nthreads - 1) ? n_train : (size_t)(t + 1) * chunk;
            args[t].w_pat   = w_pat;  args[t].g2_pat  = g2_pat;
            args[t].w_mob   = w_mob;  args[t].g2_mob  = g2_mob;
            args[t].w_disc  = w_disc; args[t].g2_disc = g2_disc;
            args[t].w_bias  = w_bias; args[t].g2_bias = g2_bias;
            args[t].lr      = lr;
            args[t].l2      = l2_lin;
            args[t].se_out  = 0.0;
            pthread_create(&th[t], NULL, lin_worker_fn, &args[t]);
        }
        double tr_se = 0.0;
        for (int t = 0; t < nthreads; t++) {
            pthread_join(th[t], NULL);
            tr_se += args[t].se_out;
        }

        quantize_linear(m, w_pat, w_mob, w_disc, w_bias);
        m->has_embed = 0;
        m->mode = ZSB_EVAL_MODE_LINEAR;
        double val_rmse = eval_model_rmse(m, val, n_val);
        if (val_rmse < best_lin_rmse) {
            best_lin_rmse = val_rmse;
            memcpy(best_pat_w,  m->pat_w,  sizeof(m->pat_w));
            memcpy(best_mob_w,  m->mob_w,  sizeof(m->mob_w));
            memcpy(best_disc_w, m->disc_w, sizeof(m->disc_w));
            memcpy(best_bias,   m->bias,   sizeof(m->bias));
        }
        printf("  [Linear] ep %2d/%d  lr=%.3f  train_rmse=%.3f  val_rmse=%.3f stones  (best=%.3f, %.1fs)\n",
               ep, epochs_lin, lr, sqrt(tr_se / (double)n_train), val_rmse, best_lin_rmse, zsb_now_sec() - t0);
        fflush(stdout);
    }

    memcpy(m->pat_w,  best_pat_w,  sizeof(m->pat_w));
    memcpy(m->mob_w,  best_mob_w,  sizeof(m->mob_w));
    memcpy(m->disc_w, best_disc_w, sizeof(m->disc_w));
    memcpy(m->bias,   best_bias,   sizeof(m->bias));
    free(best_pat_w); free(best_mob_w); free(best_disc_w); free(best_bias);
    free(w_pat); free(g2_pat); free(w_mob); free(g2_mob);
    free(w_disc); free(g2_disc); free(w_bias); free(g2_bias);

    /* ========================================================================
     * Stage 2: Z-Embed 4-dim Embeddings + Quantized MLP (48 -> 32 -> 1) & FM
     * (Subsample up to 4M positions for fast nonlinear residual refinement)
     * ======================================================================== */
    size_t n_emb_tr = n_train;
    if (n_emb_tr > 12000000) n_emb_tr = 12000000;

    size_t emb_sz = (size_t)ZSB_EMB_STAGES * ZSB_PAT_TABLE_SIZE * ZSB_EMB_DIM;
    float *f_emb  = (float *)malloc(emb_sz * sizeof(float));
    float *f_w1   = (float *)malloc((size_t)ZSB_EMB_STAGES * ZSB_MLP_HIDDEN * ZSB_MLP_IN * sizeof(float));
    float *f_b1   = (float *)calloc((size_t)ZSB_EMB_STAGES * ZSB_MLP_HIDDEN, sizeof(float));
    float *f_w2   = (float *)malloc((size_t)ZSB_EMB_STAGES * ZSB_MLP_HIDDEN * sizeof(float));
    float *f_b2   = (float *)calloc((size_t)ZSB_EMB_STAGES, sizeof(float));

    for (size_t i = 0; i < emb_sz; i++) f_emb[i] = (randf(&rng) - 0.5f) * 0.25f;
    for (size_t i = 0; i < (size_t)ZSB_EMB_STAGES * ZSB_MLP_HIDDEN * ZSB_MLP_IN; i++)
        f_w1[i] = (randf(&rng) - 0.5f) * 0.25f;
    for (size_t i = 0; i < (size_t)ZSB_EMB_STAGES * ZSB_MLP_HIDDEN; i++)
        f_w2[i] = (randf(&rng) - 0.5f) * 0.15f;

    float f_fm_w[ZSB_EMB_STAGES][ZSB_EMB_DIM];
    float f_fm_b[ZSB_EMB_STAGES];
    memset(f_fm_w, 0, sizeof(f_fm_w));
    memset(f_fm_b, 0, sizeof(f_fm_b));

    /* Checkpoints for best MLP & FM */
    int8_t  *best_emb    = (int8_t *)malloc(sizeof(m->emb));
    int8_t  *best_mlp_w1 = (int8_t *)malloc(sizeof(m->mlp_w1));
    int32_t *best_mlp_b1 = (int32_t *)malloc(sizeof(m->mlp_b1));
    int16_t *best_mlp_w2 = (int16_t *)malloc(sizeof(m->mlp_w2));
    int32_t *best_mlp_b2 = (int32_t *)malloc(sizeof(m->mlp_b2));
    int32_t  best_fm_w[ZSB_EMB_STAGES][ZSB_EMB_DIM];
    int32_t  best_fm_b[ZSB_EMB_STAGES];
    memset(best_fm_w, 0, sizeof(best_fm_w));
    memset(best_fm_b, 0, sizeof(best_fm_b));
    double best_mlp_rmse = best_lin_rmse;
    double best_fm_rmse  = best_lin_rmse;

    printf("Training Stage 2: Z-Embed 4-dim + Quantized MLP (48->32->1) (%d epochs, %zu residual samples)...\n",
           epochs_emb, n_emb_tr);
    t0 = zsb_now_sec();

    for (int ep = 1; ep <= epochs_emb; ep++) {
        float lr_mlp = 0.0018f / (1.0f + 0.3f * (float)(ep - 1));
        float lr_emb = 0.0035f / (1.0f + 0.3f * (float)(ep - 1));
        double tr_se = 0.0;

        for (size_t i = 0; i < n_emb_tr; i++) {
            uint32_t idx[ZSB_NUM_PAT_INST];
            int st, mob_i, disc_i, mm, om, md, cd;
            extract_features(&train[i], idx, &st, &mob_i, &disc_i, &mm, &om, &md, &cd);

            /* On-the-fly residual from best quantized Linear model */
            const int16_t *pw = m->pat_w[st];
            int lin_s = m->bias[st] + m->mob_w[st][mob_i] + m->disc_w[st][disc_i];
            for (int k = 0; k < ZSB_NUM_PAT_INST; k++) {
                lin_s += pw[zsb_pat_offset[zsb_pat_type[k]] + idx[k]];
            }
            float resid = (float)train[i].target_stones - (float)lin_s / (float)ZSB_EVAL_SCALE;

            int es = st / (ZSB_NUM_STAGES / ZSB_EMB_STAGES);
            if (es >= ZSB_EMB_STAGES) es = ZSB_EMB_STAGES - 1;

            float x[44];
            memset(x, 0, sizeof(x));
            float *eb = f_emb + (size_t)es * ZSB_PAT_TABLE_SIZE * ZSB_EMB_DIM;
            for (int k = 0; k < ZSB_NUM_PAT_INST; k++) {
                int t = zsb_pat_type[k];
                const float *ev = eb + (size_t)(zsb_pat_offset[t] + idx[k]) * ZSB_EMB_DIM;
                x[t * 4 + 0] += ev[0];
                x[t * 4 + 1] += ev[1];
                x[t * 4 + 2] += ev[2];
                x[t * 4 + 3] += ev[3];
            }

            float x_raw[ZSB_MLP_IN];
            for (int k = 0; k < 44; k++) x_raw[k] = clampf(x[k] * 0.5f, -1.0f, 1.0f);
            x_raw[44] = clampf((float)mm * 4.0f / 127.0f, 0.0f, 1.0f);
            x_raw[45] = clampf((float)om * 4.0f / 127.0f, 0.0f, 1.0f);
            x_raw[46] = clampf((float)md * 2.0f / 127.0f, 0.0f, 1.0f);
            x_raw[47] = clampf((float)cd * 12.0f / 64.0f, -1.0f, 1.0f);

            float *w1 = f_w1 + (size_t)es * ZSB_MLP_HIDDEN * ZSB_MLP_IN;
            float *b1 = f_b1 + (size_t)es * ZSB_MLP_HIDDEN;
            float *w2 = f_w2 + (size_t)es * ZSB_MLP_HIDDEN;

            float h[ZSB_MLP_HIDDEN];
            float out = f_b2[es];
            for (int hh = 0; hh < ZSB_MLP_HIDDEN; hh++) {
                float acc = b1[hh];
                const float *wh = w1 + hh * ZSB_MLP_IN;
                for (int k = 0; k < ZSB_MLP_IN; k++) acc += wh[k] * x_raw[k];
                h[hh] = (acc > 0.0f) ? (acc < 4.0f ? acc : 4.0f) : 0.0f;
                out += h[hh] * w2[hh];
            }

            float err = out - resid;
            tr_se += (double)err * (double)err;
            float g = clampf(err, -12.0f, 12.0f);

            float dx[44];
            memset(dx, 0, sizeof(dx));

            f_b2[es] -= lr_mlp * g;
            for (int hh = 0; hh < ZSB_MLP_HIDDEN; hh++) {
                float old_w2 = w2[hh];
                w2[hh] -= lr_mlp * (g * h[hh] + 1e-4f * old_w2);
                if (h[hh] > 0.0f && h[hh] < 4.0f) {
                    float gh = g * old_w2;
                    b1[hh] -= lr_mlp * gh;
                    float *wh = w1 + hh * ZSB_MLP_IN;
                    for (int k = 0; k < ZSB_MLP_IN; k++) {
                        if (k < 44 && x[k] > -2.0f && x[k] < 2.0f)
                            dx[k] += gh * wh[k] * 0.5f;
                        wh[k] -= lr_mlp * (gh * x_raw[k] + 1e-4f * wh[k]);
                    }
                }
            }

            for (int k = 0; k < ZSB_NUM_PAT_INST; k++) {
                int t = zsb_pat_type[k];
                float *ev = eb + (size_t)(zsb_pat_offset[t] + idx[k]) * ZSB_EMB_DIM;
                ev[0] = clampf(ev[0] - lr_emb * dx[t * 4 + 0], -2.0f, 2.0f);
                ev[1] = clampf(ev[1] - lr_emb * dx[t * 4 + 1], -2.0f, 2.0f);
                ev[2] = clampf(ev[2] - lr_emb * dx[t * 4 + 2], -2.0f, 2.0f);
                ev[3] = clampf(ev[3] - lr_emb * dx[t * 4 + 3], -2.0f, 2.0f);
            }

            float sv[ZSB_EMB_DIM] = {0}, sq[ZSB_EMB_DIM] = {0};
            for (int k = 0; k < ZSB_NUM_PAT_INST; k++) {
                int t = zsb_pat_type[k];
                const float *ev = eb + (size_t)(zsb_pat_offset[t] + idx[k]) * ZSB_EMB_DIM;
                for (int d = 0; d < ZSB_EMB_DIM; d++) {
                    sv[d] += ev[d];
                    sq[d] += ev[d] * ev[d];
                }
            }
            float fm_out = f_fm_b[es];
            float inter[ZSB_EMB_DIM];
            for (int d = 0; d < ZSB_EMB_DIM; d++) {
                inter[d] = 0.5f * (sv[d] * sv[d] - sq[d]);
                fm_out += inter[d] * f_fm_w[es][d];
            }
            float fm_g = clampf(fm_out - resid, -12.0f, 12.0f);
            f_fm_b[es] -= 0.0002f * fm_g;
            for (int d = 0; d < ZSB_EMB_DIM; d++) {
                f_fm_w[es][d] -= 0.00001f * (fm_g * inter[d] + 1e-2f * f_fm_w[es][d]);
            }
        }

        quantize_embed(m, f_emb, f_w1, f_b1, f_w2, f_b2, f_fm_w, f_fm_b);

        m->mode = ZSB_EVAL_MODE_MLP;
        double rmse_mlp = eval_model_rmse(m, val, n_val);
        m->mode = ZSB_EVAL_MODE_FM;
        double rmse_fm  = eval_model_rmse(m, val, n_val);

        if (rmse_mlp < best_mlp_rmse) {
            best_mlp_rmse = rmse_mlp;
            memcpy(best_emb,    m->emb,    sizeof(m->emb));
            memcpy(best_mlp_w1, m->mlp_w1, sizeof(m->mlp_w1));
            memcpy(best_mlp_b1, m->mlp_b1, sizeof(m->mlp_b1));
            memcpy(best_mlp_w2, m->mlp_w2, sizeof(m->mlp_w2));
            memcpy(best_mlp_b2, m->mlp_b2, sizeof(m->mlp_b2));
        }
        if (rmse_fm < best_fm_rmse) {
            best_fm_rmse = rmse_fm;
            memcpy(best_fm_w, m->fm_w, sizeof(m->fm_w));
            memcpy(best_fm_b, m->fm_bias, sizeof(m->fm_bias));
        }
        printf("  [Z-Embed] ep %2d/%d  resid_rmse=%.3f  val_FM=%.3f (best=%.3f)  val_MLP=%.3f (best=%.3f)  (%.1fs)\n",
               ep, epochs_emb, sqrt(tr_se / (double)n_emb_tr),
               rmse_fm, best_fm_rmse, rmse_mlp, best_mlp_rmse, zsb_now_sec() - t0);
        fflush(stdout);
    }

    /* Restore best validated MLP & FM checkpoints */
    if (best_mlp_rmse < best_lin_rmse) {
        memcpy(m->emb,    best_emb,    sizeof(m->emb));
        memcpy(m->mlp_w1, best_mlp_w1, sizeof(m->mlp_w1));
        memcpy(m->mlp_b1, best_mlp_b1, sizeof(m->mlp_b1));
        memcpy(m->mlp_w2, best_mlp_w2, sizeof(m->mlp_w2));
        memcpy(m->mlp_b2, best_mlp_b2, sizeof(m->mlp_b2));
    }
    memcpy(m->fm_w,    best_fm_w, sizeof(m->fm_w));
    memcpy(m->fm_bias, best_fm_b, sizeof(m->fm_bias));
    m->has_embed = 1;

    printf("\n=== Best Validation RMSE (lower is better) ===\n");
    printf("  Linear (Zebra classic):  %.4f stones\n", best_lin_rmse);
    printf("  Linear + FM embedding:   %.4f stones\n", best_fm_rmse);
    printf("  Linear + Z-Embed MLP:    %.4f stones\n", best_mlp_rmse);

    if (best_mlp_rmse <= best_fm_rmse && best_mlp_rmse <= best_lin_rmse) m->mode = ZSB_EVAL_MODE_MLP;
    else if (best_fm_rmse <= best_lin_rmse) m->mode = ZSB_EVAL_MODE_FM;
    else m->mode = ZSB_EVAL_MODE_LINEAR;

    printf("Saving best model to %s (default mode=%d)...\n", out_path, (int)m->mode);
    if (!zsb_eval_save(m, out_path)) {
        fprintf(stderr, "Failed to save model!\n");
        return 1;
    }

    free(best_emb); free(best_mlp_w1); free(best_mlp_b1); free(best_mlp_w2); free(best_mlp_b2);
    free(f_emb); free(f_w1); free(f_b1); free(f_w2); free(f_b2);
    zsb_eval_free(m);
    free(all);
    return 0;
}
