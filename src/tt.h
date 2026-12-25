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
 * File: tt.h
 * Lock-free 4-way set-associative shared transposition table (XOR-keyed,
 * zero CAS/seqlock contention) with dual lower/upper bounds and selectivity
 * level tracking for sound cross-thread beta-cutoff propagation.
 *
 * Also provides a tiny zero-contention thread-local TT for low-empty endgame.
 */

#ifndef ZSB_TT_H
#define ZSB_TT_H

#include "platform.h"
#include "bitboard.h"

#define ZSB_TT_WAYS       4
#define ZSB_TT_SCORE_MIN  (-32000)
#define ZSB_TT_SCORE_MAX  ( 32000)

/* Unpacked TT entry returned by tt_probe */
typedef struct {
    int16_t lower;
    int16_t upper;
    uint8_t depth;
    uint8_t selectivity;  /* 0 = 100% exact, 1..9 = Zebra MPC selectivity */
    uint8_t move;         /* 0..63, or ZSB_NO_MOVE */
    uint8_t gen;          /* generation counter (0..255) */
} TTEntry;

/* Raw 16-byte atomic slot (4 slots = 64-byte cache line) */
typedef struct {
    _Atomic uint64_t key_xor_data;
    _Atomic uint64_t data;
} TTSlot;

typedef struct {
    ZSB_ALIGN(64) TTSlot slot[ZSB_TT_WAYS];
} TTBucket;

typedef struct {
    TTBucket *buckets;
    size_t    num_buckets;  /* power of 2 */
    size_t    mask;         /* num_buckets - 1 */
    uint8_t   gen;          /* current search generation */
} TransTable;

/* Pack / unpack TT data into 64 bits:
 *  bits  0..15: lower (int16_t)
 *  bits 16..31: upper (int16_t)
 *  bits 32..39: depth (uint8_t)
 *  bits 40..47: selectivity (uint8_t)
 *  bits 48..55: move (uint8_t)
 *  bits 56..63: gen (uint8_t)
 */
ZSB_INLINE uint64_t zsb_tt_pack(int16_t lower, int16_t upper, uint8_t depth,
                                uint8_t sel, uint8_t move, uint8_t gen) {
    return ((uint64_t)(uint16_t)lower) |
           (((uint64_t)(uint16_t)upper) << 16) |
           (((uint64_t)depth) << 32) |
           (((uint64_t)sel) << 40) |
           (((uint64_t)move) << 48) |
           (((uint64_t)gen) << 56);
}

ZSB_INLINE TTEntry zsb_tt_unpack(uint64_t d) {
    TTEntry e;
    e.lower       = (int16_t)(d & 0xffffu);
    e.upper       = (int16_t)((d >> 16) & 0xffffu);
    e.depth       = (uint8_t)((d >> 32) & 0xffu);
    e.selectivity = (uint8_t)((d >> 40) & 0xffu);
    e.move        = (uint8_t)((d >> 48) & 0xffu);
    e.gen         = (uint8_t)((d >> 56) & 0xffu);
    return e;
}

/* Allocate/free/clear shared TT (size_mb will be rounded down to power-of-2 buckets) */
bool zsb_tt_init(TransTable *tt, size_t size_mb);
void zsb_tt_free(TransTable *tt);
void zsb_tt_clear(TransTable *tt);
void zsb_tt_new_search(TransTable *tt);

/* Lock-free probe: returns true on hit and fills *out */
ZSB_INLINE bool zsb_tt_probe(const TransTable *tt, uint64_t key, TTEntry *out) {
    const TTBucket *b = &tt->buckets[key & tt->mask];
    for (int i = 0; i < ZSB_TT_WAYS; i++) {
        uint64_t d  = atomic_load_explicit(&b->slot[i].data, memory_order_relaxed);
        uint64_t kd = atomic_load_explicit(&b->slot[i].key_xor_data, memory_order_relaxed);
        if ((kd ^ d) == key) {
            *out = zsb_tt_unpack(d);
            return true;
        }
    }
    return false;
}

/* Lock-free prefetch of the cache line for a child position */
ZSB_INLINE void zsb_tt_prefetch(const TransTable *tt, uint64_t key) {
    ZSB_PREFETCH(&tt->buckets[key & tt->mask]);
}

/* Lock-free store with dual-bound merging and replacement policy */
void zsb_tt_store(TransTable *tt, uint64_t key, int16_t lower, int16_t upper,
                  uint8_t depth, uint8_t sel, uint8_t move);

/* Thread-local endgame TT (for empties 6..9, zero atomic overhead) */
#define ZSB_LTT_LAYERS  6   /* empties 6..11 */
#define ZSB_LTT_BASE    6
#define ZSB_LTT_SIZE    4096
#define ZSB_LTT_MASK    (ZSB_LTT_SIZE - 1)

typedef struct {
    uint64_t key;
    int8_t   lower;
    int8_t   upper;
    uint8_t  move;
    uint8_t  valid;
} LTTEntry;

typedef struct {
    LTTEntry entries[ZSB_LTT_LAYERS][ZSB_LTT_SIZE];
} LocalTT;

void zsb_ltt_clear(LocalTT *ltt);

ZSB_INLINE bool zsb_ltt_probe(const LocalTT *ltt, int empties, uint64_t key, LTTEntry *out) {
    const LTTEntry *e = &ltt->entries[empties - ZSB_LTT_BASE][key & ZSB_LTT_MASK];
    if (e->valid && e->key == key) {
        *out = *e;
        return true;
    }
    return false;
}

ZSB_INLINE void zsb_ltt_store(LocalTT *ltt, int empties, uint64_t key,
                              int8_t lower, int8_t upper, uint8_t move) {
    LTTEntry *e = &ltt->entries[empties - ZSB_LTT_BASE][key & ZSB_LTT_MASK];
    if (e->valid && e->key == key) {
        if (lower > e->lower) e->lower = lower;
        if (upper < e->upper) e->upper = upper;
        if (move < 64) e->move = move;
    } else {
        e->key   = key;
        e->lower = lower;
        e->upper = upper;
        e->move  = move;
        e->valid = 1;
    }
}

#endif /* ZSB_TT_H */
