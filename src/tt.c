/*
   File:          tt.c

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] Implementation of lock-free 4-way XOR-keyed shared TT
                  and thread-local endgame TT.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#include "tt.h"
#include <stdlib.h>
#include <string.h>

/*
   ZSB_TT_INIT
   [ZSB] Allocates a 64-byte aligned lock-free 4-way transposition table.
   SIZE_MB is rounded down to the largest power-of-two bucket count that fits.
*/

bool
zsb_tt_init( TransTable *tt, size_t size_mb ) {
    size_t bytes = size_mb * 1024ULL * 1024ULL;
    size_t nb = 1024;
    while ( nb * sizeof( TTBucket ) * 2 <= bytes ) {
        nb <<= 1;
    }
    void *ptr = NULL;
    if ( posix_memalign( &ptr, 64, nb * sizeof( TTBucket ) ) != 0 || !ptr ) {
        return false;
    }
    tt->buckets = (TTBucket *)ptr;
    tt->num_buckets = nb;
    tt->mask = nb - 1;
    tt->gen = 1;
    zsb_tt_clear( tt );
    return true;
}



/*
   ZSB_TT_FREE
   [ZSB] Releases memory held by the shared transposition table.
*/

void
zsb_tt_free( TransTable *tt ) {
    free( tt->buckets );
    tt->buckets = NULL;
    tt->num_buckets = 0;
    tt->mask = 0;
}



/*
   ZSB_TT_CLEAR
   [ZSB] Zeroes all transposition table buckets and resets the generation.
*/

void
zsb_tt_clear( TransTable *tt ) {
    if ( tt->buckets ) {
        memset( tt->buckets, 0, tt->num_buckets * sizeof( TTBucket ) );
    }
    tt->gen = 1;
}



/*
   ZSB_TT_NEW_SEARCH
   [ZSB] Advances the search generation counter (wrapping 0 -> 1).
*/

void
zsb_tt_new_search( TransTable *tt ) {
    tt->gen++;
    if ( tt->gen == 0 ) tt->gen = 1;
}



/*
   ZSB_TT_STORE
   [ZSB] Lock-free XOR-keyed store with dual-bound (lower/upper) merging
   and generation/depth/selectivity replacement policy.
*/

void
zsb_tt_store( TransTable *tt, uint64_t key, int16_t lower, int16_t upper,
              uint8_t depth, uint8_t sel, uint8_t move ) {
    TTBucket *b = &tt->buckets[key & tt->mask];
    int replace_idx = 0;
    int worst_score = 0x7fffffff;

    for ( int i = 0; i < ZSB_TT_WAYS; i++ ) {
        uint64_t d  = atomic_load_explicit( &b->slot[i].data, memory_order_relaxed );
        uint64_t kd = atomic_load_explicit( &b->slot[i].key_xor_data, memory_order_relaxed );

        if ( ( kd ^ d ) == key ) {
            TTEntry old = zsb_tt_unpack( d );
            /* Same position: merge bounds if same depth & selectivity,
               or upgrade if strictly deeper or strictly more exact (lower sel). */
            int16_t nl = lower, nu = upper;
            uint8_t nd = depth, ns = sel;
            uint8_t nm = ( move < 64 ) ? move : old.move;

            if ( old.depth == depth && old.selectivity == sel ) {
                if ( old.lower > nl ) nl = old.lower;
                if ( old.upper < nu ) nu = old.upper;
                if ( nl > nu ) {
                    /* Benign race or inconsistency: keep the newer search result */
                    nl = lower;
                    nu = upper;
                }
            } else if ( old.depth > depth || ( old.depth == depth && old.selectivity < sel ) ) {
                /* Don't overwrite a strictly deeper / more exact entry with shallower data */
                if ( old.gen == tt->gen ) {
                    /* Still update move hint if old had none */
                    if ( old.move >= 64 && move < 64 ) {
                        uint64_t ndata = zsb_tt_pack( old.lower, old.upper, old.depth,
                                                      old.selectivity, move, old.gen );
                        atomic_store_explicit( &b->slot[i].data, ndata, memory_order_relaxed );
                        atomic_store_explicit( &b->slot[i].key_xor_data, key ^ ndata, memory_order_relaxed );
                    }
                    return;
                }
            }

            uint64_t ndata = zsb_tt_pack( nl, nu, nd, ns, nm, tt->gen );
            atomic_store_explicit( &b->slot[i].data, ndata, memory_order_relaxed );
            atomic_store_explicit( &b->slot[i].key_xor_data, key ^ ndata, memory_order_relaxed );
            return;
        }

        if ( d == 0 ) {
            replace_idx = i;
            break;
        }

        TTEntry old = zsb_tt_unpack( d );
        /* Replacement value: prefer keeping current-gen, deep, exact entries */
        int age_pen = ( old.gen == tt->gen ) ? 1000 : 0;
        int score = age_pen + (int)old.depth * 16 - (int)old.selectivity * 8;
        if ( score < worst_score ) {
            worst_score = score;
            replace_idx = i;
        }
    }

    uint64_t ndata = zsb_tt_pack( lower, upper, depth, sel, move, tt->gen );
    atomic_store_explicit( &b->slot[replace_idx].data, ndata, memory_order_relaxed );
    atomic_store_explicit( &b->slot[replace_idx].key_xor_data, key ^ ndata, memory_order_relaxed );
}



/*
   ZSB_LTT_CLEAR
   [ZSB] Clears the thread-local endgame transposition table.
*/

void
zsb_ltt_clear( LocalTT *ltt ) {
    memset( ltt, 0, sizeof( LocalTT ) );
}
