/*
   File:          zsb_smp.h

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] Persistent thread-pool multi-level YBWC (Young Brothers
                  Wait Concept) work-sharing driver and OBF benchmark runner for
                  original Zebra's endgame solver (end.c).

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#ifndef ZSB_SMP_H
#define ZSB_SMP_H

#include <stdatomic.h>
#include <stdint.h>
#include "bitboard.h"
#include "macros.h"

/* [ZSB] Active thread count, calling thread ID (0 = main), and idle worker count. */
extern int zsb_smp_threads;
extern ZSB_TLS int zsb_thread_id;
extern _Atomic int zsb_idle_workers;

/* [ZSB] Initializes thread-local end_move_list and region_parity from board. */
void
zsb_prepare_end_state( const int *src_board );

/* [ZSB] Public trampoline into end.c's static end_tree_search() for YBWC workers. */
int
zsb_end_tree_search_child( int level,
                           int max_depth,
                           BitBoard my_bits,
                           BitBoard opp_bits,
                           int side_to_move,
                           int alpha,
                           int beta,
                           int selectivity,
                           int *selective_cutoff,
                           int void_legal );

/*
   ZSB_YBWC_SPLIT
   [ZSB] Splits remaining sibling moves across idle persistent worker threads
   after the first (PV) move has populated alpha and the shared lock-free TT.
   Returns 1 if a split was performed (caller should return *io_best),
   or 0 if no workers were idle (caller proceeds sequentially).
*/

int
zsb_ybwc_split( const int *node_board,
                int side_to_move,
                int level,
                int exp_depth,
                int remains,
                BitBoard my_bits,
                BitBoard opp_bits,
                int alpha,
                int beta,
                int selectivity,
                int use_hash,
                const int *rem_moves,
                int rem_count,
                int *io_best,
                int *io_best_move,
                int *io_sel_cut );

/*
   ZSB_SOLVE_OBF_FILE
   [ZSB] Initializes original Zebra + Z-Embed eval and solves all positions
   in an Edax/FFO .obf file using multi-level YBWC threads.
*/

int
zsb_solve_obf_file( const char *obf_path,
                    int threads,
                    int hash_bits,
                    const char *eval_path );

#endif  /* ZSB_SMP_H */
