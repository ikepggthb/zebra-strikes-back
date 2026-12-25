/*
   File:          zsb_smp.h

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] Lazy SMP driver and OBF benchmark runner for original
                  Zebra's real endgame solver (end.c) using thread-local state
                  and the lock-free 4-way XOR-keyed transposition table.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#ifndef ZSB_SMP_H
#define ZSB_SMP_H

#include <stdint.h>
#include "macros.h"

/* [ZSB] Active Lazy SMP thread count and calling thread ID (0 = main). */
extern int zsb_smp_threads;
extern ZSB_TLS int zsb_thread_id;

/*
   ZSB_SOLVE_OBF_FILE
   [ZSB] Initializes original Zebra + Z-Embed eval and solves all positions
   in an Edax/FFO .obf file using Lazy SMP threads.
*/

int
zsb_solve_obf_file( const char *obf_path,
                    int threads,
                    int hash_bits,
                    const char *eval_path );

#endif  /* ZSB_SMP_H */
