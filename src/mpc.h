/*
   File:          mpc.h

   Created:       March 1, 1998 (original Zebra probcut.h)

   Modified:      December 25, 2026 (Zebra Strikes Back)

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Zebra Strikes Back contributors

   Contents:      [Zebra-derived / ZSB] Multi-ProbCut (MPC) selectivity
                  parameters and cut pairs. Units: 1/128-stone for midgame;
                  stone difference for endgame.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#ifndef ZSB_MPC_H
#define ZSB_MPC_H

#include "platform.h"

/* Selectivity level: 0 = 100% exact (no cut), 1..5 = progressively narrower */
#define ZSB_MAX_SEL 5

/* Normal-distribution z-thresholds matching Zebra's selectivity ladder */
static const double zsb_mpc_z[ZSB_MAX_SEL + 1] = {
    100.0,  /* 0: 100% exact (disabled) */
    2.58,   /* 1: 99% */
    2.33,   /* 2: 98% */
    1.96,   /* 3: 95% */
    1.64,   /* 4: 90% */
    1.37    /* 5: 83% */
};

/* Default midgame MPC regression parameters (in stone units; scaled by 128).
 * sigma(d, s) = base_sigma + slope * (d - s) * (stage_factor)
 * Calibrated/updatable at runtime via --calibrate-mpc. */
typedef struct {
    double bias[ZSB_MAX_SEL + 1];
    double mid_sigma_base;
    double mid_sigma_per_ply;
    double end_sigma_base;
    double end_sigma_per_empty;
    int    enabled;
} MPCParams;

extern MPCParams zsb_mpc_params;

void zsb_mpc_init_defaults(void);

ZSB_INLINE int zsb_mpc_shallow_depth(int depth) {
    if (depth >= 12) return depth - 4;
    if (depth >= 8)  return depth - 4;
    if (depth >= 4)  return depth - 2;
    return -1;
}

ZSB_INLINE int zsb_mpc_end_shallow(int empties) {
    if (empties >= 22) return 4;
    if (empties >= 18) return 3;
    if (empties >= 15) return 2;
    return -1;
}

ZSB_INLINE int zsb_mpc_mid_window(int depth, int shallow, int sel) {
    if (sel <= 0 || sel > ZSB_MAX_SEL) return 0;
    double sigma = zsb_mpc_params.mid_sigma_base +
                   zsb_mpc_params.mid_sigma_per_ply * (double)(depth - shallow);
    return (int)(zsb_mpc_z[sel] * sigma * 128.0);
}

ZSB_INLINE int zsb_mpc_end_window(int empties, int shallow, int sel) {
    if (sel <= 0 || sel > ZSB_MAX_SEL) return 0;
    double sigma = zsb_mpc_params.end_sigma_base +
                   zsb_mpc_params.end_sigma_per_empty * (double)(empties - shallow);
    return (int)(zsb_mpc_z[sel] * sigma + 0.5);
}

#endif /* ZSB_MPC_H */
