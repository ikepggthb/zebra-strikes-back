/*
   File:       globals.c

   Created:    June 30, 1997

   Modified:   October 30, 2001

   Author:     Gunnar Andersson (gunnar@radagast.se)

   Contents:   Global state variables.
*/



#include "globals.h"


/* Global variables — [ZSB] per-thread for Lazy SMP */

ZSB_TLS int pv[MAX_SEARCH_DEPTH][MAX_SEARCH_DEPTH];
ZSB_TLS int pv_depth[MAX_SEARCH_DEPTH];
ZSB_TLS int score_sheet_row;
ZSB_TLS int piece_count[3][MAX_SEARCH_DEPTH];
ZSB_TLS int black_moves[60];
ZSB_TLS int white_moves[60];
ZSB_TLS Board board;
