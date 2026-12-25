/*
   File:          zsb_simd.c

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] Initialization of coordinate maps and AVX2/BMI2
                  line-flip & last-flip tables.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#include "zsb_simd.h"
#include <string.h>

int8_t zsb_sq_to_64[100];
int8_t zsb_sq_from_64[64];

uint64_t zsb_line_flip_mask[64][4];
#if ZSB_HAS_AVX2
ZSB_ALIGN(32) uint64_t zsb_flip_mask_avx2[64][4];
#endif
#if ZSB_HAS_BMI2
uint64_t zsb_bmi2_line_mask[64][4];
uint8_t  zsb_bmi2_line_pos[64][4];
uint8_t  zsb_bmi2_flip_tbl[8][256][64];
uint8_t  zsb_bmi2_last_flip_tbl[8][256];
#endif



/*
   ZSB_LINE_FLIPS_1D
   [ZSB] Computes flipped bits on an 8-bit line when playing at pos.
*/

static uint8_t
zsb_line_flips_1d( int pos, int len, uint8_t o_line, uint8_t p_line ) {
  uint8_t fl = 0;
  int i;

  /* Scan left */
  uint8_t cand = 0;
  for ( i = pos - 1; i >= 0; i-- ) {
    if ( o_line & (1u << i) )
      cand |= (uint8_t)(1u << i);
    else {
      if ( p_line & (1u << i) )
        fl |= cand;
      break;
    }
  }

  /* Scan right */
  cand = 0;
  for ( i = pos + 1; i < len; i++ ) {
    if ( o_line & (1u << i) )
      cand |= (uint8_t)(1u << i);
    else {
      if ( p_line & (1u << i) )
        fl |= cand;
      break;
    }
  }

  return fl;
}



/*
   ZSB_SIMD_INIT
   [ZSB] Initializes coordinate maps and BMI2/AVX2 lookup tables.
*/

void
zsb_simd_init( void ) {
  static int initialized = 0;
  int r, c, sq;

  if ( initialized )
    return;
  initialized = 1;

  memset( zsb_sq_to_64, -1, sizeof( zsb_sq_to_64 ) );
  for ( r = 0; r < 8; r++ ) {
    for ( c = 0; c < 8; c++ ) {
      int zsq = 10 * (r + 1) + (c + 1);
      int sq64 = (r << 3) | c;
      zsb_sq_to_64[zsq] = (int8_t)sq64;
      zsb_sq_from_64[sq64] = (int8_t)zsq;
    }
  }

  /* Direction vectors for the 4 axes: H, V, Diag\, Diag/ */
  static const int dr[4] = { 0, 1, 1,  1 };
  static const int dc[4] = { 1, 0, 1, -1 };

  memset( zsb_line_flip_mask, 0, sizeof( zsb_line_flip_mask ) );
#if ZSB_HAS_BMI2
  memset( zsb_bmi2_line_mask, 0, sizeof( zsb_bmi2_line_mask ) );
  memset( zsb_bmi2_line_pos, 0, sizeof( zsb_bmi2_line_pos ) );
#endif

  for ( sq = 0; sq < 64; sq++ ) {
    int r0 = sq >> 3;
    int c0 = sq & 7;
    int d;
    for ( d = 0; d < 4; d++ ) {
      int rr = r0, cc = c0;
      uint64_t mask = 0;
      int pos = 0;

      /* Rewind to start of line */
      while ( (unsigned)(rr - dr[d]) < 8u && (unsigned)(cc - dc[d]) < 8u ) {
        rr -= dr[d];
        cc -= dc[d];
      }
      int idx = 0;
      while ( (unsigned)rr < 8u && (unsigned)cc < 8u ) {
        if ( rr == r0 && cc == c0 )
          pos = idx;
        else
          mask |= 1ULL << ((rr << 3) | cc);
        rr += dr[d];
        cc += dc[d];
        idx++;
      }

      zsb_line_flip_mask[sq][d] = mask;
#if ZSB_HAS_AVX2
      zsb_flip_mask_avx2[sq][d] = mask;
#endif
#if ZSB_HAS_BMI2
      /* Only build 1D PEXT/PDEP mask when line has >= 3 squares total (pos + >=2 others) */
      if ( idx >= 3 ) {
        /* Include sq itself in the contiguous line? No: keep mask excluding sq so pm fits in 6..7 bits */
        /* Re-index: wait! For simplicity, include ALL squares of the line in mask so pos is exact 0..len-1 */
        uint64_t full_mask = mask | (1ULL << sq);
        zsb_bmi2_line_mask[sq][d] = full_mask;
        zsb_bmi2_line_pos[sq][d] = (uint8_t)pos;
      }
#endif
    }
  }

#if ZSB_HAS_BMI2
  /* [ZSB] 128 KB general flip table (full 8-bit P, inner 6-bit O)
     and 2 KB L1d last_flip count table. Outer bits 0/7 of O can never flip. */
  memset( zsb_bmi2_flip_tbl, 0, sizeof( zsb_bmi2_flip_tbl ) );
  memset( zsb_bmi2_last_flip_tbl, 0, sizeof( zsb_bmi2_last_flip_tbl ) );
  {
    int pos, p8, oi;
    for ( pos = 0; pos < 8; pos++ ) {
      for ( p8 = 0; p8 < 256; p8++ ) {
        /* last_flip: all bits != pos are occupied by P (1) or O (0) */
        int cnt = 0, i;
        for ( i = pos + 1; i < 8; i++ ) {
          if ( p8 & ( 1 << i ) ) {
            cnt += i - pos - 1;
            break;
          }
        }
        for ( i = pos - 1; i >= 0; i-- ) {
          if ( p8 & ( 1 << i ) ) {
            cnt += pos - i - 1;
            break;
          }
        }
        zsb_bmi2_last_flip_tbl[pos][p8] = (uint8_t)cnt;

        for ( oi = 0; oi < 64; oi++ ) {
          uint8_t o8 = (uint8_t)( oi << 1 );
          zsb_bmi2_flip_tbl[pos][p8][oi] =
            zsb_line_flips_1d( pos, 8, o8, (uint8_t)p8 );
        }
      }
    }
  }
#endif
}
