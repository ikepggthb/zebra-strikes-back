/*
   File:          bitboard.h

   Created:       November 21, 1999
   
   Modified:      November 24, 2005

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Toshihiko Okuhara

   Contents:
*/



#ifndef BITBOARD_H
#define BITBOARD_H

#include "macros.h"
/* [ZSB BEGIN] Include 64-bit SIMD / portable fallback primitives */
#include "zsb_simd.h"
/* [ZSB END] */


/* [ZSB BEGIN] Single-instruction 64-bit bitboard macros */
#define APPLY_NOT( a ) { \
  (a).u64 = ~(a).u64; \
}

#define APPLY_XOR( a, b ) { \
  (a).u64 ^= (b).u64; \
}

#define APPLY_OR( a, b ) { \
  (a).u64 |= (b).u64; \
}

#define APPLY_AND( a, b ) { \
  (a).u64 &= (b).u64; \
}

#define APPLY_ANDNOT( a, b ) { \
  (a).u64 &= ~(b).u64; \
}

#define FULL_XOR( a, b, c ) { \
  (a).u64 = (b).u64 ^ (c).u64; \
}

#define FULL_OR( a, b, c ) { \
  (a).u64 = (b).u64 | (c).u64; \
}

#define FULL_AND( a, b, c ) { \
  (a).u64 = (b).u64 & (c).u64; \
}

#define FULL_ANDNOT( a, b, c ) { \
  (a).u64 = (b).u64 & ~(c).u64; \
}

#define CLEAR( a ) { \
  (a).u64 = 0ULL; \
}
/* [ZSB END] */


/* [ZSB BEGIN] 64-bit union preserving .high/.low compatibility for Zebra */
typedef union {
  uint64_t u64;
  struct {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    unsigned int high;
    unsigned int low;
#else
    unsigned int low;
    unsigned int high;
#endif
  };
} BitBoard;
/* [ZSB END] */

extern BitBoard square_mask[100];



unsigned int REGPARM(2)
non_iterative_popcount( unsigned int n1, unsigned int n2 );

unsigned int REGPARM(2)
iterative_popcount( unsigned int n1, unsigned int n2 );

unsigned int REGPARM(1)
bit_reverse_32( unsigned int val );

void
set_bitboards( int *board, int side_to_move,
	       BitBoard *my_out, BitBoard *opp_out );

void
init_bitboard( void );



#endif  /* BITBOARD_H */
