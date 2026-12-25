/*
   File:          bitboard.c

   Created:       November 21, 1999
   
   Modified:      November 24, 2005

   Authors:       Gunnar Andersson (gunnar@radagast.se)
                  Toshihiko Okuhara

   Contents:      Basic bitboard manipulations
*/



#include "bitboard.h"
#include "constant.h"
#include "macros.h"



BitBoard square_mask[100];



/*
  NON_ITERATIVE_POPCOUNT
  Counts the number of bits set in a 64-bit integer.
  This is done using some bitfiddling tricks.
*/

INLINE unsigned int REGPARM(2)
non_iterative_popcount( unsigned int n1, unsigned int n2 ) {
  /* [ZSB] Hardware POPCNT / portable 64-bit popcount */
  return (unsigned int)zsb_popcount64( ( (uint64_t)n1 << 32 ) | (uint64_t)n2 );
}


/*
  ITERATIVE_POPCOUNT
  Counts the number of bits set in a 64-bit integer.
  [ZSB] Uses 64-bit popcount when available.
*/

INLINE unsigned int REGPARM(2)
iterative_popcount( unsigned int n1, unsigned int n2 ) {
  return (unsigned int)zsb_popcount64( ( (uint64_t)n1 << 32 ) | (uint64_t)n2 );
}



/*
  BIT_REVERSE_32
  Returns the bit-reverse of a 32-bit integer.
*/

unsigned int REGPARM(1)
bit_reverse_32( unsigned int val ) {
  val = ((val >>  1) & 0x55555555) | ((val <<  1) & 0xAAAAAAAA);
  val = ((val >>  2) & 0x33333333) | ((val <<  2) & 0xCCCCCCCC);
  val = ((val >>  4) & 0x0F0F0F0F) | ((val <<  4) & 0xF0F0F0F0);
  val = ((val >>  8) & 0x00FF00FF) | ((val <<  8) & 0xFF00FF00);
  val = ((val >> 16) & 0x0000FFFF) | ((val << 16) & 0xFFFF0000);

  return val;
}


/*
  SET_BITBOARDS
  Converts the vector board representation to the bitboard representation.
*/

void
set_bitboards( int *board, int side_to_move,
	       BitBoard *my_out, BitBoard *opp_out ) {
  int i, j;
  int pos;
  unsigned int mask;
  BitBoard my_bits, opp_bits;

  my_bits.high = 0;
  my_bits.low = 0;
  opp_bits.high = 0;
  opp_bits.low = 0;

  mask = 1;
  for ( i = 1; i <= 4; i++ )
    for ( j = 1; j <= 8; j++, mask <<= 1 ) {
      pos = 10 * i + j;
      if ( board[pos] == side_to_move )
	my_bits.low |= mask;
      else if ( board[pos] == OPP( side_to_move ) )
	opp_bits.low |= mask;
    }

  mask = 1;
  for ( i = 5; i <= 8; i++ )
    for ( j = 1; j <= 8; j++, mask <<= 1 ) {
      pos = 10 * i + j;
      if ( board[pos] == side_to_move )
	my_bits.high |= mask;
      else if ( board[pos] == OPP( side_to_move ) )
	opp_bits.high |= mask;
    }

  *my_out = my_bits;
  *opp_out = opp_bits;
}



void
init_bitboard( void ) {
  int i, j;

  for ( i = 1; i <= 8; i++ )
    for ( j = 1; j <= 8; j++ ) {
      int pos = 10 * i + j;
      unsigned shift = 8 * (i - 1) + (j - 1);
      if ( shift < 32 ) {
	square_mask[pos].low = 1ul << shift;
	square_mask[pos].high = 0;
      }
      else {
	square_mask[pos].low = 0;
	square_mask[pos].high = 1ul << (shift - 32);
      }
    }

  /* [ZSB] Initialize 64-bit coordinate maps and AVX2/BMI2 flip tables */
  zsb_simd_init();
}
