/*
   File:          zsb_simd.h

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] 64-bit SIMD (AVX2 / BMI2) and portable C11 fallback
                  primitives for legal move generation, disc flipping, and
                  1-empty last-flip counting.

                  Square indexing inside zsb_* functions:
                    sq64 = (row << 3) | col  (a1=0, b1=1, ..., h8=63)
                  Matches Zebra's board[10*r + c] with r = 1..8, c = 1..8.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#ifndef ZSB_SIMD_H
#define ZSB_SIMD_H

#include "zsb_platform.h"

/* Maps Zebra board coordinate (11..88) to 0..63, and back */
extern int8_t zsb_sq_to_64[100];
extern int8_t zsb_sq_from_64[64];

/* [ZSB] Line-flip and last-flip lookup tables */
extern uint64_t zsb_line_flip_mask[64][4];
#if ZSB_HAS_AVX2
extern ZSB_ALIGN(32) uint64_t zsb_flip_mask_avx2[64][4];
#endif
#if ZSB_HAS_BMI2
extern uint64_t zsb_bmi2_line_mask[64][4];
extern uint8_t  zsb_bmi2_line_pos[64][4];
extern uint8_t  zsb_bmi2_flip_tbl[8][256][64];
extern uint8_t  zsb_bmi2_last_flip_tbl[8][256];
#endif

/*
   ZSB_SIMD_INIT
   [ZSB] Initializes coordinate maps and AVX2/BMI2 flip & last-flip tables.
*/

void
zsb_simd_init( void );


/*
   ZSB_GEN_MOVES_PORTABLE
   [ZSB] Kogge-Stone 64-bit legal move generator (portable C11).
*/

ZSB_INLINE uint64_t
zsb_gen_moves_portable( uint64_t P, uint64_t O ) {
  uint64_t mask, flip, moves = 0;
  uint64_t empty = ~(P | O);

  /* Horizontal (shift 1) */
  mask = O & 0x7e7e7e7e7e7e7e7eULL;
  flip = mask & (P << 1);
  flip |= mask & (flip << 1);
  flip |= mask & (flip << 1);
  flip |= mask & (flip << 1);
  flip |= mask & (flip << 1);
  flip |= mask & (flip << 1);
  moves |= (flip << 1) & empty;

  flip = mask & (P >> 1);
  flip |= mask & (flip >> 1);
  flip |= mask & (flip >> 1);
  flip |= mask & (flip >> 1);
  flip |= mask & (flip >> 1);
  flip |= mask & (flip >> 1);
  moves |= (flip >> 1) & empty;

  /* Vertical (shift 8) */
  mask = O & 0x00ffffffffffff00ULL;
  flip = mask & (P << 8);
  flip |= mask & (flip << 8);
  flip |= mask & (flip << 8);
  flip |= mask & (flip << 8);
  flip |= mask & (flip << 8);
  flip |= mask & (flip << 8);
  moves |= (flip << 8) & empty;

  flip = mask & (P >> 8);
  flip |= mask & (flip >> 8);
  flip |= mask & (flip >> 8);
  flip |= mask & (flip >> 8);
  flip |= mask & (flip >> 8);
  flip |= mask & (flip >> 8);
  moves |= (flip >> 8) & empty;

  /* Diagonal / (shift 7) and \ (shift 9) */
  mask = O & 0x007e7e7e7e7e7e00ULL;
  flip = mask & (P << 7);
  flip |= mask & (flip << 7);
  flip |= mask & (flip << 7);
  flip |= mask & (flip << 7);
  flip |= mask & (flip << 7);
  flip |= mask & (flip << 7);
  moves |= (flip << 7) & empty;

  flip = mask & (P >> 7);
  flip |= mask & (flip >> 7);
  flip |= mask & (flip >> 7);
  flip |= mask & (flip >> 7);
  flip |= mask & (flip >> 7);
  flip |= mask & (flip >> 7);
  moves |= (flip >> 7) & empty;

  flip = mask & (P << 9);
  flip |= mask & (flip << 9);
  flip |= mask & (flip << 9);
  flip |= mask & (flip << 9);
  flip |= mask & (flip << 9);
  flip |= mask & (flip << 9);
  moves |= (flip << 9) & empty;

  flip = mask & (P >> 9);
  flip |= mask & (flip >> 9);
  flip |= mask & (flip >> 9);
  flip |= mask & (flip >> 9);
  flip |= mask & (flip >> 9);
  flip |= mask & (flip >> 9);
  moves |= (flip >> 9) & empty;

  return moves;
}


#if ZSB_HAS_AVX2
/*
   ZSB_GEN_MOVES_AVX2
   [ZSB] AVX2 4-direction parallel Kogge-Stone legal move generator.
*/

ZSB_INLINE uint64_t
zsb_gen_moves_avx2( uint64_t P, uint64_t O ) {
  const __m256i shift  = _mm256_set_epi64x( 7, 9, 8, 1 );
  const __m256i mO     = _mm256_and_si256(
      _mm256_set1_epi64x( (long long)O ),
      _mm256_set_epi64x( 0x007e7e7e7e7e7e00LL, 0x007e7e7e7e7e7e00LL,
                         0x00ffffffffffff00LL, 0x7e7e7e7e7e7e7e7eLL ) );
  const __m256i vP     = _mm256_set1_epi64x( (long long)P );
  const __m256i shift2 = _mm256_add_epi64( shift, shift );

  __m256i flip_l = _mm256_and_si256( mO, _mm256_sllv_epi64( vP, shift ) );
  __m256i flip_r = _mm256_and_si256( mO, _mm256_srlv_epi64( vP, shift ) );
  flip_l = _mm256_or_si256( flip_l, _mm256_and_si256( mO, _mm256_sllv_epi64( flip_l, shift ) ) );
  flip_r = _mm256_or_si256( flip_r, _mm256_and_si256( mO, _mm256_srlv_epi64( flip_r, shift ) ) );

  __m256i pre_l = _mm256_and_si256( mO, _mm256_sllv_epi64( mO, shift ) );
  __m256i pre_r = _mm256_and_si256( mO, _mm256_srlv_epi64( mO, shift ) );

  flip_l = _mm256_or_si256( flip_l, _mm256_and_si256( pre_l, _mm256_sllv_epi64( flip_l, shift2 ) ) );
  flip_r = _mm256_or_si256( flip_r, _mm256_and_si256( pre_r, _mm256_srlv_epi64( flip_r, shift2 ) ) );
  flip_l = _mm256_or_si256( flip_l, _mm256_and_si256( pre_l, _mm256_sllv_epi64( flip_l, shift2 ) ) );
  flip_r = _mm256_or_si256( flip_r, _mm256_and_si256( pre_r, _mm256_srlv_epi64( flip_r, shift2 ) ) );

  __m256i m = _mm256_or_si256( _mm256_sllv_epi64( flip_l, shift ),
                               _mm256_srlv_epi64( flip_r, shift ) );
  __m128i m128 = _mm_or_si128( _mm256_castsi256_si128( m ),
                               _mm256_extracti128_si256( m, 1 ) );
  m128 = _mm_or_si128( m128, _mm_srli_si128( m128, 8 ) );
  return (uint64_t)_mm_cvtsi128_si64( m128 ) & ~(P | O);
}
#endif


/*
   ZSB_GEN_MOVES
   [ZSB] Dispatches to AVX2 or portable legal move generator.
*/

ZSB_INLINE uint64_t
zsb_gen_moves( uint64_t P, uint64_t O ) {
#if ZSB_HAS_AVX2
  return zsb_gen_moves_avx2( P, O );
#else
  return zsb_gen_moves_portable( P, O );
#endif
}


/*
   ZSB_FLIP_PORTABLE
   [ZSB] Portable 64-bit flip bitboard calculation.
*/

ZSB_INLINE uint64_t
zsb_flip_portable( int sq64, uint64_t P, uint64_t O ) {
  uint64_t flipped = 0;
  uint64_t sq_bit = 1ULL << sq64;
  int d;

  static const int dr[8] = { -1, -1, -1,  0,  0,  1,  1,  1 };
  static const int dc[8] = { -1,  0,  1, -1,  1, -1,  0,  1 };

  int r0 = sq64 >> 3;
  int c0 = sq64 & 7;
  (void)sq_bit;

  for ( d = 0; d < 8; d++ ) {
    int r = r0 + dr[d];
    int c = c0 + dc[d];
    uint64_t line = 0;
    while ( (unsigned)r < 8u && (unsigned)c < 8u ) {
      uint64_t b = 1ULL << ((r << 3) | c);
      if ( O & b ) {
        line |= b;
      } else {
        if ( P & b )
          flipped |= line;
        break;
      }
      r += dr[d];
      c += dc[d];
    }
  }
  return flipped;
}


#if ZSB_HAS_BMI2
/*
   ZSB_FLIP_BMI2
   [ZSB] BMI2 PEXT/PDEP 128 KB table-driven 4-line flip calculation.
*/

ZSB_INLINE uint64_t
zsb_flip_bmi2( int sq64, uint64_t P, uint64_t O ) {
  const uint64_t *m = zsb_bmi2_line_mask[sq64];
  const uint8_t *pos = zsb_bmi2_line_pos[sq64];
  uint64_t flipped = 0ULL;
  uint64_t mask, fm;

  /* Horizontal */
  mask = m[0];
  fm = zsb_bmi2_flip_tbl[pos[0]][_pext_u64( P, mask )][( _pext_u64( O, mask ) >> 1 ) & 63u];
  if ( fm ) flipped |= _pdep_u64( fm, mask );

  /* Vertical */
  mask = m[1];
  fm = zsb_bmi2_flip_tbl[pos[1]][_pext_u64( P, mask )][( _pext_u64( O, mask ) >> 1 ) & 63u];
  if ( fm ) flipped |= _pdep_u64( fm, mask );

  /* Diagonal \ */
  mask = m[2];
  if ( mask ) {
    fm = zsb_bmi2_flip_tbl[pos[2]][_pext_u64( P, mask )][( _pext_u64( O, mask ) >> 1 ) & 63u];
    if ( fm ) flipped |= _pdep_u64( fm, mask );
  }

  /* Diagonal / */
  mask = m[3];
  if ( mask ) {
    fm = zsb_bmi2_flip_tbl[pos[3]][_pext_u64( P, mask )][( _pext_u64( O, mask ) >> 1 ) & 63u];
    if ( fm ) flipped |= _pdep_u64( fm, mask );
  }

  return flipped;
}
#endif


#if ZSB_HAS_AVX2
/*
   ZSB_FLIP_AVX2
   [ZSB] Branchless 4-axis AVX2 flip using 2 KB L1d-resident line masks
   and parallel Kogge-Stone ray fill (zero _pext/_pdep, zero branches).
*/

ZSB_INLINE uint64_t
zsb_flip_avx2( int sq64, uint64_t P, uint64_t O ) {
  const __m256i shift  = _mm256_set_epi64x( 7, 9, 8, 1 );
  const __m256i shift2 = _mm256_set_epi64x( 14, 18, 16, 2 );
  const __m256i mask   = _mm256_load_si256( (const __m256i *)zsb_flip_mask_avx2[sq64] );
  const __m256i mO     = _mm256_and_si256( _mm256_set1_epi64x( (long long)O ), mask );
  const __m256i mP     = _mm256_and_si256( _mm256_set1_epi64x( (long long)P ), mask );
  const __m256i vSQ    = _mm256_set1_epi64x( (long long)( 1ULL << sq64 ) );
  const __m256i zero   = _mm256_setzero_si256();

  /* Upper rays (increasing bit index) */
  __m256i fL = _mm256_and_si256( mO, _mm256_sllv_epi64( vSQ, shift ) );
  fL = _mm256_or_si256( fL, _mm256_and_si256( mO, _mm256_sllv_epi64( fL, shift ) ) );
  __m256i pL = _mm256_and_si256( mO, _mm256_sllv_epi64( mO, shift ) );
  fL = _mm256_or_si256( fL, _mm256_and_si256( pL, _mm256_sllv_epi64( fL, shift2 ) ) );
  fL = _mm256_or_si256( fL, _mm256_and_si256( pL, _mm256_sllv_epi64( fL, shift2 ) ) );
  __m256i outL = _mm256_and_si256( mP, _mm256_sllv_epi64( fL, shift ) );
  fL = _mm256_andnot_si256( _mm256_cmpeq_epi64( outL, zero ), fL );

  /* Lower rays (decreasing bit index) */
  __m256i fR = _mm256_and_si256( mO, _mm256_srlv_epi64( vSQ, shift ) );
  fR = _mm256_or_si256( fR, _mm256_and_si256( mO, _mm256_srlv_epi64( fR, shift ) ) );
  __m256i pR = _mm256_and_si256( mO, _mm256_srlv_epi64( mO, shift ) );
  fR = _mm256_or_si256( fR, _mm256_and_si256( pR, _mm256_srlv_epi64( fR, shift2 ) ) );
  fR = _mm256_or_si256( fR, _mm256_and_si256( pR, _mm256_srlv_epi64( fR, shift2 ) ) );
  __m256i outR = _mm256_and_si256( mP, _mm256_srlv_epi64( fR, shift ) );
  fR = _mm256_andnot_si256( _mm256_cmpeq_epi64( outR, zero ), fR );

  __m256i fl = _mm256_or_si256( fL, fR );
  __m128i lo = _mm_or_si128( _mm256_castsi256_si128( fl ),
                             _mm256_extracti128_si256( fl, 1 ) );
  lo = _mm_or_si128( lo, _mm_srli_si128( lo, 8 ) );
  return (uint64_t)_mm_cvtsi128_si64( lo );
}
#endif


/*
   ZSB_FLIP
   [ZSB] Dispatches to AVX2 (branchless L1d), BMI2, or portable flip.
   Returns 0 if sq64 is illegal; otherwise returns bitboard of flipped discs.
*/

#ifndef ZSB_USE_BMI2_FLIP
#define ZSB_USE_BMI2_FLIP  1
#endif

ZSB_INLINE uint64_t
zsb_flip( int sq64, uint64_t P, uint64_t O ) {
#if ZSB_USE_BMI2_FLIP && ZSB_HAS_BMI2
  return zsb_flip_bmi2( sq64, P, O );
#elif ZSB_HAS_AVX2
  return zsb_flip_avx2( sq64, P, O );
#elif ZSB_HAS_BMI2
  return zsb_flip_bmi2( sq64, P, O );
#else
  return zsb_flip_portable( sq64, P, O );
#endif
}


/*
   ZSB_COUNT_LAST_FLIP
   [ZSB] Counts opponent discs flipped when playing at the last empty square.
   With BMI2 uses an unrolled 2 KB L1d-resident lookup table.
*/

ZSB_INLINE int
zsb_count_last_flip( int sq64, uint64_t P ) {
#if ZSB_HAS_BMI2
  const uint64_t *m = zsb_bmi2_line_mask[sq64];
  const uint8_t *pos = zsb_bmi2_line_pos[sq64];
  int total;

  total = zsb_bmi2_last_flip_tbl[pos[0]][_pext_u64( P, m[0] )];
  total += zsb_bmi2_last_flip_tbl[pos[1]][_pext_u64( P, m[1] )];
  if ( m[2] )
    total += zsb_bmi2_last_flip_tbl[pos[2]][_pext_u64( P, m[2] )];
  if ( m[3] )
    total += zsb_bmi2_last_flip_tbl[pos[3]][_pext_u64( P, m[3] )];
  return total;
#else
  uint64_t O = (~P) & ~(1ULL << sq64);
  return zsb_popcount64( zsb_flip_portable( sq64, P, O ) );
#endif
}


/*
   ZSB_FLIP_ZEBRA_SQ
   [ZSB] Convenience wrapper taking Zebra's 11..88 square coordinate.
*/

ZSB_INLINE uint64_t
zsb_flip_zebra_sq( int zebra_sq, uint64_t P, uint64_t O ) {
  return zsb_flip( zsb_sq_to_64[zebra_sq], P, O );
}


#endif  /* ZSB_SIMD_H */
