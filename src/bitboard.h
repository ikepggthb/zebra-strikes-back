/*
   File:          bitboard.h

   Created:       November 21, 1999 (original Zebra)

   Modified:      December 25, 2026 (Zebra Strikes Back)

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Toshihiko Okuhara
                  Zebra Strikes Back contributors

   Contents:      [Zebra-derived / ZSB] 64-bit bitboard representation,
                  AVX2/portable legal move generation, flip calculation,
                  Zobrist hashing, and stability pruning.

                  Square indexing: sq = (row << 3) | col
                    a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#ifndef ZSB_BITBOARD_H
#define ZSB_BITBOARD_H

#include "platform.h"

typedef uint64_t BitBoard;

#define ZSB_SQ(r, c)        (((r) << 3) | (c))
#define ZSB_ROW(sq)         ((sq) >> 3)
#define ZSB_COL(sq)         ((sq) & 7)
#define ZSB_PASS            64
#define ZSB_NO_MOVE         65

#define ZSB_CORNER_MASK     0x8100000000000081ULL
#define ZSB_X_MASK          0x0042000000004200ULL
#define ZSB_C_MASK          0x4281000000008142ULL
#define ZSB_EDGE_MASK       0xff818181818181ffULL

#define ZSB_BLACK           0
#define ZSB_WHITE           1

typedef struct {
    uint64_t player;
    uint64_t opponent;
} Board;

/* 4-quadrant masks matching Zebra's region_parity bitboard */
#define ZSB_QUAD0_MASK      0x000000000f0f0f0fULL
#define ZSB_QUAD1_MASK      0x00000000f0f0f0f0ULL
#define ZSB_QUAD2_MASK      0x0f0f0f0f00000000ULL
#define ZSB_QUAD3_MASK      0xf0f0f0f000000000ULL

/* Precomputed tables */
extern uint8_t  zsb_quadrant_bit[64];
extern uint64_t zsb_neighbor_mask[64];
extern uint64_t zsb_edge_stability[6561]; /* indexed by 3^8 edge? Wait: compact 256*256 below */
extern uint8_t  zsb_edge_stable_table[256][256]; /* P_edge, O_edge -> stable discs for P */
extern uint64_t zsb_line_flip_mask[64][4];
extern uint64_t zsb_zobrist_p[64];
extern uint64_t zsb_zobrist_o[64];
extern uint64_t zsb_zobrist_turn;

/* Initialize all bitboard, stability, and Zobrist tables */
void zsb_bitboard_init(void);

/* Initial Othello position */
ZSB_INLINE Board zsb_board_init(void) {
    Board b;
    /* Standard: e4=B(28), d5=B(35), d4=W(27), e5=W(36) */
    b.player   = (1ULL << ZSB_SQ(3, 4)) | (1ULL << ZSB_SQ(4, 3)); /* Black */
    b.opponent = (1ULL << ZSB_SQ(3, 3)) | (1ULL << ZSB_SQ(4, 4)); /* White */
    return b;
}

/* Compute initial 64-bit hash key (side-to-move normalized via player/opponent) */
uint64_t zsb_board_hash(uint64_t P, uint64_t O);

/* Compute 4-bit quadrant empty parity mask (bit q = 1 if quadrant q has odd empties) */
ZSB_INLINE uint32_t zsb_region_parity(uint64_t empties) {
    uint32_t p = 0;
    p |= (uint32_t)(zsb_popcount64(empties & ZSB_QUAD0_MASK) & 1);
    p |= (uint32_t)(zsb_popcount64(empties & ZSB_QUAD1_MASK) & 1) << 1;
    p |= (uint32_t)(zsb_popcount64(empties & ZSB_QUAD2_MASK) & 1) << 2;
    p |= (uint32_t)(zsb_popcount64(empties & ZSB_QUAD3_MASK) & 1) << 3;
    return p;
}

/* Portable 64-bit legal move generation (Kogge-Stone SWAR) */
ZSB_INLINE uint64_t zsb_get_moves_portable(uint64_t P, uint64_t O) {
    uint64_t mask, flip, pre, moves;
    uint64_t empty = ~(P | O);

    /* Horizontal (shift 1) */
    mask = O & 0x7e7e7e7e7e7e7e7eULL;
    flip = mask & (P << 1);
    flip |= mask & (flip << 1);
    pre = mask & (mask << 1);
    flip |= pre & (flip << 2);
    flip |= pre & (flip << 2);
    moves = flip << 1;

    flip = mask & (P >> 1);
    flip |= mask & (flip >> 1);
    pre = mask & (mask >> 1);
    flip |= pre & (flip >> 2);
    flip |= pre & (flip >> 2);
    moves |= flip >> 1;

    /* Vertical (shift 8) */
    mask = O & 0x00ffffffffffff00ULL;
    flip = mask & (P << 8);
    flip |= mask & (flip << 8);
    pre = mask & (mask << 8);
    flip |= pre & (flip << 16);
    flip |= pre & (flip << 16);
    moves |= flip << 8;

    flip = mask & (P >> 8);
    flip |= mask & (flip >> 8);
    pre = mask & (mask >> 8);
    flip |= pre & (flip >> 16);
    flip |= pre & (flip >> 16);
    moves |= flip >> 8;

    /* Diagonal 7 (shift 7) */
    mask = O & 0x007e7e7e7e7e7e00ULL;
    flip = mask & (P << 7);
    flip |= mask & (flip << 7);
    pre = mask & (mask << 7);
    flip |= pre & (flip << 14);
    flip |= pre & (flip << 14);
    moves |= flip << 7;

    flip = mask & (P >> 7);
    flip |= mask & (flip >> 7);
    pre = mask & (mask >> 7);
    flip |= pre & (flip >> 14);
    flip |= pre & (flip >> 14);
    moves |= flip >> 7;

    /* Diagonal 9 (shift 9) */
    flip = mask & (P << 9);
    flip |= mask & (flip << 9);
    pre = mask & (mask << 9);
    flip |= pre & (flip << 18);
    flip |= pre & (flip << 18);
    moves |= flip << 9;

    flip = mask & (P >> 9);
    flip |= mask & (flip >> 9);
    pre = mask & (mask >> 9);
    flip |= pre & (flip >> 18);
    flip |= pre & (flip >> 18);
    moves |= flip >> 9;

    return moves & empty;
}

#if ZSB_HAS_AVX2
/* AVX2 4-direction parallel legal move generation */
ZSB_INLINE uint64_t zsb_get_moves_avx2(uint64_t P, uint64_t O) {
    const __m256i shift  = _mm256_set_epi64x(9, 7, 8, 1);
    const __m256i shift2 = _mm256_set_epi64x(18, 14, 16, 2);
    const __m256i hmask  = _mm256_set_epi64x(
        0x007e7e7e7e7e7e00ULL,
        0x007e7e7e7e7e7e00ULL,
        0x00ffffffffffff00ULL,
        0x7e7e7e7e7e7e7e7eULL
    );
    const __m256i PP = _mm256_set1_epi64x((long long)P);
    const __m256i mO = _mm256_and_si256(_mm256_set1_epi64x((long long)O), hmask);

    /* Left shifts */
    __m256i fL = _mm256_and_si256(mO, _mm256_sllv_epi64(PP, shift));
    fL = _mm256_or_si256(fL, _mm256_and_si256(mO, _mm256_sllv_epi64(fL, shift)));
    __m256i pL = _mm256_and_si256(mO, _mm256_sllv_epi64(mO, shift));
    fL = _mm256_or_si256(fL, _mm256_and_si256(pL, _mm256_sllv_epi64(fL, shift2)));
    fL = _mm256_or_si256(fL, _mm256_and_si256(pL, _mm256_sllv_epi64(fL, shift2)));
    __m256i mL = _mm256_sllv_epi64(fL, shift);

    /* Right shifts */
    __m256i fR = _mm256_and_si256(mO, _mm256_srlv_epi64(PP, shift));
    fR = _mm256_or_si256(fR, _mm256_and_si256(mO, _mm256_srlv_epi64(fR, shift)));
    __m256i pR = _mm256_and_si256(mO, _mm256_srlv_epi64(mO, shift));
    fR = _mm256_or_si256(fR, _mm256_and_si256(pR, _mm256_srlv_epi64(fR, shift2)));
    fR = _mm256_or_si256(fR, _mm256_and_si256(pR, _mm256_srlv_epi64(fR, shift2)));
    __m256i mR = _mm256_srlv_epi64(fR, shift);

    __m256i m = _mm256_or_si256(mL, mR);
    __m128i lo = _mm256_castsi256_si128(m);
    __m128i hi = _mm256_extracti128_si256(m, 1);
    lo = _mm_or_si128(lo, hi);
    lo = _mm_or_si128(lo, _mm_unpackhi_epi64(lo, lo));
    return ((uint64_t)_mm_cvtsi128_si64(lo)) & ~(P | O);
}
#endif

ZSB_INLINE uint64_t zsb_get_moves(uint64_t P, uint64_t O) {
#if ZSB_HAS_AVX2
    return zsb_get_moves_avx2(P, O);
#else
    return zsb_get_moves_portable(P, O);
#endif
}

/* Portable 64-bit flip calculation */
uint64_t zsb_flip_portable(int sq, uint64_t P, uint64_t O);

#if ZSB_HAS_AVX2
/* AVX2 4-direction flip calculation (zero branch, ultra-low latency) */
extern uint64_t zsb_flip_mask_avx2[64][4];

ZSB_INLINE uint64_t zsb_flip_avx2(int sq, uint64_t P, uint64_t O) {
    /*
     * Kindergarten / Hyperbola-quintessence style vectorized flip per direction,
     * OR carry-propagating mask flip. Using exact outflank bitscan in 4 lanes.
     */
    const uint64_t *m = zsb_flip_mask_avx2[sq];
    __m256i mask = _mm256_load_si256((const __m256i *)m);
    __m256i PP   = _mm256_set1_epi64x((long long)P);
    __m256i OO   = _mm256_set1_epi64x((long long)O);
    __m256i mO   = _mm256_and_si256(OO, mask);
    __m256i mP   = _mm256_and_si256(PP, mask);

    /* Right/lower ray: sqbit - 1 */
    const uint64_t sqbit = 1ULL << sq;
    const __m256i low_mask = _mm256_set1_epi64x((long long)(sqbit - 1ULL));
    const __m256i hi_mask  = _mm256_set1_epi64x((long long)(~(sqbit | (sqbit - 1ULL))));

    /* Upper ray: first P bit above sq */
    __m256i p_hi = _mm256_and_si256(mP, hi_mask);
    __m256i o_hi = _mm256_and_si256(mO, hi_mask);
    /* outflank_hi = lowest set bit in p_hi */
    __m256i out_hi = _mm256_and_si256(p_hi, _mm256_sub_epi64(_mm256_setzero_si256(), p_hi));
    /* candidates between sq and out_hi ON THIS RAY: (out_hi - 1) & hi_mask & mask */
    __m256i between_hi = _mm256_and_si256(
        _mm256_sub_epi64(out_hi, _mm256_set1_epi64x(1)),
        _mm256_and_si256(hi_mask, mask)
    );
    /* valid only if out_hi != 0 and all bits in between_hi are in o_hi */
    __m256i bad_hi = _mm256_andnot_si256(o_hi, between_hi);
    __m256i valid_hi = _mm256_andnot_si256(
        _mm256_cmpeq_epi64(out_hi, _mm256_setzero_si256()),
        _mm256_cmpeq_epi64(bad_hi, _mm256_setzero_si256())
    );
    __m256i flip_hi = _mm256_and_si256(between_hi, valid_hi);

    /* Lower ray: highest P bit below sq, via (o_lo ^ (o_lo - something)) or simple 6-step fill */
    __m256i out_lo_cand = _mm256_and_si256(mP, low_mask);
    __m256i o_lo = _mm256_and_si256(mO, low_mask);
    const __m256i shift  = _mm256_set_epi64x(9, 7, 8, 1);
    const __m256i shift2 = _mm256_set_epi64x(18, 14, 16, 2);
    const __m256i shift4 = _mm256_set_epi64x(36, 28, 32, 4);
    /* Start from sqbit and smear down through o_lo */
    __m256i sqv = _mm256_set1_epi64x((long long)sqbit);
    __m256i f = _mm256_and_si256(o_lo, _mm256_srlv_epi64(sqv, shift));
    f = _mm256_or_si256(f, _mm256_and_si256(o_lo, _mm256_srlv_epi64(f, shift)));
    __m256i pre = _mm256_and_si256(o_lo, _mm256_srlv_epi64(o_lo, shift));
    f = _mm256_or_si256(f, _mm256_and_si256(pre, _mm256_srlv_epi64(f, shift2)));
    pre = _mm256_and_si256(pre, _mm256_srlv_epi64(pre, shift2));
    f = _mm256_or_si256(f, _mm256_and_si256(pre, _mm256_srlv_epi64(f, shift4)));
    __m256i hit = _mm256_and_si256(out_lo_cand, _mm256_srlv_epi64(f, shift));
    __m256i valid_lo = _mm256_andnot_si256(_mm256_cmpeq_epi64(hit, _mm256_setzero_si256()), _mm256_set1_epi64x(-1));
    __m256i flip_lo = _mm256_and_si256(f, valid_lo);

    __m256i flip = _mm256_or_si256(flip_hi, flip_lo);
    __m128i lo = _mm256_castsi256_si128(flip);
    __m128i hi = _mm256_extracti128_si256(flip, 1);
    lo = _mm_or_si128(lo, hi);
    lo = _mm_or_si128(lo, _mm_unpackhi_epi64(lo, lo));
    return (uint64_t)_mm_cvtsi128_si64(lo);
}
#endif

/* [ZSB BEGIN] Hardware-fast bitboard hash & BMI2 pext/pdep flip tables */

/*
   ZSB_HASH_FAST
   [ZSB] Computes a 64-bit hash directly from (P, O) in 4 arithmetic ops,
   eliminating Zobrist flipped-disc loops throughout the endgame solver.
*/

ZSB_INLINE uint64_t
zsb_hash_fast( uint64_t P, uint64_t O ) {
    uint64_t h = ( P * 0x9e3779b97f4a7c15ULL ) ^ ( O * 0xbf58476d1ce4e5b9ULL );
    h ^= h >> 30;
    h *= 0x94d049bb133111ebULL;
    return h ^ ( h >> 27 );
}

#if ZSB_HAS_BMI2
extern uint64_t zsb_bmi2_line_mask[64][4];
extern uint8_t  zsb_bmi2_line_pos[64][4];
extern uint8_t  zsb_bmi2_flip_tbl[8][256][64];     /* 128 KB (L2 resident) */
extern uint8_t  zsb_bmi2_last_flip_tbl[8][256];    /*   2 KB (L1d resident) */

/*
   ZSB_FLIP_BMI2
   [ZSB] Exact 4-direction flip calculation via BMI2 _pext_u64/_pdep_u64 and
   a 128 KB L2-resident 8-bit line lookup table.
*/

ZSB_INLINE uint64_t
zsb_flip_bmi2( int sq, uint64_t P, uint64_t O ) {
    const uint64_t *m = zsb_bmi2_line_mask[sq];
    const uint8_t  *p = zsb_bmi2_line_pos[sq];

    uint64_t m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
    uint8_t f0 = zsb_bmi2_flip_tbl[p[0]][_pext_u64( P, m0 )][( _pext_u64( O, m0 ) >> 1 ) & 0x3fu];
    uint8_t f1 = zsb_bmi2_flip_tbl[p[1]][_pext_u64( P, m1 )][( _pext_u64( O, m1 ) >> 1 ) & 0x3fu];
    uint8_t f2 = zsb_bmi2_flip_tbl[p[2]][_pext_u64( P, m2 )][( _pext_u64( O, m2 ) >> 1 ) & 0x3fu];
    uint8_t f3 = zsb_bmi2_flip_tbl[p[3]][_pext_u64( P, m3 )][( _pext_u64( O, m3 ) >> 1 ) & 0x3fu];

    return _pdep_u64( f0, m0 ) | _pdep_u64( f1, m1 ) |
           _pdep_u64( f2, m2 ) | _pdep_u64( f3, m3 );
}
#endif

/* Primary flip function */
ZSB_INLINE uint64_t
zsb_flip( int sq, uint64_t P, uint64_t O ) {
#if ZSB_HAS_BMI2
    return zsb_flip_bmi2( sq, P, O );
#elif ZSB_HAS_AVX2
    return zsb_flip_avx2( sq, P, O );
#else
    return zsb_flip_portable( sq, P, O );
#endif
}

/* Count flips directly without full flip mask if needed */
ZSB_INLINE int
zsb_count_flips( int sq, uint64_t P, uint64_t O ) {
    return zsb_popcount64( zsb_flip( sq, P, O ) );
}

/*
   ZSB_LAST_FLIP
   [ZSB] Fast 1-empty disc flip count. On BMI2 targets uses a 2 KB L1d table
   (4 pext + 4 byte loads + 3 adds, no popcount or pdep needed).
*/

ZSB_INLINE int
zsb_last_flip( int sq, uint64_t P ) {
#if ZSB_HAS_BMI2
    const uint64_t *m = zsb_bmi2_line_mask[sq];
    const uint8_t  *p = zsb_bmi2_line_pos[sq];
    return zsb_bmi2_last_flip_tbl[p[0]][_pext_u64( P, m[0] )]
         + zsb_bmi2_last_flip_tbl[p[1]][_pext_u64( P, m[1] )]
         + zsb_bmi2_last_flip_tbl[p[2]][_pext_u64( P, m[2] )]
         + zsb_bmi2_last_flip_tbl[p[3]][_pext_u64( P, m[3] )];
#else
    uint64_t O = ~( P | ( 1ULL << sq ) );
    return zsb_popcount64( zsb_flip( sq, P, O ) );
#endif
}

/* [ZSB END] Hardware-fast bitboard hash & BMI2 pext/pdep flip tables */

/* Stability pruning: lower bound on opponent's (or player's) stable discs */
int zsb_get_stable_discs(uint64_t P, uint64_t O);

/* Board I/O helpers */
bool zsb_parse_obf(const char *s, uint64_t *P, uint64_t *O, int *side_to_move);
void zsb_move_to_str(int sq, char out[4]);
int  zsb_str_to_move(const char *s);
void zsb_print_board(uint64_t P, uint64_t O, int side_to_move);

#endif /* ZSB_BITBOARD_H */
