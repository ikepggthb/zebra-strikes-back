/*
   File:          bitboard.c

   Created:       November 21, 1999 (original Zebra)

   Modified:      December 25, 2026 (Zebra Strikes Back)

   Author:        Gunnar Andersson (gunnar@radagast.se)
                  Toshihiko Okuhara
                  Zebra Strikes Back contributors

   Contents:      [Zebra-derived / ZSB] 64-bit bitboard tables, portable flip,
                  edge+full stability pruning, Zobrist keys, and OBF I/O.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#include "bitboard.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

uint8_t  zsb_quadrant_bit[64];
uint64_t zsb_neighbor_mask[64];
uint8_t  zsb_edge_stable_table[256][256];
uint64_t zsb_line_flip_mask[64][4];
uint64_t zsb_zobrist_p[64];
uint64_t zsb_zobrist_o[64];
uint64_t zsb_zobrist_turn;

#if ZSB_HAS_AVX2
ZSB_ALIGN(32) uint64_t zsb_flip_mask_avx2[64][4];
#endif

/* [ZSB BEGIN] BMI2 line flip & last_flip lookup tables */
#if ZSB_HAS_BMI2
uint64_t zsb_bmi2_line_mask[64][4];
uint8_t  zsb_bmi2_line_pos[64][4];
uint8_t  zsb_bmi2_flip_tbl[8][256][64];
uint8_t  zsb_bmi2_last_flip_tbl[8][256];
#endif
/* [ZSB END] BMI2 line flip & last_flip lookup tables */

double zsb_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* SplitMix64 deterministic PRNG for Zobrist keys */
static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Compute exact edge stability for a single 8-square edge given masks (p, o) */
static uint8_t compute_edge_stable(int p, int o) {
    int i, j;
    uint8_t stable = 0;

    /* Full edge: all 8 squares occupied -> all P discs on this edge are stable */
    if ((p | o) == 0xff)
        return (uint8_t)p;

    /* From left corner (bit 0) */
    if (p & 1) {
        stable |= 1;
        for (i = 1; i < 8; i++) {
            if (p & (1 << i))
                stable |= (uint8_t)(1 << i);
            else
                break;
        }
    }
    /* From right corner (bit 7) */
    if (p & 0x80) {
        stable |= 0x80;
        for (i = 6; i >= 0; i--) {
            if (p & (1 << i))
                stable |= (uint8_t)(1 << i);
            else
                break;
        }
    }
    /* Any P disc sandwiched between two opponent discs in a contiguous non-empty block?
       Wait: a P disc on an edge is stable if there is no empty square on at least one side
       WAIT: conservative sound rule:
       A P disc at index k is definitely stable along the edge if:
       - All squares [0..k] are P, OR all squares [k..7] are P, OR all 8 squares are occupied.
       That is exact for unplayably-outflanked edge discs! (A run of O-P-empty can flip P.) */
    (void)j;
    return stable;
}

static void init_edge_stability(void) {
    int p, o;
    memset(zsb_edge_stable_table, 0, sizeof(zsb_edge_stable_table));
    for (p = 0; p < 256; p++) {
        for (o = 0; o < 256; o++) {
            if (p & o) continue;
            zsb_edge_stable_table[p][o] = compute_edge_stable(p, o);
        }
    }
}

void zsb_bitboard_init(void) {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    /* Zobrist keys */
    uint64_t seed = 0x5a45425241534231ULL; /* "ZEBRASB1" */
    for (int sq = 0; sq < 64; sq++) {
        zsb_zobrist_p[sq] = splitmix64(&seed);
        zsb_zobrist_o[sq] = splitmix64(&seed);
    }
    zsb_zobrist_turn = splitmix64(&seed);

    /* Quadrant bits, neighbor masks, line masks */
    static const int dr[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    static const int dc[8] = {-1,  0,  1, -1, 1, -1, 0, 1};

    for (int sq = 0; sq < 64; sq++) {
        int r = ZSB_ROW(sq);
        int c = ZSB_COL(sq);

        int q = ((r >= 4) ? 2 : 0) | ((c >= 4) ? 1 : 0);
        zsb_quadrant_bit[sq] = (uint8_t)(1u << q);

        uint64_t nb = 0;
        for (int d = 0; d < 8; d++) {
            int nr = r + dr[d], nc = c + dc[d];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8)
                nb |= 1ULL << ZSB_SQ(nr, nc);
        }
        zsb_neighbor_mask[sq] = nb;

        /* 4 direction line masks excluding sq itself: horz, vert, diag7, diag9 */
        uint64_t mh = 0, mv = 0, md7 = 0, md9 = 0;
        for (int i = 0; i < 8; i++) {
            if (i != c) mh |= 1ULL << ZSB_SQ(r, i);
            if (i != r) mv |= 1ULL << ZSB_SQ(i, c);
        }
        for (int d = -7; d <= 7; d++) {
            if (d == 0) continue;
            int r7 = r + d, c7 = c - d;
            if (r7 >= 0 && r7 < 8 && c7 >= 0 && c7 < 8)
                md7 |= 1ULL << ZSB_SQ(r7, c7);
            int r9 = r + d, c9 = c + d;
            if (r9 >= 0 && r9 < 8 && c9 >= 0 && c9 < 8)
                md9 |= 1ULL << ZSB_SQ(r9, c9);
        }
        zsb_line_flip_mask[sq][0] = mh;
        zsb_line_flip_mask[sq][1] = mv;
        zsb_line_flip_mask[sq][2] = md7;
        zsb_line_flip_mask[sq][3] = md9;

#if ZSB_HAS_AVX2
        zsb_flip_mask_avx2[sq][0] = mh;
        zsb_flip_mask_avx2[sq][1] = mv;
        zsb_flip_mask_avx2[sq][2] = md7;
        zsb_flip_mask_avx2[sq][3] = md9;
#endif

#if ZSB_HAS_BMI2
        /* [ZSB] Full line masks (including sq) and bit index of sq within each mask */
        uint64_t sqbit = 1ULL << sq;
        uint64_t f0 = mh | sqbit;
        uint64_t f1 = mv | sqbit;
        uint64_t f2 = md7 | sqbit;
        uint64_t f3 = md9 | sqbit;
        zsb_bmi2_line_mask[sq][0] = f0;
        zsb_bmi2_line_mask[sq][1] = f1;
        zsb_bmi2_line_mask[sq][2] = f2;
        zsb_bmi2_line_mask[sq][3] = f3;
        zsb_bmi2_line_pos[sq][0]  = (uint8_t)zsb_popcount64( f0 & ( sqbit - 1ULL ) );
        zsb_bmi2_line_pos[sq][1]  = (uint8_t)zsb_popcount64( f1 & ( sqbit - 1ULL ) );
        zsb_bmi2_line_pos[sq][2]  = (uint8_t)zsb_popcount64( f2 & ( sqbit - 1ULL ) );
        zsb_bmi2_line_pos[sq][3]  = (uint8_t)zsb_popcount64( f3 & ( sqbit - 1ULL ) );
#endif
    }

#if ZSB_HAS_BMI2
    /* [ZSB] Populate 8-bit line flip table (128 KB) and last_flip count table (2 KB) */
    for ( int pos = 0; pos < 8; pos++ ) {
        for ( int p8 = 0; p8 < 256; p8++ ) {
            /* last_flip count: all bits != pos are either P (1) or O (0) */
            int cnt = 0;
            for ( int i = pos + 1; i < 8; i++ ) {
                if ( p8 & ( 1 << i ) ) {
                    cnt += i - pos - 1;
                    break;
                }
            }
            for ( int i = pos - 1; i >= 0; i-- ) {
                if ( p8 & ( 1 << i ) ) {
                    cnt += pos - i - 1;
                    break;
                }
            }
            zsb_bmi2_last_flip_tbl[pos][p8] = (uint8_t)cnt;

            /* general flip mask: indexed by inner 6 bits of O (bits 1..6) */
            for ( int oi = 0; oi < 64; oi++ ) {
                int o8 = oi << 1;
                uint8_t flips = 0;
                uint8_t cand = 0;
                for ( int i = pos + 1; i < 8; i++ ) {
                    if ( o8 & ( 1 << i ) ) cand |= (uint8_t)( 1u << i );
                    else if ( p8 & ( 1 << i ) ) { flips |= cand; break; }
                    else break;
                }
                cand = 0;
                for ( int i = pos - 1; i >= 0; i-- ) {
                    if ( o8 & ( 1 << i ) ) cand |= (uint8_t)( 1u << i );
                    else if ( p8 & ( 1 << i ) ) { flips |= cand; break; }
                    else break;
                }
                zsb_bmi2_flip_tbl[pos][p8][oi] = flips;
            }
        }
    }
#endif

    init_edge_stability();
}



/*
   ZSB_BOARD_HASH
   [ZSB] Returns the hardware-fast 64-bit board hash for (P, O).
*/

uint64_t
zsb_board_hash( uint64_t P, uint64_t O ) {
    return zsb_hash_fast( P, O );
}

uint64_t zsb_flip_portable(int sq, uint64_t P, uint64_t O) {
    uint64_t sqbit = 1ULL << sq;
    uint64_t flips = 0;
    static const int dr[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    static const int dc[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    int r0 = ZSB_ROW(sq);
    int c0 = ZSB_COL(sq);
    (void)sqbit;

    for (int d = 0; d < 8; d++) {
        uint64_t cand = 0;
        int r = r0 + dr[d];
        int c = c0 + dc[d];
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            uint64_t bit = 1ULL << ZSB_SQ(r, c);
            if (O & bit) {
                cand |= bit;
            } else if (P & bit) {
                flips |= cand;
                break;
            } else {
                break;
            }
            r += dr[d];
            c += dc[d];
        }
    }
    return flips;
}

/* Extract A-file (col 0) or H-file (col 7) into low 8 bits */
ZSB_INLINE uint8_t extract_col0(uint64_t b) {
    return (uint8_t)(((b & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56);
}
ZSB_INLINE uint8_t extract_col7(uint64_t b) {
    return (uint8_t)(((b & 0x8080808080808080ULL) * 0x0002040810204081ULL) >> 56);
}
ZSB_INLINE uint64_t spread_col0(uint8_t x) {
    uint64_t r = 0;
    for (int i = 0; i < 8; i++)
        if (x & (1 << i)) r |= 1ULL << (i * 8);
    return r;
}
ZSB_INLINE uint64_t spread_col7(uint8_t x) {
    uint64_t r = 0;
    for (int i = 0; i < 8; i++)
        if (x & (1 << i)) r |= 1ULL << (i * 8 + 7);
    return r;
}

int zsb_get_stable_discs(uint64_t P, uint64_t O) {
    /* Fast sound lower bound on P's stable discs (modernized Zebra stable.c) */
    uint64_t edge_p = P & ZSB_EDGE_MASK;
    if (!(edge_p & ZSB_CORNER_MASK)) {
        /* Only check full edges if no corner owned by P */
        uint64_t occ = P | O;
        uint64_t stable = 0;
        if ((occ & 0x00000000000000ffULL) == 0x00000000000000ffULL)
            stable |= P & 0x00000000000000ffULL;
        if ((occ & 0xff00000000000000ULL) == 0xff00000000000000ULL)
            stable |= P & 0xff00000000000000ULL;
        if ((occ & 0x0101010101010101ULL) == 0x0101010101010101ULL)
            stable |= P & 0x0101010101010101ULL;
        if ((occ & 0x8080808080808080ULL) == 0x8080808080808080ULL)
            stable |= P & 0x8080808080808080ULL;
        return zsb_popcount64(stable);
    }

    uint64_t full = P | O;
    uint64_t stable = 0;

    /* 4 edges via table lookup */
    uint8_t s0 = zsb_edge_stable_table[P & 0xff][O & 0xff];
    uint8_t s7 = zsb_edge_stable_table[(P >> 56) & 0xff][(O >> 56) & 0xff];
    uint8_t sc0 = zsb_edge_stable_table[extract_col0(P)][extract_col0(O)];
    uint8_t sc7 = zsb_edge_stable_table[extract_col7(P)][extract_col7(O)];

    stable |= (uint64_t)s0;
    stable |= ((uint64_t)s7) << 56;
    stable |= spread_col0(sc0);
    stable |= spread_col7(sc7);

    /* Full lines along all 4 directions (discs on full lines cannot be flipped along that axis) */
    uint64_t l_horz = 0x00000000000000ffULL;
    uint64_t full_h = 0;
    for (int r = 0; r < 8; r++) {
        uint64_t rm = l_horz << (r * 8);
        if ((full & rm) == rm) full_h |= rm;
    }
    uint64_t full_v = 0;
    for (int c = 0; c < 8; c++) {
        uint64_t cm = 0x0101010101010101ULL << c;
        if ((full & cm) == cm) full_v |= cm;
    }

    /* Quick propagation (2 passes, sound: a disc is stable if all 4 axes are protected
       by either a full-line or an adjacent stable P disc on at least one side). */
    for (int pass = 0; pass < 4; pass++) {
        uint64_t ns = stable;
        uint64_t h  = full_h | 0x8181818181818181ULL | ((ns << 1) & 0xfefefefefefefefeULL) | ((ns >> 1) & 0x7f7f7f7f7f7f7f7fULL);
        uint64_t v  = full_v | 0xff000000000000ffULL | (ns << 8) | (ns >> 8);
        uint64_t d7 = ZSB_EDGE_MASK | ((ns << 7) & 0x7f7f7f7f7f7f7f00ULL) | ((ns >> 7) & 0x00fefefefefefefeULL);
        uint64_t d9 = ZSB_EDGE_MASK | ((ns << 9) & 0xfefefefefefefe00ULL) | ((ns >> 9) & 0x007f7f7f7f7f7f7fULL);
        ns |= P & h & v & d7 & d9;
        if (ns == stable) break;
        stable = ns;
    }

    return zsb_popcount64(stable);
}

bool zsb_parse_obf(const char *s, uint64_t *P, uint64_t *O, int *side_to_move) {
    char buf[65];
    int n = 0;
    const char *p = s;
    while (*p && n < 64) {
        if (*p == 'X' || *p == 'x' || *p == '*' || *p == 'B' || *p == 'b' ||
            *p == 'O' || *p == 'o' || *p == '-' || *p == '.' || *p == 'W' || *p == 'w') {
            buf[n++] = *p;
        }
        p++;
    }
    if (n != 64) return false;

    uint64_t black = 0, white = 0;
    for (int i = 0; i < 64; i++) {
        uint64_t bit = 1ULL << i;
        if (buf[i] == 'X' || buf[i] == 'x' || buf[i] == '*' || buf[i] == 'B' || buf[i] == 'b')
            black |= bit;
        else if (buf[i] == 'O' || buf[i] == 'o' || buf[i] == 'W' || buf[i] == 'w')
            white |= bit;
    }

    int stm = ZSB_BLACK;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == 'O' || *p == 'o' || *p == 'W' || *p == 'w')
        stm = ZSB_WHITE;

    if (stm == ZSB_BLACK) {
        *P = black; *O = white;
    } else {
        *P = white; *O = black;
    }
    if (side_to_move) *side_to_move = stm;
    return true;
}

void zsb_move_to_str(int sq, char out[4]) {
    if (sq == ZSB_PASS) {
        out[0] = 'P'; out[1] = 'A'; out[2] = '\0';
        return;
    }
    if (sq < 0 || sq >= 64) {
        out[0] = '?'; out[1] = '?'; out[2] = '\0';
        return;
    }
    out[0] = (char)('a' + ZSB_COL(sq));
    out[1] = (char)('1' + ZSB_ROW(sq));
    out[2] = '\0';
}

int zsb_str_to_move(const char *s) {
    if (!s || !s[0]) return ZSB_NO_MOVE;
    if ((s[0] == 'P' || s[0] == 'p') && (s[1] == 'A' || s[1] == 'a' || s[1] == 'S' || s[1] == 's' || s[1] == '\0'))
        return ZSB_PASS;
    int c = -1, r = -1;
    if (s[0] >= 'a' && s[0] <= 'h') c = s[0] - 'a';
    else if (s[0] >= 'A' && s[0] <= 'H') c = s[0] - 'A';
    if (s[1] >= '1' && s[1] <= '8') r = s[1] - '1';
    if (c < 0 || r < 0) return ZSB_NO_MOVE;
    return ZSB_SQ(r, c);
}

void zsb_print_board(uint64_t P, uint64_t O, int side_to_move) {
    uint64_t black = (side_to_move == ZSB_BLACK) ? P : O;
    uint64_t white = (side_to_move == ZSB_BLACK) ? O : P;
    uint64_t moves = zsb_get_moves(P, O);
    printf("  a b c d e f g h\n");
    for (int r = 0; r < 8; r++) {
        printf("%d ", r + 1);
        for (int c = 0; c < 8; c++) {
            uint64_t bit = 1ULL << ZSB_SQ(r, c);
            char ch = '.';
            if (black & bit) ch = 'X';
            else if (white & bit) ch = 'O';
            else if (moves & bit) ch = '*';
            printf("%c ", ch);
        }
        printf("%d\n", r + 1);
    }
    printf("  a b c d e f g h  (%s to move, X=%d O=%d)\n",
           side_to_move == ZSB_BLACK ? "X" : "O",
           zsb_popcount64(black), zsb_popcount64(white));
}
