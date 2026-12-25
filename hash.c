/*
   File:          hash.c

   Created:       June 29, 1997

   Modified:      November 15, 2005

   Author:        Gunnar Andersson (gunnar@radagast.se)
		  Toshihiko Okuhara

   Contents:      Routines manipulating the hash table

   This piece of software is released under the GPL.
   See the file COPYING for more information.
*/



#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "error.h"
#include "hash.h"
#include "macros.h"
#include "myrandom.h"
#include "safemem.h"
#include "search.h"



/* Substitute an old position with draft n if the new position has
   draft >= n-4 */
#define REPLACEMENT_OFFSET          4

/* An 8-bit mask to isolate the "draft" part of the hash table info. */
#define DRAFT_MASK                  255

#define KEY1_MASK                   0xFF000000u

#define SECONDARY_HASH( a )         ((a) ^ 1)

/* [ZSB BEGIN] Lock-free 4-way XOR-keyed 16-byte TT slot (64B cache line = 4 slots) */
#define ZSB_TT_WAYS                 4

typedef struct {
  _Atomic uint64_t key_xor_data;
  _Atomic uint64_t data;
} ZsbTTSlot;

static inline uint64_t
zsb_pack_tt_data( int eval, int m0, int m1, int draft, int sel, int flags ) {
  uint64_t d = (uint64_t)(uint32_t)eval;
  d |= (uint64_t)( (uint32_t)m0 & 0xffu ) << 32;
  d |= (uint64_t)( (uint32_t)m1 & 0xffu ) << 40;
  d |= (uint64_t)( (uint32_t)draft & 0x3fu ) << 48;
  d |= (uint64_t)( (uint32_t)sel & 0xfu ) << 54;
  d |= (uint64_t)( (uint32_t)flags & 0x3fu ) << 58;
  return d;
}

static inline void
zsb_unpack_tt_data( uint64_t d, uint64_t key64, HashEntry *entry ) {
  entry->key1 = (unsigned int)( key64 >> 32 );
  entry->key2 = (unsigned int)( key64 & 0xffffffffu );
  entry->eval = (int)(int32_t)( d & 0xffffffffu );
  entry->move[0] = (int)( ( d >> 32 ) & 0xffu );
  entry->move[1] = (int)( ( d >> 40 ) & 0xffu );
  entry->move[2] = 0;
  entry->move[3] = 0;
  entry->draft = (short)( ( d >> 48 ) & 0x3fu );
  entry->selectivity = (short)( ( d >> 54 ) & 0xfu );
  entry->flags = (short)( ( d >> 58 ) & 0x3fu );
}
/* [ZSB END] */



/* Global variables */

int hash_size;
ZSB_TLS unsigned int hash1;
ZSB_TLS unsigned int hash2;
unsigned int hash_value1[3][128];
unsigned int hash_value2[3][128];
unsigned int hash_put_value1[3][128];
unsigned int hash_put_value2[3][128];
unsigned int hash_flip1[128];
unsigned int hash_flip2[128];
unsigned int hash_color1[3];
unsigned int hash_color2[3];
unsigned int hash_flip_color1;
unsigned int hash_flip_color2;
ZSB_TLS unsigned int hash_diff1[MAX_SEARCH_DEPTH];
ZSB_TLS unsigned int hash_diff2[MAX_SEARCH_DEPTH];
ZSB_TLS unsigned int hash_stored1[MAX_SEARCH_DEPTH];
ZSB_TLS unsigned int hash_stored2[MAX_SEARCH_DEPTH];



/* Local variables */

static int hash_bits;
static int hash_mask;
static int rehash_count;
static ZSB_TLS unsigned int hash_trans1 = 0;
static ZSB_TLS unsigned int hash_trans2 = 0;
static ZsbTTSlot *zsb_tt_table;



/*
   INIT_HASH
   Allocate memory for the hash table.
*/

void
init_hash( int in_hash_bits ) {
  hash_bits = in_hash_bits;
  hash_size = 1 << hash_bits;
  hash_mask = hash_size - 1;
  /* [ZSB] 16-byte lock-free XOR-keyed slots, 4-way cluster (64B cache line) */
  zsb_tt_table =
    (ZsbTTSlot *) safe_malloc( (size_t)hash_size * sizeof( ZsbTTSlot ) );
  rehash_count = 0;
}


/*
  RESIZE_HASH
  Changes the size of the hash table.
*/

void
resize_hash( int new_hash_bits ) {
  free( zsb_tt_table );
  init_hash( new_hash_bits );
  setup_hash( TRUE );
}



/*
  POPCOUNT
*/

static unsigned int
popcount( unsigned int b ) {
  unsigned int n;

  for ( n = 0; b != 0; n++, b &= (b - 1) )
    ;

  return n;
}



/*
  GET_CLOSENESS
  Returns the closeness between the 64-bit integers (a0,a1) and (b0,b1).
  A closeness of 0 means that 32 bits differ.
*/


static unsigned int
get_closeness( unsigned int a0, unsigned int a1,
	   unsigned int b0, unsigned int b1 ) {
  return abs( popcount( a0 ^ b0 ) + popcount( a1 ^ b1 ) - 32 );
}



/*
   SETUP_HASH
   Determine randomized hash masks.
*/   

void
setup_hash( int clear ) {
  int i, j;
  int pos;
  int rand_index;
  const unsigned int max_pair_closeness = 10;
  const unsigned int max_zero_closeness = 9;
  unsigned int closeness;
  unsigned int random_pair[130][2];

  if ( clear )
    for ( i = 0; i < hash_size; i++ ) {
      atomic_store_explicit( &zsb_tt_table[i].key_xor_data, 0ULL, memory_order_relaxed );
      atomic_store_explicit( &zsb_tt_table[i].data, 0ULL, memory_order_relaxed );
    }

  rand_index = 0;
  while ( rand_index < 130 ) {
  TRY_AGAIN:
    random_pair[rand_index][0] = (my_random() << 3) + (my_random() >> 2);
    random_pair[rand_index][1] = (my_random() << 3) + (my_random() >> 2);

    closeness =
      get_closeness( random_pair[rand_index][0], random_pair[rand_index][1],
		     0, 0 );
    if ( closeness > max_zero_closeness )
      goto TRY_AGAIN;
    for ( i = 0; i < rand_index; i++ ) {
      closeness =
	get_closeness( random_pair[rand_index][0], random_pair[rand_index][1],
		       random_pair[i][0], random_pair[i][1] );
      if ( closeness > max_pair_closeness )
	goto TRY_AGAIN;
      closeness =
	get_closeness( random_pair[rand_index][0], random_pair[rand_index][1],
		       random_pair[i][1], random_pair[i][0] );
      if ( closeness > max_pair_closeness )
	goto TRY_AGAIN;
    }
    rand_index++;
  }

  rand_index = 0;

  for ( i = 0; i < 128; i++ ) {
    hash_value1[BLACKSQ][i] = 0;
    hash_value2[BLACKSQ][i] = 0;
    hash_value1[WHITESQ][i] = 0;
    hash_value2[WHITESQ][i] = 0;
  }
  for ( i = 1; i <= 8; i++ )
    for ( j = 1; j <= 8; j++ ) {
      pos = 10 * i + j;
      hash_value1[BLACKSQ][pos] = random_pair[rand_index][0];
      hash_value2[BLACKSQ][pos] = random_pair[rand_index][1];
      rand_index++;
      hash_value1[WHITESQ][pos] = random_pair[rand_index][0];
      hash_value2[WHITESQ][pos] = random_pair[rand_index][1];
      rand_index++;
    }
  for ( i = 0; i < 128; i++ ) {
    hash_flip1[i] = hash_value1[BLACKSQ][i] ^ hash_value1[WHITESQ][i];
    hash_flip2[i] = hash_value2[BLACKSQ][i] ^ hash_value2[WHITESQ][i];
  }

  hash_color1[BLACKSQ] = random_pair[rand_index][0];
  hash_color2[BLACKSQ] = random_pair[rand_index][1];
  rand_index++;
  hash_color1[WHITESQ] = random_pair[rand_index][0];
  hash_color2[WHITESQ] = random_pair[rand_index][1];
  rand_index++;

  hash_flip_color1 = hash_color1[BLACKSQ] ^ hash_color1[WHITESQ];
  hash_flip_color2 = hash_color2[BLACKSQ] ^ hash_color2[WHITESQ];

  for ( j = 0; j < 128; j++ ) {
    hash_put_value1[BLACKSQ][j] = hash_value1[BLACKSQ][j] ^ hash_flip_color1;
    hash_put_value2[BLACKSQ][j] = hash_value2[BLACKSQ][j] ^ hash_flip_color2;
    hash_put_value1[WHITESQ][j] = hash_value1[WHITESQ][j] ^ hash_flip_color1;
    hash_put_value2[WHITESQ][j] = hash_value2[WHITESQ][j] ^ hash_flip_color2;
  }
}


/*
  CLEAR_HASH_DRAFTS
  Resets the draft information for all entries in the hash table.
*/

void
clear_hash_drafts( void ) {
  int i;

  /* [ZSB] Clear draft field atomically (preserve XOR-key consistency) */
  for ( i = 0; i < hash_size; i++ ) {
    uint64_t kd = atomic_load_explicit( &zsb_tt_table[i].key_xor_data, memory_order_relaxed );
    uint64_t d  = atomic_load_explicit( &zsb_tt_table[i].data, memory_order_relaxed );
    uint64_t k  = kd ^ d;
    uint64_t nd = d & ~( 0x3fULL << 48 );
    atomic_store_explicit( &zsb_tt_table[i].key_xor_data, k ^ nd, memory_order_relaxed );
    atomic_store_explicit( &zsb_tt_table[i].data, nd, memory_order_relaxed );
  }
}


/*
   FREE_HASH
   Remove the hash table.
*/   

void
free_hash( void ) {
  free( zsb_tt_table );
}


/*
   DETERMINE_HASH_VALUES
   Calculates the hash codes for the given board position.
*/

void
determine_hash_values( int side_to_move,
		       const int *board ) {
  int i, j;

  hash1 = 0;
  hash2 = 0;
  for ( i = 1; i <= 8; i++ )
    for ( j = 1; j <= 8; j++ ) {
      int pos = 10 * i + j;
      switch ( board[pos] ) {
      case BLACKSQ:
        hash1 ^= hash_value1[BLACKSQ][pos];
        hash2 ^= hash_value2[BLACKSQ][pos];
        break;

      case WHITESQ:
        hash1 ^= hash_value1[WHITESQ][pos];
        hash2 ^= hash_value2[WHITESQ][pos];
        break;

      default:
        break;
      }
    }
  hash1 ^= hash_color1[side_to_move];
  hash2 ^= hash_color2[side_to_move];
}


/* [ZSB] Replaced wide_to_compact/compact_to_wide with zsb_pack_tt_data/zsb_unpack_tt_data */


/*
  SET_HASH_TRANSFORMATION
  Specify the hash code transformation masks. Changing these masks
  is the poor man's way to achieve the effect of clearing the hash
  table.
*/

void
set_hash_transformation( unsigned int trans1, unsigned int trans2 ) {
  hash_trans1 = trans1;
  hash_trans2 = trans2;
}


/*
   ZSB_TT_STORE_INTERNAL
   [ZSB] Lock-free 4-way XOR-keyed store with depth-preferred replacement.
*/

#ifndef ZSB_TT_PROTECT
#define ZSB_TT_PROTECT  1
#endif

static INLINE void
zsb_tt_store_internal( unsigned int code1, unsigned int code2,
                       int score, int m0, int m1, int flags,
                       int draft, int selectivity ) {
  uint64_t key64 = ( (uint64_t)code1 << 32 ) | (uint64_t)code2;
  unsigned int base = code1 & ( hash_mask & ~( ZSB_TT_WAYS - 1 ) );
  int target = -1;
  int victim = 0;
  int victim_draft = 256;
  int victim_sel = 15;
  int victim_flags = 0;
  int victim_eval = 0;
  int victim_prio = 0x7fffffff;
  int victim_same = 0;
  int w;

  for ( w = 0; w < ZSB_TT_WAYS; w++ ) {
    ZsbTTSlot *slot = &zsb_tt_table[base + w];
    uint64_t kd = atomic_load_explicit( &slot->key_xor_data, memory_order_relaxed );
    uint64_t d  = atomic_load_explicit( &slot->data, memory_order_relaxed );
    int sd = (int)( ( d >> 48 ) & 0x3fu );
    int ss = (int)( ( d >> 54 ) & 0xfu );
    int sf = (int)( ( d >> 58 ) & 0x3fu );
    if ( ( kd ^ d ) == key64 ) {
      target = w;
      victim_draft = sd;
      victim_sel = ss;
      victim_flags = sf;
      victim_eval = (int)(int32_t)( d & 0xffffffffu );
      victim_same = 1;
      break;
    }
#if ZSB_TT_PROTECT
    /* [ZSB] Prefer empty slots first, then protect exact endgame proofs */
    int prio = ( d == 0 ) ? -1 :
               ( sd << 2 ) + ( ( ss == 0 ) ? 2 : 0 ) + ( ( sf & EXACT_VALUE ) ? 1 : 0 );
    if ( prio < victim_prio ) {
      victim_prio = prio;
      victim_draft = sd;
      victim_sel = ss;
      victim_flags = sf;
      victim = w;
    }
#else
    if ( sd < victim_draft ) {
      victim_draft = sd;
      victim = w;
    }
#endif
  }
  if ( target < 0 )
    target = victim;

  int change_encouragement = ( flags & EXACT_VALUE ) ? 2 : 0;
#if ZSB_TT_PROTECT
  if ( victim_same ) {
    /* [ZSB] Monotonic protection: never downgrade exactness or bound strength */
    if ( ( victim_draft > draft ) && ( victim_sel <= selectivity ) )
      return;
    if ( victim_draft == draft ) {
      if ( victim_sel < selectivity )
        return;
      if ( victim_sel == selectivity ) {
        if ( ( victim_flags & EXACT_VALUE ) && !( flags & EXACT_VALUE ) )
          return;
        if ( !( flags & EXACT_VALUE ) ) {
          if ( ( victim_flags & LOWER_BOUND ) && ( flags & LOWER_BOUND ) &&
               ( score <= victim_eval ) )
            return;
          if ( ( victim_flags & UPPER_BOUND ) && ( flags & UPPER_BOUND ) &&
               ( score >= victim_eval ) )
            return;
        }
      }
    }
    if ( victim_draft > draft + change_encouragement + 2 )
      return;
  } else {
    /* [ZSB] Protect exact endgame cutoffs from selective eviction */
    if ( ( victim_sel == 0 ) && ( victim_flags & ENDGAME_SCORE ) &&
         ( selectivity > 0 ) && ( draft <= victim_draft + 4 ) )
      return;
    if ( victim_draft > draft + change_encouragement + REPLACEMENT_OFFSET )
      return;
  }
#else
  if ( victim_same ) {
    if ( victim_draft > draft + change_encouragement + 2 )
      return;
  } else {
    if ( victim_draft > draft + change_encouragement + REPLACEMENT_OFFSET )
      return;
  }
#endif

  uint64_t nd = zsb_pack_tt_data( score, m0, m1, draft, selectivity, flags );
  ZsbTTSlot *slot = &zsb_tt_table[base + target];
  if ( victim_same ) {
    uint64_t cur_d = atomic_load_explicit( &slot->data, memory_order_relaxed );
    if ( cur_d == nd )
      return;
  }
  atomic_store_explicit( &slot->key_xor_data, key64 ^ nd, memory_order_relaxed );
  atomic_store_explicit( &slot->data, nd, memory_order_relaxed );
}



/*
   ADD_HASH
   Add information to the hash table.
   [ZSB] Uses lock-free 4-way XOR-keyed atomic TT.
*/

void
add_hash( int reverse_mode,
	  int score,
	  int best,
	  int flags,
	  int draft,
	  int selectivity ) {
  unsigned int code1, code2;

  assert( abs( score ) != SEARCH_ABORT );

  if ( reverse_mode ) {
    code1 = hash2 ^ hash_trans2;
    code2 = hash1 ^ hash_trans1;
  }
  else {
    code1 = hash1 ^ hash_trans1;
    code2 = hash2 ^ hash_trans2;
  }

  zsb_tt_store_internal( code1, code2, score, best, 0, flags, draft, selectivity );
}


/*
   ADD_HASH_EXTENDED
   Add information to the hash table with up to 4 move hints.
   [ZSB] Uses lock-free 4-way XOR-keyed atomic TT (stores top 2 move hints).
*/

void
add_hash_extended( int reverse_mode, int score, int *best, int flags,
		   int draft, int selectivity ) {
  unsigned int code1, code2;

  if ( reverse_mode ) {
    code1 = hash2 ^ hash_trans2;
    code2 = hash1 ^ hash_trans1;
  }
  else {
    code1 = hash1 ^ hash_trans1;
    code2 = hash2 ^ hash_trans2;
  }

  zsb_tt_store_internal( code1, code2, score, best[0], best[1],
                         flags, draft, selectivity );
}


/*
   FIND_HASH
   Search the hash table for the current position.
   [ZSB] Probes 4-way cache-line cluster lock-free using XOR-key validation.
*/

void REGPARM(2)
find_hash( HashEntry *entry, int reverse_mode ) {
  unsigned int code1, code2;
  uint64_t key64;
  unsigned int base;
  int w;

  if ( reverse_mode ) {
    code1 = hash2 ^ hash_trans2;
    code2 = hash1 ^ hash_trans1;
  }
  else {
    code1 = hash1 ^ hash_trans1;
    code2 = hash2 ^ hash_trans2;
  }

  key64 = ( (uint64_t)code1 << 32 ) | (uint64_t)code2;
  base = code1 & ( hash_mask & ~( ZSB_TT_WAYS - 1 ) );

  for ( w = 0; w < ZSB_TT_WAYS; w++ ) {
    ZsbTTSlot *slot = &zsb_tt_table[base + w];
    uint64_t kd = atomic_load_explicit( &slot->key_xor_data, memory_order_relaxed );
    uint64_t d  = atomic_load_explicit( &slot->data, memory_order_relaxed );
    if ( ( kd ^ d ) == key64 ) {
      zsb_unpack_tt_data( d, key64, entry );
      return;
    }
  }

  entry->draft = NO_HASH_MOVE;
  entry->flags = UPPER_BOUND;
  entry->eval = INFINITE_EVAL;
  entry->move[0] = 44;
  entry->move[1] = 0;
  entry->move[2] = 0;
  entry->move[3] = 0;
}



/* [ZSB BEGIN] Lock-free TT bucket watch & in-flight busy table for pure Lazy SMP */

#define ZSB_BUSY_BITS  12
#define ZSB_BUSY_SIZE  ( 1u << ZSB_BUSY_BITS )
#define ZSB_BUSY_MASK  ( ZSB_BUSY_SIZE - 1u )

typedef struct {
  _Atomic uint64_t key;   /* full 64-bit key (LSB forced to 1) */
  _Atomic uint32_t mask;  /* active thread bitmask (1u << (tid & 31)) */
  _Atomic uint32_t ds;    /* bits 0..7: draft, 8..15: selectivity */
} ZsbBusySlot;

static ZsbBusySlot zsb_busy_table[ZSB_BUSY_SIZE];



/*
   ZSB_TT_WATCH_INIT
   Captures the 4-way TT bucket pointer and XOR verification key for
   the current board position so ancestors can be re-checked with a
   single 64-byte cache-line scan.
*/

void
zsb_tt_watch_init( ZsbWatch *w, int reverse_mode, int alpha, int beta,
                   int draft, int selectivity, int id ) {
  unsigned int code1, code2;
  unsigned int base;

  if ( reverse_mode ) {
    code1 = hash2 ^ hash_trans2;
    code2 = hash1 ^ hash_trans1;
  }
  else {
    code1 = hash1 ^ hash_trans1;
    code2 = hash2 ^ hash_trans2;
  }

  base = code1 & ( hash_mask & ~( ZSB_TT_WAYS - 1 ) );
  w->bucket = (const void *)&zsb_tt_table[base];
  w->key64 = ( (uint64_t)code1 << 32 ) | (uint64_t)code2;
  w->alpha = alpha;
  w->beta = beta;
  w->draft = (short)draft;
  w->selectivity = (short)selectivity;
  w->id = (short)id;
}



/*
   ZSB_TT_WATCH_CHECK
   Checks whether another thread has stored a valid cutoff (beta fail-high,
   alpha fail-low, or exact score) in the watched 4-way bucket.
*/

int
zsb_tt_watch_check( const ZsbWatch *w, int *out_eval, int *out_move ) {
  const ZsbTTSlot *bucket = (const ZsbTTSlot *)w->bucket;
  uint64_t key64 = w->key64;
  int i;

  for ( i = 0; i < ZSB_TT_WAYS; i++ ) {
    uint64_t kd = atomic_load_explicit( &bucket[i].key_xor_data,
                                        memory_order_relaxed );
    uint64_t d  = atomic_load_explicit( &bucket[i].data,
                                        memory_order_relaxed );
    if ( ( kd ^ d ) == key64 ) {
      int draft = (int)( ( d >> 48 ) & 0x3fu );
      int sel   = (int)( ( d >> 54 ) & 0xfu );
      int flags = (int)( ( d >> 58 ) & 0x3fu );
      int eval;

      if ( ( draft >= w->draft ) &&
           ( sel <= w->selectivity ) &&
           ( flags & ENDGAME_SCORE ) ) {
        eval = (int)(int32_t)( d & 0xffffffffu );
        if ( ( ( flags & ( EXACT_VALUE | LOWER_BOUND ) ) && ( eval >= w->beta ) ) ||
             ( ( flags & ( EXACT_VALUE | UPPER_BOUND ) ) && ( eval <= w->alpha ) ) ) {
          *out_eval = eval;
          *out_move = (int)( ( d >> 32 ) & 0xffu );
          return 1;
        }
      }
      return 0;
    }
  }
  return 0;
}



/*
   ZSB_BUSY_CLEAR
   Clears the advisory in-flight table before a new SMP search.
*/

void
zsb_busy_clear( void ) {
  unsigned int i;

  for ( i = 0; i < ZSB_BUSY_SIZE; i++ ) {
    atomic_store_explicit( &zsb_busy_table[i].key, 0, memory_order_relaxed );
    atomic_store_explicit( &zsb_busy_table[i].mask, 0, memory_order_relaxed );
    atomic_store_explicit( &zsb_busy_table[i].ds, 0, memory_order_relaxed );
  }
}



/*
   ZSB_BUSY_ENTER / ZSB_BUSY_LEAVE / ZSB_BUSY_CHECK
   Wait-free advisory tracking of (position, draft, selectivity) currently
   being searched. Each thread owns its own bit in `mask` so leaving never
   prematurely clears another thread's occupancy.
*/

void
zsb_busy_enter( unsigned int code1, unsigned int code2,
                int draft, int selectivity, int tid ) {
  unsigned int idx = ( code1 ^ code2 ) & ZSB_BUSY_MASK;
  uint64_t key64 = ( ( (uint64_t)code1 << 32 ) | (uint64_t)code2 ) | 1ULL;
  uint32_t bit = 1u << ( (unsigned int)tid & 31u );
  uint32_t new_ds = ( (uint32_t)( draft & 0xff ) ) |
                    ( (uint32_t)( selectivity & 0xff ) << 8 );
  ZsbBusySlot *slot = &zsb_busy_table[idx];
  uint32_t cur_mask = atomic_load_explicit( &slot->mask, memory_order_relaxed );

  if ( cur_mask == 0 ) {
    atomic_store_explicit( &slot->key, key64, memory_order_relaxed );
    atomic_store_explicit( &slot->ds, new_ds, memory_order_relaxed );
    atomic_fetch_or_explicit( &slot->mask, bit, memory_order_relaxed );
  }
  else if ( atomic_load_explicit( &slot->key, memory_order_relaxed ) == key64 ) {
    uint32_t cur_ds = atomic_load_explicit( &slot->ds, memory_order_relaxed );
    int cur_d = (int)( cur_ds & 0xffu );
    int cur_s = (int)( ( cur_ds >> 8 ) & 0xffu );

    atomic_fetch_or_explicit( &slot->mask, bit, memory_order_relaxed );
    if ( ( draft > cur_d ) || ( ( draft == cur_d ) && ( selectivity < cur_s ) ) )
      atomic_store_explicit( &slot->ds, new_ds, memory_order_relaxed );
  }
}



void
zsb_busy_leave( unsigned int code1, unsigned int code2, int tid ) {
  unsigned int idx = ( code1 ^ code2 ) & ZSB_BUSY_MASK;
  uint64_t key64 = ( ( (uint64_t)code1 << 32 ) | (uint64_t)code2 ) | 1ULL;
  uint32_t bit = 1u << ( (unsigned int)tid & 31u );
  ZsbBusySlot *slot = &zsb_busy_table[idx];

  if ( atomic_load_explicit( &slot->key, memory_order_relaxed ) == key64 )
    atomic_fetch_and_explicit( &slot->mask, ~bit, memory_order_relaxed );
}



int
zsb_busy_check( unsigned int code1, unsigned int code2,
                int draft, int selectivity, int tid ) {
  unsigned int idx = ( code1 ^ code2 ) & ZSB_BUSY_MASK;
  uint32_t bit = 1u << ( (unsigned int)tid & 31u );
  ZsbBusySlot *slot = &zsb_busy_table[idx];
  uint32_t cur_mask = atomic_load_explicit( &slot->mask, memory_order_relaxed );
  uint64_t key64;
  uint32_t cur_ds;
  int cur_d, cur_s;

  /* Fastest path: empty or only our own bit set */
  if ( ( cur_mask & ~bit ) == 0 )
    return 0;

  key64 = ( ( (uint64_t)code1 << 32 ) | (uint64_t)code2 ) | 1ULL;
  if ( atomic_load_explicit( &slot->key, memory_order_relaxed ) != key64 )
    return 0;

  cur_ds = atomic_load_explicit( &slot->ds, memory_order_relaxed );
  cur_d = (int)( cur_ds & 0xffu );
  cur_s = (int)( ( cur_ds >> 8 ) & 0xffu );

  return ( cur_d >= draft ) && ( cur_s <= selectivity );
}

/* [ZSB END] */
