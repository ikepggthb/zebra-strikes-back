/*
   File:          zsb_smp.c

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] Persistent thread-pool multi-level YBWC (Young Brothers
                  Wait Concept) work-sharing driver for original Zebra's real
                  end_game() solver (end.c) using thread-local search state
                  and the lock-free 4-way XOR-keyed transposition table.

   License:       GNU General Public License v2 or later (see COPYING).
                  Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                  Zebra Strikes Back additions Copyright (C) 2026
                  Zebra Strikes Back contributors.
*/

#include <ctype.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bitboard.h"
#include "bitbmob.h"
#include "constant.h"
#include "counter.h"
#include "end.h"
#include "eval.h"
#include "getcoeff.h"
#include "globals.h"
#include "hash.h"
#include "midgame.h"
#include "moves.h"
#include "myrandom.h"
#include "patterns.h"
#include "probcut.h"
#include "search.h"
#include "stable.h"
#include "timer.h"
#include "unflip.h"
#include "zsb_eval.h"
#include "zsb_smp.h"



/* [ZSB] Active thread count, calling thread ID (0 = main), and idle count. */
int zsb_smp_threads = 1;
ZSB_TLS int zsb_thread_id = 0;
_Atomic int zsb_idle_workers = 0;

/* [ZSB] Multi-level YBWC split-point pool (persistent workers, zero create/join overhead). */
#define ZSB_MAX_SPLIT_POINTS 32

typedef struct {
  int in_use;
  int active;
  int active_workers;
  int level;
  int exp_depth;
  int remains;
  int node_board[128];
  int side_to_move;
  int sp_disks_played;
  int sp_pc[3];
  int sp_row_pat[8];
  int sp_col_pat[8];
  unsigned int sp_h1;
  unsigned int sp_h2;
  BitBoard my_bits;
  BitBoard opp_bits;
  int beta;
  int selectivity;
  int use_hash;
  int rem_moves[64];
  int rem_count;

  _Atomic int next_idx;
  _Atomic int cur_alpha;
  _Atomic int cutoff_hit;
  pthread_mutex_t res_mtx;
  int best;
  int best_move;
  int sel_cut;
  uint64_t worker_nodes[64];
} ZsbSplitPoint;

static ZsbSplitPoint g_sp_pool[ZSB_MAX_SPLIT_POINTS];
static pthread_mutex_t g_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pool_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_done_cond = PTHREAD_COND_INITIALIZER;
static pthread_t       g_workers[64];
static int             g_pool_started = 0;
static int             g_pool_shutdown = 0;
static int             g_pool_nthreads = 1;



/*
   ZSB_NOW_SEC
   [ZSB] Monotonic wall-clock timer in seconds.
*/

double
zsb_now_sec( void ) {
  struct timespec ts;
  clock_gettime( CLOCK_MONOTONIC, &ts );
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}



/*
   ZSB_INIT_THREAD_BOARD
   [ZSB] Copies board state into the calling thread's _Thread_local Zebra state
   and initializes piece_count, disks_played, flip_stack, patterns, and hash.
*/

static void
zsb_init_thread_board( const int *src_board, int side_to_move ) {
  int i, j;
  int b_cnt = 0, w_cnt = 0;

  for ( i = 0; i < 128; i++ )
    board[i] = OUTSIDE;
  for ( i = 1; i <= 8; i++ ) {
    for ( j = 1; j <= 8; j++ ) {
      int sq = 10 * i + j;
      board[sq] = src_board[sq];
      if ( board[sq] == BLACKSQ )
        b_cnt++;
      else if ( board[sq] == WHITESQ )
        w_cnt++;
    }
  }

  disks_played = ( b_cnt + w_cnt ) - 4;
  if ( disks_played < 0 )
    disks_played = 0;
  piece_count[BLACKSQ][disks_played] = b_cnt;
  piece_count[WHITESQ][disks_played] = w_cnt;
  piece_count[EMPTY][disks_played] = 64 - b_cnt - w_cnt;

  init_flip_stack();
  compute_line_patterns( board );
  determine_hash_values( side_to_move, board );
  nodes.hi = 0;
  nodes.lo = 0;
  evaluations.hi = 0;
  evaluations.lo = 0;
  setup_search();
}



/*
   ZSB_SP_SAVE_STATE / ZSB_SP_RESTORE_STATE
   [ZSB] Lightweight snapshot of a worker's thread-local board/search state
   around helping a nested split point (so recursion never clobbers parent).
*/

typedef struct {
  int saved_board[128];
  int saved_disks_played;
  int saved_pc[3];
  int saved_row_pat[8];
  int saved_col_pat[8];
  unsigned int saved_h1, saved_h2;
  MoveLink saved_eml[100];
  int **saved_fs;
} ZsbSavedState;

/*
   ZSB_SYNC_HELPER_BOARD
   [ZSB] Fast helper sync: copies board, hash, and piece counts from the split
   point without calling setup_search() (~47 KB memset) or recomputing patterns.
*/

static void
zsb_sync_helper_board( const ZsbSplitPoint *sp ) {
  memcpy( board, sp->node_board, sizeof( board ) );
  memcpy( row_pattern, sp->sp_row_pat, sizeof( row_pattern ) );
  memcpy( col_pattern, sp->sp_col_pat, sizeof( col_pattern ) );
  disks_played = sp->sp_disks_played;
  piece_count[BLACKSQ][disks_played] = sp->sp_pc[BLACKSQ];
  piece_count[WHITESQ][disks_played] = sp->sp_pc[WHITESQ];
  piece_count[EMPTY][disks_played]   = sp->sp_pc[EMPTY];
  hash1 = sp->sp_h1;
  hash2 = sp->sp_h2;
  init_flip_stack();
  zsb_prepare_end_state( board );
}


static void
zsb_sp_execute( ZsbSplitPoint *sp, int tid ) {
  uint64_t n_start = 0;
  int is_helper = ( tid != 0 );

  if ( is_helper ) {
    zsb_sync_helper_board( sp );
    n_start = (uint64_t)counter_value( &nodes );
  }

  for ( ;; ) {
    if ( atomic_load_explicit( &sp->cutoff_hit, memory_order_relaxed ) )
      break;
    int idx = atomic_fetch_add_explicit( &sp->next_idx, 1, memory_order_relaxed );
    if ( idx >= sp->rem_count )
      break;

    int move = sp->rem_moves[idx];
    int child_sc = FALSE;
    BitBoard new_my_bits, new_opp_bits;

    (void) make_move( sp->side_to_move, move, sp->use_hash );
    int sq64 = zsb_sq_to_64[move];
    uint64_t fl = zsb_flip( sq64, sp->my_bits.u64, sp->opp_bits.u64 );
    new_my_bits.u64 = sp->my_bits.u64 | fl | ( 1ULL << sq64 );
    new_opp_bits.u64 = sp->opp_bits.u64 & ~new_my_bits.u64;

    int a = atomic_load_explicit( &sp->cur_alpha, memory_order_relaxed );
    int val = -zsb_end_tree_search_child(
        sp->level + 1, sp->level + sp->exp_depth,
        new_opp_bits, new_my_bits, OPP( sp->side_to_move ),
        -( a + 1 ), -a, sp->selectivity, &child_sc, TRUE );

    if ( ( val > a ) && ( val < sp->beta ) &&
         !atomic_load_explicit( &sp->cutoff_hit, memory_order_relaxed ) ) {
      if ( sp->selectivity > 0 )
        val = -zsb_end_tree_search_child(
            sp->level + 1, sp->level + sp->exp_depth,
            new_opp_bits, new_my_bits, OPP( sp->side_to_move ),
            -sp->beta, INFINITE_EVAL, sp->selectivity, &child_sc, TRUE );
      else
        val = -zsb_end_tree_search_child(
            sp->level + 1, sp->level + sp->exp_depth,
            new_opp_bits, new_my_bits, OPP( sp->side_to_move ),
            -sp->beta, -val, sp->selectivity, &child_sc, TRUE );
    }

    unmake_move( sp->side_to_move, move );

    if ( val != SEARCH_ABORT && val != -SEARCH_ABORT ) {
      pthread_mutex_lock( &sp->res_mtx );
      if ( val > sp->best ) {
        sp->best = val;
        sp->best_move = move;
        if ( val > atomic_load_explicit( &sp->cur_alpha, memory_order_relaxed ) )
          atomic_store_explicit( &sp->cur_alpha, val, memory_order_relaxed );
        if ( val >= sp->beta ) {
          sp->sel_cut = child_sc;
          atomic_store_explicit( &sp->cutoff_hit, 1, memory_order_release );
        }
      }
      else if ( child_sc && ( sp->best < sp->beta ) ) {
        sp->sel_cut = TRUE;
      }
      pthread_mutex_unlock( &sp->res_mtx );
    }
  }

  if ( is_helper ) {
    uint64_t done = (uint64_t)counter_value( &nodes ) - n_start;
    pthread_mutex_lock( &sp->res_mtx );
    sp->worker_nodes[tid] += done;
    pthread_mutex_unlock( &sp->res_mtx );
  }
}



/*
   ZSB_POOL_WORKER_LOOP
   [ZSB] Persistent worker thread: sleeps until a split point with remaining
   work is available, picks the deepest (highest remains) active split point,
   helps execute sibling moves, and repeats.
*/

static void *
zsb_pool_worker_loop( void *arg ) {
  int tid = *(int *)arg;
  zsb_thread_id = tid;
  /* [ZSB] Initialize per-thread search tables once (not on every split point) */
  setup_search();

  for ( ;; ) {
    ZsbSplitPoint *best_sp = NULL;
    int best_remains = -1;
    int i;

    pthread_mutex_lock( &g_pool_mtx );
    for ( ;; ) {
      if ( g_pool_shutdown ) {
        pthread_mutex_unlock( &g_pool_mtx );
        return NULL;
      }
      best_sp = NULL;
      best_remains = -1;
      for ( i = 0; i < ZSB_MAX_SPLIT_POINTS; i++ ) {
        ZsbSplitPoint *sp = &g_sp_pool[i];
        if ( sp->in_use && sp->active &&
             !atomic_load_explicit( &sp->cutoff_hit, memory_order_relaxed ) &&
             atomic_load_explicit( &sp->next_idx, memory_order_relaxed ) < sp->rem_count ) {
          if ( sp->remains > best_remains ) {
            best_remains = sp->remains;
            best_sp = sp;
          }
        }
      }
      if ( best_sp ) {
        best_sp->active_workers++;
        break;
      }
      atomic_fetch_add_explicit( &zsb_idle_workers, 1, memory_order_relaxed );
      pthread_mutex_unlock( &g_pool_mtx );
      /* [ZSB] Brief spin before sleeping to avoid futex wakeup latency */
      {
        int spin;
        int found = 0;
        for ( spin = 0; spin < 4000; spin++ ) {
          for ( i = 0; i < ZSB_MAX_SPLIT_POINTS; i++ ) {
            ZsbSplitPoint *sp = &g_sp_pool[i];
            if ( sp->in_use && sp->active &&
                 !atomic_load_explicit( &sp->cutoff_hit, memory_order_relaxed ) &&
                 atomic_load_explicit( &sp->next_idx, memory_order_relaxed ) < sp->rem_count ) {
              found = 1;
              break;
            }
          }
          if ( found || g_pool_shutdown )
            break;
#if defined(__x86_64__) || defined(__i386__)
          __asm__ volatile( "pause" );
#endif
        }
        pthread_mutex_lock( &g_pool_mtx );
        if ( !found && !g_pool_shutdown ) {
          pthread_cond_wait( &g_pool_cond, &g_pool_mtx );
        }
      }
      atomic_fetch_sub_explicit( &zsb_idle_workers, 1, memory_order_relaxed );
    }
    pthread_mutex_unlock( &g_pool_mtx );

    zsb_sp_execute( best_sp, tid );

    pthread_mutex_lock( &g_pool_mtx );
    best_sp->active_workers--;
    if ( best_sp->active_workers == 0 )
      pthread_cond_broadcast( &g_done_cond );
    pthread_mutex_unlock( &g_pool_mtx );
  }
}



/*
   ZSB_POOL_INIT / ZSB_POOL_SHUTDOWN
   [ZSB] Starts and stops the persistent YBWC worker thread pool.
*/

static int g_worker_ids[64];

static void
zsb_pool_init( int threads ) {
  int i;

  if ( g_pool_started )
    return;
  if ( threads < 1 ) threads = 1;
  if ( threads > 64 ) threads = 64;

  g_pool_nthreads = threads;
  g_pool_shutdown = 0;
  memset( g_sp_pool, 0, sizeof( g_sp_pool ) );
  for ( i = 0; i < ZSB_MAX_SPLIT_POINTS; i++ )
    pthread_mutex_init( &g_sp_pool[i].res_mtx, NULL );

  atomic_store_explicit( &zsb_idle_workers, 0, memory_order_relaxed );
  for ( i = 1; i < threads; i++ ) {
    g_worker_ids[i] = i;
    pthread_create( &g_workers[i], NULL, zsb_pool_worker_loop, &g_worker_ids[i] );
  }
  g_pool_started = 1;
}

static void
zsb_pool_shutdown( void ) {
  int i;

  if ( !g_pool_started )
    return;
  pthread_mutex_lock( &g_pool_mtx );
  g_pool_shutdown = 1;
  pthread_cond_broadcast( &g_pool_cond );
  pthread_mutex_unlock( &g_pool_mtx );

  for ( i = 1; i < g_pool_nthreads; i++ )
    pthread_join( g_workers[i], NULL );
  for ( i = 0; i < ZSB_MAX_SPLIT_POINTS; i++ )
    pthread_mutex_destroy( &g_sp_pool[i].res_mtx );

  g_pool_started = 0;
}



/*
   ZSB_YBWC_SPLIT
   [ZSB] Allocates a split point if a worker is idle, broadcasts to the
   persistent pool, helps execute sibling moves on the caller thread, waits
   for all helpers on this split point to finish, and merges results/nodes.
*/

int
zsb_ybwc_split( const int *node_board,
                int side_to_move,
                int level,
                int exp_depth,
                int remains,
                BitBoard my_bits,
                BitBoard opp_bits,
                int alpha,
                int beta,
                int selectivity,
                int use_hash,
                const int *rem_moves,
                int rem_count,
                int *io_best,
                int *io_best_move,
                int *io_sel_cut ) {
  ZsbSplitPoint *sp = NULL;
  int i;

  if ( !g_pool_started || zsb_smp_threads <= 1 || rem_count < 2 )
    return 0;
  if ( atomic_load_explicit( &zsb_idle_workers, memory_order_relaxed ) <= 0 )
    return 0;

  pthread_mutex_lock( &g_pool_mtx );
  for ( i = 0; i < ZSB_MAX_SPLIT_POINTS; i++ ) {
    if ( !g_sp_pool[i].in_use ) {
      sp = &g_sp_pool[i];
      sp->in_use = 1;
      sp->active = 0;
      sp->active_workers = 0;
      break;
    }
  }
  pthread_mutex_unlock( &g_pool_mtx );

  if ( !sp )
    return 0;

  memcpy( sp->node_board, node_board, sizeof( sp->node_board ) );
  memcpy( sp->sp_row_pat, row_pattern, sizeof( sp->sp_row_pat ) );
  memcpy( sp->sp_col_pat, col_pattern, sizeof( sp->sp_col_pat ) );
  sp->side_to_move = side_to_move;
  sp->sp_disks_played = disks_played;
  sp->sp_pc[BLACKSQ] = piece_count[BLACKSQ][disks_played];
  sp->sp_pc[WHITESQ] = piece_count[WHITESQ][disks_played];
  sp->sp_pc[EMPTY]   = piece_count[EMPTY][disks_played];
  sp->sp_h1 = hash1;
  sp->sp_h2 = hash2;
  sp->level = level;
  sp->exp_depth = exp_depth;
  sp->remains = remains;
  sp->my_bits = my_bits;
  sp->opp_bits = opp_bits;
  sp->beta = beta;
  sp->selectivity = selectivity;
  sp->use_hash = use_hash;
  memcpy( sp->rem_moves, rem_moves, (size_t)rem_count * sizeof( int ) );
  sp->rem_count = rem_count;

  atomic_store_explicit( &sp->next_idx, 0, memory_order_relaxed );
  atomic_store_explicit( &sp->cur_alpha, MAX( *io_best, alpha ), memory_order_relaxed );
  atomic_store_explicit( &sp->cutoff_hit, 0, memory_order_relaxed );
  sp->best = *io_best;
  sp->best_move = *io_best_move;
  sp->sel_cut = *io_sel_cut;
  memset( sp->worker_nodes, 0, sizeof( sp->worker_nodes ) );

  /* Publish split point and wake idle workers */
  pthread_mutex_lock( &g_pool_mtx );
  sp->active = 1;
  pthread_cond_broadcast( &g_pool_cond );
  pthread_mutex_unlock( &g_pool_mtx );

  /* Caller executes sibling moves in parallel (tid=0 means keep caller state) */
  zsb_sp_execute( sp, 0 );

  /* Wait for all helpers attached to this split point to finish */
  pthread_mutex_lock( &g_pool_mtx );
  sp->active = 0;
  while ( sp->active_workers > 0 )
    pthread_cond_wait( &g_done_cond, &g_pool_mtx );
  sp->in_use = 0;
  pthread_mutex_unlock( &g_pool_mtx );

  /* Merge helper node counts and best result */
  for ( i = 1; i < g_pool_nthreads; i++ )
    nodes.lo += (unsigned int)sp->worker_nodes[i];
  adjust_counter( &nodes );

  *io_best = sp->best;
  *io_best_move = sp->best_move;
  *io_sel_cut = sp->sel_cut;
  return 1;
}



/*
   ZSB_PARSE_OBF_LINE
   [ZSB] Parses a single Edax/FFO .obf line into a Zebra board array.
   Returns 1 on success, 0 if the line is empty or invalid.
*/

static int
zsb_parse_obf_line( const char *line, int *out_board, int *out_side ) {
  int i, r, c;
  int len = (int)strlen( line );
  const char *p = line;

  while ( *p == ' ' || *p == '\t' )
    p++;
  if ( *p == '\0' || *p == '#' || *p == '\n' || *p == '\r' )
    return 0;
  if ( len < 66 )
    return 0;

  for ( i = 0; i < 128; i++ )
    out_board[i] = OUTSIDE;
  for ( i = 0; i < 64; i++ ) {
    r = ( i >> 3 ) + 1;
    c = ( i & 7 ) + 1;
    int sq = 10 * r + c;
    char ch = p[i];
    if ( ch == 'X' || ch == 'B' || ch == '*' || ch == 'x' || ch == 'b' )
      out_board[sq] = BLACKSQ;
    else if ( ch == 'O' || ch == 'W' || ch == 'o' || ch == 'w' )
      out_board[sq] = WHITESQ;
    else if ( ch == '-' || ch == '.' )
      out_board[sq] = EMPTY;
    else
      return 0;
  }

  p += 64;
  while ( *p == ' ' || *p == '\t' )
    p++;
  if ( *p == 'X' || *p == 'B' || *p == '*' || *p == 'x' || *p == 'b' )
    *out_side = BLACKSQ;
  else if ( *p == 'O' || *p == 'W' || *p == 'o' || *p == 'w' )
    *out_side = WHITESQ;
  else
    return 0;

  return 1;
}



/*
   ZSB_SOLVE_OBF_FILE
   [ZSB] Initializes original Zebra + Z-Embed evaluation and solves every
   position in the given .obf file using persistent-pool multi-level YBWC.
*/

int
zsb_solve_obf_file( const char *obf_path,
                    int threads,
                    int hash_bits,
                    const char *eval_path ) {
  FILE *fp;
  char line[1024];
  int root_board[128];
  int side;
  int count = 0;
  uint64_t sum_nodes = 0;
  double t0, t1;

  if ( hash_bits < 12 )
    hash_bits = 20;
  if ( threads < 1 )
    threads = 1;
  if ( threads > 64 )
    threads = 64;

  my_srandom( 1 );
  init_bitboard();
  init_patterns();
  init_moves();
  init_stable();
  init_mmx();
  init_hash( hash_bits );
  setup_hash( TRUE );
  setup_midgame();
  setup_end();
  init_probcut();

  init_timer();
  toggle_abort_check( FALSE );
  toggle_midgame_abort_check( FALSE );
  clear_panic_abort();
  start_move( 1e9, 0.0, 0 );
  toggle_midgame_hash_usage( TRUE, FALSE );

  if ( zsb_eval_zebra_init( eval_path && eval_path[0] ? eval_path : "data/zsb_eval.bin" ) != 0 ) {
    fprintf( stderr, "[ZSB] Warning: could not load Z-Embed eval, trying coeffs2.bin\n" );
  }
  /* [ZSB] Use fast linear head for shallow endgame move-ordering searches */
  zsb_eval_set_fast_linear( 1 );
  init_coeffs();

  zsb_smp_threads = threads;
  zsb_thread_id = 0;
  force_return = 0;
  if ( threads > 1 )
    zsb_pool_init( threads );

  fp = fopen( obf_path, "r" );
  if ( !fp ) {
    fprintf( stderr, "[ZSB] Error: cannot open %s\n", obf_path );
    zsb_pool_shutdown();
    return 1;
  }

  printf( "[ZSB] Original Zebra + AVX2 + Lock-Free TT + Multi-Level YBWC\n" );
  printf( "[ZSB] File: %s | Threads: %d | Hash: %d bits (%.1f MB)\n",
          obf_path, threads, hash_bits,
          (double)( (size_t)( 1 << hash_bits ) * 16 ) / ( 1024.0 * 1024.0 ) );
  fflush( stdout );

  t0 = zsb_now_sec();
  while ( fgets( line, sizeof( line ), fp ) ) {
    if ( !zsb_parse_obf_line( line, root_board, &side ) )
      continue;

    int empties = 0;
    int i, j;
    for ( i = 1; i <= 8; i++ )
      for ( j = 1; j <= 8; j++ )
        if ( root_board[10 * i + j] == EMPTY )
          empties++;

    EvaluationType eval_info;
    double pt0 = zsb_now_sec();
    zsb_init_thread_board( root_board, side );
    set_output_mode( FALSE );
    int mv = end_game( side, FALSE, FALSE, FALSE, 0, &eval_info );
    int score = eval_info.score / 128;
    uint64_t pos_nodes = (uint64_t)counter_value( &nodes );
    double pt1 = zsb_now_sec();

    count++;
    sum_nodes += pos_nodes;

    char mv_str[4] = "--";
    if ( mv >= 11 && mv <= 88 ) {
      mv_str[0] = (char)( 'a' + ( mv % 10 ) - 1 );
      mv_str[1] = (char)( '0' + ( mv / 10 ) );
      mv_str[2] = '\0';
    }
    printf( "  #%2d (%2de): %+3d  move=%s  nodes=%10llu  time=%.3fs  (%.2f MNPS)\n",
            count, empties, score, mv_str,
            (unsigned long long)pos_nodes, pt1 - pt0,
            ( pt1 > pt0 ) ? ( (double)pos_nodes / ( ( pt1 - pt0 ) * 1e6 ) ) : 0.0 );
    fflush( stdout );
  }
  t1 = zsb_now_sec();
  fclose( fp );
  zsb_pool_shutdown();

  double elapsed = t1 - t0;
  printf( "[ZSB] Total: %d positions | %llu nodes | %.3fs | %.2f MNPS\n",
          count, (unsigned long long)sum_nodes, elapsed,
          ( elapsed > 0.0 ) ? ( (double)sum_nodes / ( elapsed * 1e6 ) ) : 0.0 );
  return 0;
}
