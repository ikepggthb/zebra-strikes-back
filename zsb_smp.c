/*
   File:          zsb_smp.c

   Created:       December 25, 2026

   Modified:      December 25, 2026

   Author:        Zebra Strikes Back contributors
                  (Based on Zebra by Gunnar Andersson & Toshihiko Okuhara)

   Contents:      [ZSB] Lazy SMP endgame driver for original Zebra's real
                  end_game() solver (end.c) with per-thread _Thread_local
                  search state and shared lock-free 4-way XOR-keyed TT.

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



/* [ZSB] Active Lazy SMP thread count and calling thread ID (0 = main). */
int zsb_smp_threads = 1;
ZSB_TLS int zsb_thread_id = 0;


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
   [ZSB] Copies root board into the calling thread's _Thread_local Zebra state
   and initializes piece_count, disks_played, patterns, and Zobrist hash.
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
   ZSB_WORKER_ARGS
   [ZSB] Context passed to each Lazy SMP worker pthread.
*/

typedef struct {
  int thread_id;
  int root_board[128];
  int side_to_move;
  int score;
  int best_move;
  uint64_t node_count;
  _Atomic int *stop_flag;
} ZsbWorkerArgs;



/*
   ZSB_SMP_WORKER
   [ZSB] Worker thread running original Zebra's end_game() on the shared
   lock-free TT with its own _Thread_local board and search state.
*/

#ifdef ZSB_SMP_STATS
extern void zsb_smp_stats_reset( void );
extern void zsb_smp_stats_flush( void );
extern void zsb_smp_stats_print( int pos_idx );
#endif

static void *
zsb_smp_worker( void *arg ) {
  ZsbWorkerArgs *wa = (ZsbWorkerArgs *)arg;
  int mv;
  int winner;
  EvaluationType eval_info;

  zsb_thread_id = wa->thread_id;
  zsb_init_thread_board( wa->root_board, wa->side_to_move );
  set_output_mode( FALSE );

  /* [ZSB] Pure Lazy SMP: first thread to prove an exact result wins and stops others */
  mv = end_game( wa->side_to_move, FALSE, FALSE, FALSE, 0, &eval_info );
  wa->best_move = mv;
  wa->score = eval_info.score / 128;
  wa->node_count = (uint64_t)counter_value( &nodes );
#ifdef ZSB_SMP_STATS
  zsb_smp_stats_flush();
#endif

  if ( wa->stop_flag && !force_return && ( eval_info.type == EXACT_EVAL ) ) {
    winner = atomic_exchange_explicit( wa->stop_flag, wa->thread_id + 1, memory_order_acq_rel );
    if ( winner == 0 )
      force_return = 1;
  }

  return NULL;
}



/*
   ZSB_END_SOLVE_SMP
   [ZSB] Solves a single position using 1..N pure Lazy SMP threads running
   original Zebra's end_game() on the shared lock-free TT.
*/

static int
zsb_end_solve_smp( const int *root_board, int side_to_move,
                   int threads, int *out_score, uint64_t *out_nodes ) {
  int i;
  uint64_t total_n = 0;

  if ( threads < 1 )
    threads = 1;
  if ( threads > 64 )
    threads = 64;

  zsb_smp_threads = threads;
  zsb_thread_id = 0;
  force_return = 0;
  extern void zsb_reset_shared_wc( void );
  zsb_busy_clear();
  zsb_reset_shared_wc();
#ifdef ZSB_SMP_STATS
  zsb_smp_stats_reset();
#endif

  if ( threads == 1 ) {
    EvaluationType eval_info;
    zsb_init_thread_board( root_board, side_to_move );
    set_output_mode( FALSE );
    int mv = end_game( side_to_move, FALSE, FALSE, FALSE, 0, &eval_info );
    *out_score = eval_info.score / 128;
    *out_nodes = (uint64_t)counter_value( &nodes );
    return mv;
  }

  _Atomic int stop_flag = 0;
  ZsbWorkerArgs args[64];
  pthread_t tids[64];

  for ( i = 0; i < threads; i++ ) {
    args[i].thread_id = i;
    memcpy( args[i].root_board, root_board, sizeof( args[i].root_board ) );
    args[i].side_to_move = side_to_move;
    args[i].score = 0;
    args[i].best_move = 0;
    args[i].node_count = 0;
    args[i].stop_flag = &stop_flag;
  }

  /* Launch helper threads first, then run thread 0 on caller */
  for ( i = 1; i < threads; i++ )
    pthread_create( &tids[i], NULL, zsb_smp_worker, &args[i] );

  zsb_smp_worker( &args[0] );

  for ( i = 1; i < threads; i++ )
    pthread_join( tids[i], NULL );

  force_return = 0;

  for ( i = 0; i < threads; i++ )
    total_n += args[i].node_count;

  int win_idx = atomic_load_explicit( &stop_flag, memory_order_acquire ) - 1;
  if ( win_idx < 0 || win_idx >= threads )
    win_idx = 0;

#ifdef ZSB_SMP_STATS
  {
    static int zsb_stat_pos = 0;
    zsb_stat_pos++;
    zsb_smp_stats_print( zsb_stat_pos );
    fprintf( stderr, "  [WIN #%d] T%d | nodes:", zsb_stat_pos, win_idx );
    for ( i = 0; i < threads; i++ )
      fprintf( stderr, " T%d=%llu", i, (unsigned long long)args[i].node_count );
    fprintf( stderr, "\n" );
  }
#endif

  *out_score = args[win_idx].score;
  *out_nodes = total_n;
  return args[win_idx].best_move;
}



/*
   ZSB_SOLVE_OBF_FILE
   [ZSB] Initializes original Zebra + Z-Embed evaluation and solves every
   position in the given .obf file.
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

  fp = fopen( obf_path, "r" );
  if ( !fp ) {
    fprintf( stderr, "[ZSB] Error: cannot open %s\n", obf_path );
    return 1;
  }

  printf( "[ZSB] Original Zebra + 64-bit SIMD + Lock-Free TT + Z-Embed\n" );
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

    int score = 0;
    uint64_t pos_nodes = 0;
    double pt0 = zsb_now_sec();
    int mv = zsb_end_solve_smp( root_board, side, threads, &score, &pos_nodes );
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

  double elapsed = t1 - t0;
  printf( "[ZSB] Total: %d positions | %llu nodes | %.3fs | %.2f MNPS\n",
          count, (unsigned long long)sum_nodes, elapsed,
          ( elapsed > 0.0 ) ? ( (double)sum_nodes / ( elapsed * 1e6 ) ) : 0.0 );
  return 0;
}
