/*
 * Zebra Strikes Back - Modern evolution of Zebra Othello/Reversi engine
 *
 * Original Zebra:
 *   Copyright (C) 1997-2005 Gunnar Andersson (gunnar@radagast.se)
 *   Contributions by Toshihiko Okuhara
 *
 * Zebra Strikes Back modifications:
 *   Copyright (C) 2026 Zebra Strikes Back contributors
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * File: platform.h
 * Portable SIMD/CPU/compiler abstraction targeting x86-64 (AVX2/BMI2),
 * ARM64 (NEON), and WebAssembly (SIMD128).
 */

#ifndef ZSB_PLATFORM_H
#define ZSB_PLATFORM_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdatomic.h>

#if defined(__x86_64__) && defined(__AVX2__)
#  define ZSB_HAS_AVX2 1
#  include <immintrin.h>
#else
#  define ZSB_HAS_AVX2 0
#endif

#if defined(__x86_64__) && defined(__BMI2__)
#  define ZSB_HAS_BMI2 1
#else
#  define ZSB_HAS_BMI2 0
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#  define ZSB_HAS_NEON 1
#  include <arm_neon.h>
#else
#  define ZSB_HAS_NEON 0
#endif

#if defined(__wasm_simd128__)
#  define ZSB_HAS_WASM_SIMD 1
#  include <wasm_simd128.h>
#else
#  define ZSB_HAS_WASM_SIMD 0
#endif

#if defined(_MSC_VER)
#  define ZSB_INLINE static __forceinline
#  define ZSB_ALIGN(n) __declspec(align(n))
#  define ZSB_LIKELY(x) (x)
#  define ZSB_UNLIKELY(x) (x)
#  define ZSB_PREFETCH(p) ((void)0)
#else
#  define ZSB_INLINE static inline __attribute__((always_inline))
#  define ZSB_ALIGN(n) __attribute__((aligned(n)))
#  define ZSB_LIKELY(x) __builtin_expect(!!(x), 1)
#  define ZSB_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define ZSB_PREFETCH(p) __builtin_prefetch((p), 0, 1)
#endif

ZSB_INLINE int zsb_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
#endif
}

ZSB_INLINE int zsb_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    static const int debruijn[64] = {
        0, 1, 48, 2, 57, 49, 28, 3, 61, 58, 50, 42, 38, 29, 17, 4,
        62, 55, 59, 36, 53, 51, 43, 22, 45, 39, 33, 30, 24, 18, 12, 5,
        63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21, 44, 32, 23, 11,
        46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19, 9, 13, 8, 7, 6
    };
    return debruijn[((x & (0ULL - x)) * 0x03f79d71b4cb0a89ULL) >> 58];
#endif
}

ZSB_INLINE uint64_t zsb_clear_lsb(uint64_t x) {
#if ZSB_HAS_BMI2 && defined(__BMI__)
    return _blsr_u64(x);
#else
    return x & (x - 1ULL);
#endif
}

ZSB_INLINE uint64_t zsb_next_bit(uint64_t *b) {
    uint64_t x = *b;
    uint64_t lsb = x & (0ULL - x);
    *b = x ^ lsb;
    return lsb;
}

ZSB_INLINE int zsb_pop_lsb(uint64_t *b) {
    uint64_t x = *b;
    int idx = zsb_ctz64(x);
    *b = zsb_clear_lsb(x);
    return idx;
}

/* 64-bit byte-swap / vertical flip */
ZSB_INLINE uint64_t zsb_bswap64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(x);
#else
    return ((x & 0x00000000000000ffULL) << 56) |
           ((x & 0x000000000000ff00ULL) << 40) |
           ((x & 0x0000000000ff0000ULL) << 24) |
           ((x & 0x00000000ff000000ULL) << 8)  |
           ((x & 0x000000ff00000000ULL) >> 8)  |
           ((x & 0x0000ff0000000000ULL) >> 24) |
           ((x & 0x00ff000000000000ULL) >> 40) |
           ((x & 0xff00000000000000ULL) >> 56);
#endif
}

/* Double-precision monotonic wall clock in seconds */
double zsb_now_sec(void);

#endif /* ZSB_PLATFORM_H */
