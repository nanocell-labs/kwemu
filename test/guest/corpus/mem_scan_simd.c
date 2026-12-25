// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* NEON vectorized memchr, memcmp, vcntq_u8 popcount, and 4-bit SIMD bit-packing/unpacking. */
#include "corpus_common.h"
#include <arm_neon.h>
#include <string.h>

static ssize_t simd_memchr(const uint8_t *p, size_t len, uint8_t needle) {
    uint8x16_t vn = vdupq_n_u8(needle);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        uint8x16_t eq = vceqq_u8(vld1q_u8(p + i), vn);
        if (vmaxvq_u8(eq) != 0) {
            for (size_t k = 0; k < 16; k++) if (p[i + k] == needle) return (ssize_t)(i + k);
        }
    }
    for (; i < len; i++) if (p[i] == needle) return (ssize_t)i;
    return -1;
}

static int simd_memcmp(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        uint8x16_t x = veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
        if (vmaxvq_u8(x) != 0) {
            for (size_t k = 0; k < 16; k++) {
                if (a[i + k] != b[i + k]) return (int)a[i + k] - (int)b[i + k];
            }
        }
    }
    for (; i < len; i++) {
        if (a[i] != b[i]) return (int)a[i] - (int)b[i];
    }
    return 0;
}

static uint64_t simd_popcnt(const uint8_t *p, size_t len) {
    uint64_t total = 0;
    size_t i = 0;
    while (i + 16 <= len) {
        uint16x8_t acc = vdupq_n_u16(0);
        size_t chunk = (len - i) / 16;
        if (chunk > 256) chunk = 256;
        for (size_t c = 0; c < chunk; c++) {
            uint8x16_t bits = vcntq_u8(vld1q_u8(p + i));
            acc = vpadalq_u8(acc, bits);
            i += 16;
        }
        total += vaddlvq_u16(acc);
    }
    for (; i < len; i++) total += (uint64_t)__builtin_popcount(p[i]);
    return total;
}

/* Pack pairs of 4-bit nibbles (values 0..15) into bytes using NEON vuzp + shift/or */
static void simd_pack4(const uint8_t *in, uint8_t *out, size_t n_nibbles) {
    size_t i = 0, o = 0;
    for (; i + 32 <= n_nibbles; i += 32, o += 16) {
        uint8x16_t v0 = vld1q_u8(in + i);
        uint8x16_t v1 = vld1q_u8(in + i + 16);
        uint8x16_t lo = vuzp1q_u8(v0, v1);
        uint8x16_t hi = vuzp2q_u8(v0, v1);
        vst1q_u8(out + o, vorrq_u8(vandq_u8(lo, vdupq_n_u8(0x0F)), vshlq_n_u8(hi, 4)));
    }
}

static void simd_unpack4(const uint8_t *in, uint8_t *out, size_t n_nibbles) {
    uint8x16_t mask = vdupq_n_u8(0x0F);
    size_t i = 0, o = 0;
    for (; o + 32 <= n_nibbles; i += 16, o += 32) {
        uint8x16_t p = vld1q_u8(in + i);
        uint8x16_t lo = vandq_u8(p, mask);
        uint8x16_t hi = vshrq_n_u8(p, 4);
        vst1q_u8(out + o,      vzip1q_u8(lo, hi));
        vst1q_u8(out + o + 16, vzip2q_u8(lo, hi));
    }
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t N = 32768;
    uint8_t *a = (uint8_t *)malloc(N);
    uint8_t *b = (uint8_t *)malloc(N);
    uint8_t *nib = (uint8_t *)malloc(N);
    uint8_t *pkd = (uint8_t *)malloc(N / 2);
    uint8_t *unp = (uint8_t *)malloc(N);

    uint64_t rng = 0x33445566778899aaULL;
    uint64_t h = fnv_init();

    for (size_t i = 0; i < N; i += 8) {
        uint64_t v = splitmix64(&rng);
        memcpy(a + i, &v, 8);
    }
    /* Ensure every byte in a/b is strictly < 0xFE so 0xFE is unique and maximal */
    for (size_t i = 0; i < N; i++) if (a[i] >= 0xFE) a[i] = 0xFD;
    memcpy(b, a, N);
    for (size_t i = 0; i < N; i++) nib[i] = a[i] & 0x0F;

    int rounds = 30 * scale;
    for (int r = 0; r < rounds; r++) {
        size_t pos = (size_t)(splitmix64(&rng) % (N - 17)) + 1;
        a[pos] = 0xFE;
        ssize_t found = simd_memchr(a, N, 0xFE);
        if (found != (ssize_t)pos) {
            fprintf(stderr, "FAIL memchr got=%zd want=%zu\n", found, pos);
            return 1;
        }
        int cmp = simd_memcmp(a, b, N);
        if (cmp <= 0) {
            fprintf(stderr, "FAIL memcmp expected >0 got=%d\n", cmp);
            return 1;
        }
        a[pos] = b[pos];
        if (simd_memcmp(a, b, N) != 0) {
            fprintf(stderr, "FAIL memcmp equal\n");
            return 1;
        }

        uint64_t pc = simd_popcnt(a, N);
        if (r == 0) {
            uint64_t pc_ref = 0;
            for (size_t i = 0; i < N; i++) pc_ref += (uint64_t)__builtin_popcount(a[i]);
            if (pc != pc_ref) { fprintf(stderr, "FAIL popcnt %llu vs %llu\n", (unsigned long long)pc, (unsigned long long)pc_ref); return 1; }
        }

        simd_pack4(nib, pkd, N);
        simd_unpack4(pkd, unp, N);
        if (memcmp(nib, unp, N) != 0) {
            fprintf(stderr, "FAIL pack4/unpack4 roundtrip\n");
            return 1;
        }
        nib[pos] = (nib[pos] + 1) & 0x0F;
        uint8_t mut = (uint8_t)((a[pos] ^ 0x55) & 0x7F);
        a[pos] = mut;
        b[pos] = mut;
        h = fnv_u64(h, (uint64_t)found ^ pc ^ pkd[pos >> 1]);
    }

    free(a); free(b); free(nib); free(pkd); free(unp);
    print_ok("mem_scan_simd", h);
    return 0;
}
