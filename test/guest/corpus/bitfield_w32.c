// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Heavy mixed W32/X64 arithmetic, UBFM/SBFM/BFM/EXTR, CCMP/CSEL/CSINC/CSNEG,
 * RBIT/REV/REV16/REV32/CLZ/CLS — compiled at BOTH -O0 (stack spills) and -O2. */
#include "corpus_common.h"

#ifndef TEST_NAME
#define TEST_NAME "bitfield_w32"
#endif

static uint64_t step_bitfields(uint64_t x, uint32_t w, uint64_t y) {
    uint64_t r_ubfx, r_sbfx, r_bfi = y, r_extr;
    uint32_t w_ubfx, w_sbfx, w_bfi = w, w_extr;
    uint64_t r_rbit, r_rev, r_rev16, r_rev32, r_clz, r_cls;
    uint32_t w_rbit, w_rev, w_rev16, w_clz, w_cls;
    uint64_t r_csel, r_csinc, r_csneg, r_csinv;

    __asm__ (
        "ubfx %x[ru], %x[x], #7, #19\n\t"
        "sbfx %x[rs], %x[x], #13, #23\n\t"
        "bfi  %x[rb], %x[x], #9, #17\n\t"
        "extr %x[re], %x[x], %x[y], #21\n\t"
        "ubfx %w[wu], %w[w], #3, #11\n\t"
        "sbfx %w[ws], %w[w], #5, #13\n\t"
        "bfi  %w[wb], %w[w], #11, #9\n\t"
        "extr %w[we], %w[w], %w[y], #13\n\t"
        : [ru]"=&r"(r_ubfx), [rs]"=&r"(r_sbfx), [rb]"+r"(r_bfi), [re]"=&r"(r_extr),
          [wu]"=&r"(w_ubfx), [ws]"=&r"(w_sbfx), [wb]"+r"(w_bfi), [we]"=&r"(w_extr)
        : [x]"r"(x), [y]"r"(y), [w]"r"(w)
    );

    __asm__ (
        "rbit  %x[xr],  %x[x]\n\t"
        "rev   %x[xv],  %x[x]\n\t"
        "rev16 %x[x16], %x[x]\n\t"
        "rev32 %x[x32], %x[x]\n\t"
        "clz   %x[xcz], %x[x]\n\t"
        "cls   %x[xcs], %x[x]\n\t"
        "rbit  %w[wr],  %w[w]\n\t"
        "rev   %w[wv],  %w[w]\n\t"
        "rev16 %w[w16], %w[w]\n\t"
        "clz   %w[wcz], %w[w]\n\t"
        "cls   %w[wcs], %w[w]\n\t"
        : [xr]"=&r"(r_rbit), [xv]"=&r"(r_rev), [x16]"=&r"(r_rev16),
          [x32]"=&r"(r_rev32), [xcz]"=&r"(r_clz), [xcs]"=&r"(r_cls),
          [wr]"=&r"(w_rbit), [wv]"=&r"(w_rev), [w16]"=&r"(w_rev16),
          [wcz]"=&r"(w_clz), [wcs]"=&r"(w_cls)
        : [x]"r"(x), [w]"r"(w)
    );

    __asm__ (
        "cmp   %x[x], %x[y]\n\t"
        "ccmp  %w[w], #23, #0x4, hi\n\t"
        "csel  %x[c0], %x[x], %x[y], gt\n\t"
        "csinc %x[c1], %x[x], %x[y], eq\n\t"
        "csneg %x[c2], %x[x], %x[y], lt\n\t"
        "csinv %x[c3], %x[x], %x[y], ge\n\t"
        : [c0]"=&r"(r_csel), [c1]"=&r"(r_csinc), [c2]"=&r"(r_csneg), [c3]"=&r"(r_csinv)
        : [x]"r"(x), [y]"r"(y), [w]"r"(w)
        : "cc"
    );

    /* Mixed W32 zero-extension & signed/unsigned division + shifts */
    uint32_t wsum = w_ubfx ^ w_sbfx ^ w_bfi ^ w_extr ^ w_rbit ^ w_rev ^ w_rev16;
    wsum = (wsum + (w_clz << 5) + w_cls) * 0x9e3779b1U;
    int32_t ws = (int32_t)wsum;
    int32_t wdiv = ws / ((int32_t)(w & 63) + 3);
    uint32_t wmod = wsum % ((w & 127) + 5);

    uint64_t acc = r_ubfx ^ r_sbfx ^ r_bfi ^ r_extr;
    acc ^= r_rbit + r_rev + r_rev16 + r_rev32;
    acc ^= (r_clz << 11) ^ (r_cls << 3);
    acc ^= r_csel + r_csinc - r_csneg + r_csinv;
    acc ^= (uint64_t)wsum | ((uint64_t)(uint32_t)wdiv << 32);
    acc += (uint64_t)wmod;
    return acc;
}

/* Extra stack-frame-heavy recursive helper for -O0 stress */
static uint64_t stack_mix(uint64_t a, uint32_t b, int depth) {
    uint64_t local[8];
    local[0] = a ^ (uint64_t)b;
    local[1] = (a >> 7) + ((uint64_t)b << 3);
    local[2] = step_bitfields(local[0], b, local[1]);
    local[3] = (uint32_t)(local[2] ^ (local[2] >> 32));
    local[4] = local[2] + local[3] * 17ULL;
    local[5] = (uint64_t)(int64_t)(int32_t)(b ^ (uint32_t)local[4]);
    local[6] = local[4] ^ local[5];
    local[7] = local[6] + (uint64_t)depth * 0x100000001b3ULL;
    if (depth <= 0) return local[7];
    return stack_mix(local[7], (uint32_t)(local[2] ^ b), depth - 1) ^ local[2];
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    uint64_t rng = 0xaabbccddeeff0011ULL;
    uint64_t h = fnv_init();

    /* Known exact sanity check: rbit(rbit(x)) == x, rev(rev(x)) == x */
    uint64_t sample = 0x0123456789abcdefULL, r1, r2;
    __asm__ ("rbit %0, %1\n\trbit %0, %0" : "=&r"(r1) : "r"(sample));
    __asm__ ("rev  %0, %1\n\trev  %0, %0" : "=&r"(r2) : "r"(sample));
    if (r1 != sample || r2 != sample) { fprintf(stderr, "FAIL rbit/rev\n"); return 1; }

    int iters = 15000 * scale;
    uint64_t x = 0x1234567890abcdefULL;
    uint64_t y = 0xfedcba0987654321ULL;
    for (int i = 0; i < iters; i++) {
        uint32_t w = (uint32_t)splitmix64(&rng);
        x = step_bitfields(x, w, y);
        y = (y ^ x) + 0x9e3779b97f4a7c15ULL;
        if ((i & 31) == 0) {
            x ^= stack_mix(x, w, 4);
            h = fnv_u64(h, x);
        }
    }
    h = fnv_u64(h, x ^ y);

    print_ok(TEST_NAME, h);
    return 0;
}
