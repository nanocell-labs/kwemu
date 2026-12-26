// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//
// Wave 17 Correctness Guest 4: SIMD Page-Boundary Guard (0..33B before PROT_NONE),
// SDIV/REV/RBIT, UMULH/SMULH, ADCS/SBCS, FMLA/SDOT/TBL, Strict IEEE-754 FP Edge
// Cases, and LL/SC Exclusive + LSE Atomics.

#define _GNU_SOURCE
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#define PAGE 4096UL

static uint64_t fnv64(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 0x100000001b3ULL;
}

// ---- Part A: SIMD Page-Boundary Guard (0..33B before PROT_NONE) ----

__attribute__((noinline))
static uint64_t test_simd_guard_boundary(void) {
    // 2 pages: page 0 = RW, page 1 = PROT_NONE guard page!
    uint8_t *region = (uint8_t *)mmap(NULL, 2 * PAGE, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) return 0;
    if (mprotect(region + PAGE, PAGE, PROT_NONE) != 0) return 0;

    uint8_t *guard = region + PAGE;
    // Also a second guarded pair for two-operand strcmp/strncmp/memcmp/strcpy/memcpy!
    uint8_t *region2 = (uint8_t *)mmap(NULL, 2 * PAGE, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region2 == MAP_FAILED) return 0;
    if (mprotect(region2 + PAGE, PAGE, PROT_NONE) != 0) return 0;
    uint8_t *guard2 = region2 + PAGE;

    uint64_t h = 0xcbf29ce484222325ULL;
    // Warm up & test every single offset d in 0..33 bytes before the PROT_NONE page!
    for (int round = 0; round < 32; round++) {
        for (size_t d = 0; d <= 33; d++) {
            // String of length d with NUL terminator at guard - 1!
            char *s1 = (char *)(guard - d - 1);
            char *s2 = (char *)(guard2 - d - 1);
            for (size_t i = 0; i < d; i++) {
                char ch = (char)('a' + ((i + (size_t)round) % 26));
                s1[i] = ch;
                s2[i] = ch;
            }
            s1[d] = '\0';
            s2[d] = '\0';

            // 1. strlen & strnlen right against PROT_NONE
            // (keep strnlen maxlen <= d + 1 because Zig's musl strnlen delegates to SIMD memchr(s, 0, n))
            size_t len = strlen(s1);
            if (len != d) return 0;
            size_t n1 = strnlen(s1, d + 1);
            size_t n2 = strnlen(s1, d);
            size_t n3 = strnlen(s1, d > 0 ? d - 1 : 0);
            if (n1 != d || n2 != d || n3 != (d > 0 ? d - 1 : 0)) return 0;
            h = fnv64(h, (uint64_t)(len + n1 + n2 + n3));

            // 2. memchr (present at NUL, present at start, absent with exact len d+1)
            void *p_nul = memchr(s1, '\0', d + 1);
            void *p_abs = memchr(s1, 'Z', d + 1);
            if (p_nul != (void *)(s1 + d) || p_abs != NULL) return 0;
            if (d > 0) {
                void *p_last = memchr(s1, (unsigned char)s1[d - 1], d);
                if (p_last == NULL) return 0;
                h = fnv64(h, (uint64_t)((uintptr_t)p_last - (uintptr_t)s1));
            }

            // 3. strcmp / strncmp / memcmp equal & differing at last byte
            if (strcmp(s1, s2) != 0) return 0;
            if (strncmp(s1, s2, d + 16) != 0) return 0;
            if (memcmp(s1, s2, d + 1) != 0) return 0;
            if (d > 0) {
                s2[d - 1] = (char)(s2[d - 1] + 1);
                int c1 = strcmp(s1, s2);
                int c2 = strncmp(s1, s2, d + 8);
                int c3 = memcmp(s1, s2, d);
                if (!(c1 < 0 && c2 < 0 && c3 < 0)) return 0;
                h = fnv64(h, (uint64_t)(c1 < 0) + (uint64_t)(c2 < 0) + (uint64_t)(c3 < 0));
            }

            // 4. strcpy & memcpy right into the tail ending at guard2 - 1
            memset(s2, '?', d + 1);
            strcpy(s2, s1);
            if (memcmp(s1, s2, d + 1) != 0) return 0;

            memset(s2, '!', d + 1);
            memcpy(s2, s1, d + 1);
            if (memcmp(s1, s2, d + 1) != 0) return 0;

            // 5. Overlapping memmove (forward dst > src AND backward dst < src) right up to guard!
            if (d >= 2) {
                // Forward overlap: move [guard - d - 3 .. guard - 3) -> [guard - d - 1 .. guard - 1)
                uint8_t *base_f = guard - d - 3;
                uint8_t ref[40];
                for (size_t i = 0; i < d + 3; i++) {
                    base_f[i] = (uint8_t)(0x30 + i + (size_t)round);
                    ref[i] = base_f[i];
                }
                memmove(base_f + 2, base_f, d + 1);
                for (size_t i = 0; i < d + 1; i++) {
                    if (base_f[2 + i] != ref[i]) return 0;
                    h = fnv64(h, base_f[2 + i]);
                }
                // Backward overlap: move [guard - d - 1 .. guard) -> [guard - d - 3 .. guard - 2)
                for (size_t i = 0; i < d + 3; i++) {
                    base_f[i] = (uint8_t)(0x60 + i + (size_t)round);
                    ref[i] = base_f[i];
                }
                memmove(base_f, base_f + 2, d + 1);
                for (size_t i = 0; i < d + 1; i++) {
                    if (base_f[i] != ref[2 + i]) return 0;
                    h = fnv64(h, base_f[i]);
                }
            }
        }
    }

    (void)munmap(region, 2 * PAGE);
    (void)munmap(region2, 2 * PAGE);
    return h;
}

// ---- Part B: SDIV/UDIV, REV/RBIT, UMULH/SMULH, ADCS/SBCS ----

__attribute__((noinline))
static uint64_t test_alu_widemul_carry(void) {
    uint64_t h = 0xcbf29ce484222325ULL;

    // 1. SDIV / UDIV edge cases (INT64_MIN / -1, INT32_MIN / -1, div-by-zero -> 0, never trap!)
    static const int64_t sdiv_a[] = {INT64_MIN, INT64_MAX, -1, 0, 1, -7, 0x123456789abcdef0LL};
    static const int64_t sdiv_b[] = {0, -1, 1, 2, -2, INT64_MIN, INT64_MAX};
    for (int rep = 0; rep < 32; rep++) {
        for (size_t i = 0; i < 7; i++) {
            for (size_t j = 0; j < 7; j++) {
                int64_t a = sdiv_a[i], b = sdiv_b[j];
                int64_t qs;
                uint64_t qu;
                int32_t qs32;
                uint32_t qu32;
                __asm__ volatile(
                    "sdiv %0, %4, %5\n\t"
                    "udiv %1, %4, %5\n\t"
                    "sdiv %w2, %w4, %w5\n\t"
                    "udiv %w3, %w4, %w5\n\t"
                    : "=&r"(qs), "=&r"(qu), "=&r"(qs32), "=&r"(qu32)
                    : "r"(a), "r"(b));
                if (b == 0 && (qs != 0 || qu != 0)) return 0;
                if (a == INT64_MIN && b == -1 && qs != INT64_MIN) return 0;
                h = fnv64(h, (uint64_t)qs);
                h = fnv64(h, qu);
                h = fnv64(h, (uint32_t)qs32);
                h = fnv64(h, qu32);
            }
        }
    }

    // 2. REV / REV32 / REV16 / RBIT (32-bit & 64-bit)
    static const uint64_t vals[] = {
        0ULL, 1ULL, 0xffffffffffffffffULL, 0x0123456789abcdefULL,
        0x80000001ffffffffULL, 0xdeadbeefcafebabeULL, 0x55aa00ff33cc0f0fULL,
    };
    for (int rep = 0; rep < 256; rep++) {
        for (size_t i = 0; i < 7; i++) {
            uint64_t v = vals[i] ^ (uint64_t)rep;
            uint64_t r64, r32, r16, rb64;
            uint32_t rw, rbw;
            __asm__ volatile(
                "rev %0, %6\n\t"
                "rev32 %1, %6\n\t"
                "rev16 %2, %6\n\t"
                "rbit %3, %6\n\t"
                "rev %w4, %w6\n\t"
                "rbit %w5, %w6\n\t"
                : "=&r"(r64), "=&r"(r32), "=&r"(r16), "=&r"(rb64), "=&r"(rw), "=&r"(rbw)
                : "r"(v));
            // Double-RBIT and double-REV must be exact identity!
            uint64_t check_rb, check_rv;
            __asm__ volatile("rbit %0, %2\n\t rev %1, %3" : "=&r"(check_rb), "=&r"(check_rv) : "r"(rb64), "r"(r64));
            if (check_rb != v || check_rv != v) return 0;
            h = fnv64(h, r64 ^ r32 ^ r16 ^ rb64 ^ rw ^ rbw);
        }
    }

    // 3. UMULH / SMULH + fused MUL+UMULH / MUL+SMULH over adversarial pairs
    static const uint64_t mul_vals[] = {
        0ULL, 1ULL, (uint64_t)-1LL, (uint64_t)INT64_MIN, (uint64_t)INT64_MAX,
        UINT64_MAX, 0x80000001ffffffffULL, 0x7fffffff80000001ULL,
        0xdeadbeefcafebabeULL, 0x00000000ffffffffULL,
    };
    for (int rep = 0; rep < 64; rep++) {
        for (size_t i = 0; i < 10; i++) {
            for (size_t j = 0; j < 10; j++) {
                uint64_t a = mul_vals[i], b = mul_vals[j];
                uint64_t ulo, uhi, slo, shi;
                __asm__ volatile(
                    "mul %0, %4, %5\n\t"
                    "umulh %1, %4, %5\n\t"
                    "mul %2, %4, %5\n\t"
                    "smulh %3, %4, %5\n\t"
                    : "=&r"(ulo), "=&r"(uhi), "=&r"(slo), "=&r"(shi)
                    : "r"(a), "r"(b));
                // Verify against __uint128_t / __int128_t
                unsigned __int128 up = (unsigned __int128)a * (unsigned __int128)b;
                __int128 sp = (__int128)(int64_t)a * (__int128)(int64_t)b;
                if (ulo != (uint64_t)up || uhi != (uint64_t)(up >> 64)) return 0;
                if (slo != (uint64_t)sp || shi != (uint64_t)((unsigned __int128)sp >> 64)) return 0;
                h = fnv64(h, uhi ^ shi ^ ulo);
            }
        }
    }

    // 4. Multi-limb ADDS + ADCS + ADCS + ADC & SUBS + SBCS + SBCS + SBC carry chains + NZCV
    static const uint64_t limbs[4][4] = {
        {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX},
        {1ULL, 0ULL, 0ULL, 0ULL},
        {0x8000000000000000ULL, 0xffffffffffffffffULL, 0x7fffffffffffffffULL, 0ULL},
        {0xdeadbeefcafebabeULL, 0x0123456789abcdefULL, 0xffffffffffffffffULL, 0x8000000000000000ULL},
    };
    for (int rep = 0; rep < 64; rep++) {
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                uint64_t a0 = limbs[i][0], a1 = limbs[i][1], a2 = limbs[i][2], a3 = limbs[i][3];
                uint64_t b0 = limbs[j][0], b1 = limbs[j][1], b2 = limbs[j][2], b3 = limbs[j][3];
                uint64_t r0, r1, r2, r3, nzcv_a, nzcv_s;
                __asm__ volatile(
                    "adds %0, %5, %9\n\t"
                    "adcs %1, %6, %10\n\t"
                    "adcs %2, %7, %11\n\t"
                    "adcs %3, %8, %12\n\t"
                    "mrs %4, nzcv\n\t"
                    : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(nzcv_a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3)
                    : "cc");
                h = fnv64(h, r0); h = fnv64(h, r1); h = fnv64(h, r2); h = fnv64(h, r3);
                h = fnv64(h, nzcv_a & 0xf0000000ULL);
                // Subtract back b -> MUST recover exact original (a0..a3)!
                uint64_t s0, s1, s2, s3;
                __asm__ volatile(
                    "subs %0, %5, %9\n\t"
                    "sbcs %1, %6, %10\n\t"
                    "sbcs %2, %7, %11\n\t"
                    "sbcs %3, %8, %12\n\t"
                    "mrs %4, nzcv\n\t"
                    : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(nzcv_s)
                    : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(b0), "r"(b1), "r"(b2), "r"(b3)
                    : "cc");
                if (s0 != a0 || s1 != a1 || s2 != a2 || s3 != a3) return 0;
                h = fnv64(h, nzcv_s & 0xf0000000ULL);
            }
        }
    }
    return h;
}

// ---- Part C: FMLA / SDOT / TBL + Strict IEEE-754 FP Edge Cases ----

__attribute__((noinline))
static uint64_t test_simd_and_fp(uint64_t *out_strict_fp) {
    uint64_t h = 0xcbf29ce484222325ULL;

    // 1. FMLA (v.4s), SDOT (v.4s, v.16b, v.16b), TBL (v.16b including OOB >= 16 -> 0!)
    float fa[4] = {1.5f, -2.25f, 0.5f, 4.0f};
    float fb[4] = {2.0f, 3.0f, -4.0f, 0.25f};
    float fc[4] = {0.25f, -1.0f, 10.0f, -0.5f};
    int8_t da[16] = {1, -2, 3, -4, 5, -6, 7, -8, 127, -128, 1, -1, 64, -64, 32, -32};
    int8_t db[16] = {2, 3, -1, 4, -5, 6, -7, 8, 1, -1, 127, -128, -2, 2, -3, 3};
    int32_t dc[4] = {10, -20, 30, -40};
    uint8_t tbl_src[16] = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
                           0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f};
    uint8_t tbl_idx[16] = {15, 0, 16, 255, 7, 8, 17, 1, 14, 128, 3, 2, 16, 15, 1, 99};
    uint8_t tbl_out[16];

    for (int rep = 0; rep < 256; rep++) {
        __asm__ volatile(
            "ld1 {v0.4s}, [%0]\n\t"
            "ld1 {v1.4s}, [%1]\n\t"
            "ld1 {v2.4s}, [%2]\n\t"
            "fmla v2.4s, v0.4s, v1.4s\n\t"
            "st1 {v2.4s}, [%2]\n\t"
            :
            : "r"(fa), "r"(fb), "r"(fc)
            : "v0", "v1", "v2", "memory");
        __asm__ volatile(
            ".arch armv8.2-a+dotprod\n\t"
            "ld1 {v0.16b}, [%0]\n\t"
            "ld1 {v1.16b}, [%1]\n\t"
            "ld1 {v2.4s}, [%2]\n\t"
            "sdot v2.4s, v0.16b, v1.16b\n\t"
            "st1 {v2.4s}, [%2]\n\t"
            :
            : "r"(da), "r"(db), "r"(dc)
            : "v0", "v1", "v2", "memory");
        __asm__ volatile(
            "ld1 {v0.16b}, [%0]\n\t"
            "ld1 {v1.16b}, [%1]\n\t"
            "tbl v2.16b, {v0.16b}, v1.16b\n\t"
            "st1 {v2.16b}, [%2]\n\t"
            :
            : "r"(tbl_src), "r"(tbl_idx), "r"(tbl_out)
            : "v0", "v1", "v2", "memory");
    }
    // Check TBL OOB indices (>= 16) MUST be 0!
    if (tbl_out[2] != 0 || tbl_out[3] != 0 || tbl_out[6] != 0 || tbl_out[9] != 0 || tbl_out[12] != 0 || tbl_out[15] != 0)
        return 0;
    if (tbl_out[0] != 0x0f || tbl_out[1] != 0x10) return 0;

    for (int i = 0; i < 4; i++) {
        uint32_t fb_bits = 0;
        memcpy(&fb_bits, &fc[i], 4);
        h = fnv64(h, fb_bits);
        h = fnv64(h, (uint32_t)dc[i]);
    }
    for (int i = 0; i < 16; i++) h = fnv64(h, tbl_out[i]);

    // 2. Strict IEEE-754 edge cases: NaN, -0.0, +/-Inf, FCMP NZCV, FCVTZS/FCVTZU saturation
    static const uint64_t fp_bits[8] = {
        0x0000000000000000ULL, // +0.0
        0x8000000000000000ULL, // -0.0
        0x7ff0000000000000ULL, // +Inf
        0xfff0000000000000ULL, // -Inf
        0x7ff8000000000000ULL, // qNaN
        0x7ff0000000000001ULL, // sNaN
        0x43e0000000000000ULL, // 2^63 (overflows INT64_MAX)
        0xc3e0000000000001ULL, // < INT64_MIN
    };
    uint64_t hs = 0xcbf29ce484222325ULL;
    for (int rep = 0; rep < 32; rep++) {
        for (int i = 0; i < 8; i++) {
            double a;
            memcpy(&a, &fp_bits[i], 8);
            int64_t cvt_s;
            uint64_t cvt_u;
            __asm__ volatile(
                "fcvtzs %0, %d2\n\t"
                "fcvtzu %1, %d2\n\t"
                : "=&r"(cvt_s), "=&r"(cvt_u)
                : "w"(a));
            // Saturation invariants: NaN -> 0; +Inf -> INT64_MAX/UINT64_MAX; -Inf -> INT64_MIN/0
            if ((i == 4 || i == 5) && (cvt_s != 0 || cvt_u != 0)) return 0;
            if (i == 2 && (cvt_s != INT64_MAX || cvt_u != UINT64_MAX)) return 0;
            if (i == 3 && (cvt_s != INT64_MIN || cvt_u != 0)) return 0;
            h = fnv64(h, (uint64_t)cvt_s);
            h = fnv64(h, cvt_u);

            for (int j = 0; j < 8; j++) {
                double b;
                memcpy(&b, &fp_bits[j], 8);
                uint64_t nzcv;
                double mn, mx, mnnm, mxnm;
                __asm__ volatile(
                    "fcmp %d5, %d6\n\t"
                    "mrs %0, nzcv\n\t"
                    "fmin %d1, %d5, %d6\n\t"
                    "fmax %d2, %d5, %d6\n\t"
                    "fminnm %d3, %d5, %d6\n\t"
                    "fmaxnm %d4, %d5, %d6\n\t"
                    : "=&r"(nzcv), "=&w"(mn), "=&w"(mx), "=&w"(mnnm), "=&w"(mxnm)
                    : "w"(a), "w"(b)
                    : "cc");
                // FCMP with NaN MUST produce NZCV = 0x30000000 (C=1, V=1)!
                if ((i == 4 || i == 5 || j == 4 || j == 5) && ((nzcv & 0xf0000000ULL) != 0x30000000ULL))
                    return 0;
                h = fnv64(h, nzcv & 0xf0000000ULL);
                uint64_t b1, b2, b3, b4;
                memcpy(&b1, &mn, 8);
                memcpy(&b2, &mx, 8);
                memcpy(&b3, &mnnm, 8);
                memcpy(&b4, &mxnm, 8);
                // Canonicalize NaN payloads for cross-backend comparison while keeping sign/-0.0 exact!
                if (isnan(mn)) b1 = 0x7ff8000000000000ULL;
                if (isnan(mx)) b2 = 0x7ff8000000000000ULL;
                if (isnan(mnnm)) b3 = 0x7ff8000000000000ULL;
                if (isnan(mxnm)) b4 = 0x7ff8000000000000ULL;
                hs = fnv64(hs, b1);
                hs = fnv64(hs, b2);
                hs = fnv64(hs, b3);
                hs = fnv64(hs, b4);
            }
        }
    }
    *out_strict_fp = hs;
    return h;
}

// ---- Part D: LL/SC Exclusive (LDAXR/STLXR + Invalidation) & LSE Atomics ----

__attribute__((noinline))
static uint64_t test_atomics_llsc_lse(void) {
    uint64_t h = 0xcbf29ce484222325ULL;
    _Alignas(16) uint64_t mem[4] = {100ULL, 200ULL, 300ULL, 400ULL};

    // 1. Hot LDAXR + ADD + STLXR loop (64-bit and 32-bit)
    for (int i = 0; i < 2000; i++) {
        uint64_t old64, new64;
        uint32_t st64;
        __asm__ volatile(
            "1: ldaxr %0, [%3]\n\t"
            "   add %1, %0, #3\n\t"
            "   stlxr %w2, %1, [%3]\n\t"
            "   cbnz %w2, 1b\n\t"
            : "=&r"(old64), "=&r"(new64), "=&r"(st64)
            : "r"(&mem[0])
            : "memory");
        h = fnv64(h, old64 ^ new64);
    }
    if (mem[0] != 100ULL + 2000ULL * 3ULL) return 0;

    // 2. Exclusive reservation invalidation checks (MUST return status = 1 and NOT store!)
    // 2a. CLREX between LDAXR and STLXR -> status == 1
    for (int i = 0; i < 64; i++) {
        uint64_t before = mem[1];
        uint64_t loaded;
        uint32_t st;
        __asm__ volatile(
            "ldaxr %0, [%2]\n\t"
            "clrex\n\t"
            "stlxr %w1, %3, [%2]\n\t"
            : "=&r"(loaded), "=&r"(st)
            : "r"(&mem[1]), "r"(0xbadbadULL)
            : "memory");
        if (st != 1 || mem[1] != before) return 0;
        h = fnv64(h, loaded ^ st);
    }
    // 2b. Wrong address between LDAXR [&mem[1]] and STLXR [&mem[2]] -> status == 1
    for (int i = 0; i < 64; i++) {
        uint64_t before = mem[2];
        uint64_t loaded;
        uint32_t st;
        __asm__ volatile(
            "ldaxr %0, [%2]\n\t"
            "stlxr %w1, %4, [%3]\n\t"
            : "=&r"(loaded), "=&r"(st)
            : "r"(&mem[1]), "r"(&mem[2]), "r"(0xbadbadULL)
            : "memory");
        if (st != 1 || mem[2] != before) return 0;
        h = fnv64(h, loaded ^ st);
    }
    // 2c. Wrong size: 64-bit LDAXR followed by 32-bit STLXR -> status == 1
    for (int i = 0; i < 64; i++) {
        uint64_t before = mem[1];
        uint64_t loaded;
        uint32_t st;
        __asm__ volatile(
            "ldaxr %0, [%2]\n\t"
            "stlxr %w1, %w3, [%2]\n\t"
            : "=&r"(loaded), "=&r"(st)
            : "r"(&mem[1]), "r"(0xdeadbeefU)
            : "memory");
        if (st != 1 || mem[1] != before) return 0;
        h = fnv64(h, st);
    }
    // 2d. Double STLXR: first succeeds (st1 == 0), second MUST fail (st2 == 1) & preserve memory!
    for (int i = 0; i < 64; i++) {
        uint64_t loaded;
        uint32_t st1, st2;
        uint64_t v1 = 500ULL + (uint64_t)i;
        __asm__ volatile(
            "ldaxr %0, [%3]\n\t"
            "stlxr %w1, %4, [%3]\n\t"
            "stlxr %w2, %5, [%3]\n\t"
            : "=&r"(loaded), "=&r"(st1), "=&r"(st2)
            : "r"(&mem[1]), "r"(v1), "r"(0x999999ULL)
            : "memory");
        if (st1 != 0 || st2 != 1 || mem[1] != v1) return 0;
        h = fnv64(h, (uint64_t)st1 ^ ((uint64_t)st2 << 8) ^ mem[1]);
    }
    // 2e. Conflicting plain store between LDAXR and STLXR (differential-checked against --no-jit!)
    for (int i = 0; i < 64; i++) {
        mem[3] = 700ULL + (uint64_t)i;
        uint64_t loaded;
        uint32_t st;
        __asm__ volatile(
            "ldaxr %0, [%2]\n\t"
            "str %3, [%2]\n\t"
            "stlxr %w1, %4, [%2]\n\t"
            : "=&r"(loaded), "=&r"(st)
            : "r"(&mem[3]), "r"(800ULL + (uint64_t)i), "r"(900ULL + (uint64_t)i)
            : "memory");
        h = fnv64(h, (uint64_t)st);
        h = fnv64(h, mem[3]);
    }

    // 3. 128-bit LDAXP + STLXP pair
    mem[2] = 0x1111ULL;
    mem[3] = 0x2222ULL;
    for (int i = 0; i < 256; i++) {
        uint64_t a, b;
        uint32_t st;
        __asm__ volatile(
            "1: ldaxp %0, %1, [%3]\n\t"
            "   add %0, %0, #1\n\t"
            "   add %1, %1, #2\n\t"
            "   stlxp %w2, %0, %1, [%3]\n\t"
            "   cbnz %w2, 1b\n\t"
            : "=&r"(a), "=&r"(b), "=&r"(st)
            : "r"(&mem[2])
            : "memory");
        h = fnv64(h, a ^ b);
    }
    if (mem[2] != 0x1111ULL + 256ULL || mem[3] != 0x2222ULL + 512ULL) return 0;

    // 4. LSE CAS / CASAL (matching & non-matching!), LDADD / LDADDAL, SWP / SWPAL, LDCLR, LDSET, LDEOR
    mem[0] = 1000ULL;
    for (int i = 0; i < 1000; i++) {
        // CASAL hit
        uint64_t expected = 1000ULL + (uint64_t)i;
        uint64_t desired = expected + 1ULL;
        uint64_t old = expected;
        __asm__ volatile(
            ".arch armv8.1-a\n\t"
            "casal %0, %1, [%2]\n\t"
            : "+r"(old)
            : "r"(desired), "r"(&mem[0])
            : "memory");
        if (old != expected || mem[0] != desired) return 0;

        // CASAL miss (must return actual mem[0] and NOT overwrite!)
        uint64_t wrong = 0xdeadULL;
        __asm__ volatile(
            ".arch armv8.1-a\n\t"
            "casal %0, %1, [%2]\n\t"
            : "+r"(wrong)
            : "r"(0xbeefULL), "r"(&mem[0])
            : "memory");
        if (wrong != desired || mem[0] != desired) return 0;

        // LDADDAL, SWPAL, LDSETAL, LDCLRAL, LDEORAL
        uint64_t prev_add, prev_swp, prev_set, prev_clr, prev_eor;
        __asm__ volatile(
            ".arch armv8.1-a\n\t"
            "ldaddal %5, %0, [%6]\n\t"
            "swpal %7, %1, [%6]\n\t"
            "ldsetal %8, %2, [%6]\n\t"
            "ldclral %9, %3, [%6]\n\t"
            "ldeoral %10, %4, [%6]\n\t"
            : "=&r"(prev_add), "=&r"(prev_swp), "=&r"(prev_set), "=&r"(prev_clr), "=&r"(prev_eor)
            : "r"(7ULL), "r"(&mem[1]), "r"(0x12340000ULL | (uint64_t)i),
              "r"(0x00ffULL), "r"(0x000fULL), "r"(0x55aaULL)
            : "memory");
        h = fnv64(h, prev_add ^ prev_swp ^ prev_set ^ prev_clr ^ prev_eor ^ mem[1]);
    }
    return h;
}

int main(int argc, char **argv) {
    int relax_fp = (argc > 1 && strcmp(argv[1], "--fast-fp-mode") == 0);

    uint64_t h_guard = test_simd_guard_boundary();
    if (h_guard == 0) {
        printf("FAIL simd_guard_boundary\n");
        return 2;
    }
    uint64_t h_alu = test_alu_widemul_carry();
    if (h_alu == 0) {
        printf("FAIL alu_widemul_carry\n");
        return 3;
    }
    uint64_t h_strict_fp = 0;
    uint64_t h_fp = test_simd_and_fp(&h_strict_fp);
    if (h_fp == 0) {
        printf("FAIL simd_and_fp\n");
        return 4;
    }
    uint64_t h_atom = test_atomics_llsc_lse();
    if (h_atom == 0) {
        printf("FAIL atomics_llsc_lse\n");
        return 5;
    }

    if (relax_fp) {
        printf("PASS guard=%016llx alu=%016llx fp=%016llx atom=%016llx\n",
               (unsigned long long)h_guard, (unsigned long long)h_alu,
               (unsigned long long)h_fp, (unsigned long long)h_atom);
    } else {
        printf("PASS guard=%016llx alu=%016llx fp=%016llx strict_fp=%016llx atom=%016llx\n",
               (unsigned long long)h_guard, (unsigned long long)h_alu,
               (unsigned long long)h_fp, (unsigned long long)h_strict_fp,
               (unsigned long long)h_atom);
    }
    return 0;
}
