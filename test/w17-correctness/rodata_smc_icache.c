// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//
// Wave 17 Correctness Guest 3: .rodata vs .data/.bss Non-Folding,
// CAP_RO_ZERO_SMC W->X Transition, and 64-Byte Cache-Line IC IVAU Precision.

#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

static uint64_t fnv64(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 0x100000001b3ULL;
}

// ---- Part 1: .rodata vs .data / .bss Non-Folding ----

static const uint8_t RO_U8[64] = {
    0x00, 0x01, 0x02, 0x03, 0x7f, 0x80, 0xfe, 0xff,
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
    0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x13, 0x37,
    0x42, 0x69, 0x96, 0xa5, 0x5a, 0xc3, 0x3c, 0xf0,
    0x0f, 0xe1, 0x1e, 0xd2, 0x2d, 0xb4, 0x4b, 0x87,
    0x78, 0x19, 0x91, 0x28, 0x82, 0x37, 0x73, 0x46,
    0x64, 0x55, 0x05, 0x50, 0xfa, 0xaf, 0xeb, 0xbe,
    0xdc, 0xcd, 0x9b, 0xb9, 0x8a, 0xa8, 0x07, 0x70,
};

static const uint32_t RO_U32[16] = {
    0x00000000U, 0x00000001U, 0x7fffffffU, 0x80000000U,
    0xffffffffU, 0xdeadbeefU, 0xcafebabeU, 0x12345678U,
    0x9abcdef0U, 0x55aa55aaU, 0xaa55aa55U, 0x0f0f0f0fU,
    0xf0f0f0f0U, 0x31415926U, 0x27182818U, 0x16180339U,
};

static const uint64_t RO_U64[16] = {
    0x0000000000000000ULL, 0x0000000000000001ULL,
    0x7fffffffffffffffULL, 0x8000000000000000ULL,
    0xffffffffffffffffULL, 0xdeadbeefcafebabeULL,
    0x0123456789abcdefULL, 0xfedcba9876543210ULL,
    0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL,
    0x94d049bb133111ebULL, 0x100000001b3ULL,
    0xcbf29ce484222325ULL, 0x5555555555555555ULL,
    0xaaaaaaaaaaaaaaaaULL, 0x80000001ffffffffULL,
};

// Exact IEEE-754 double patterns in .rodata: +0.0, -0.0, +Inf, -Inf, subnormal, normal
static const double RO_F64[8] = {
    0.0, -0.0, 1.0, -1.0, 3.141592653589793, -2.718281828459045,
    1.0 / 0.0, -1.0 / 0.0,
};

// Mutable .data globals (initialized non-zero, MUST NEVER be constant-folded!)
static uint8_t RW_DATA_U8[16] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
};
static uint32_t RW_DATA_U32 = 0x11223344U;
static uint64_t RW_DATA_U64 = 0x5566778899aabbccULL;
static double RW_DATA_F64 = 42.5;
// Mutable .bss global (zero-initialized, MUST NEVER be constant-folded as 0!)
static uint64_t RW_BSS_U64[8];

__attribute__((noinline))
static void mutate_globals(uint64_t iter) {
    RW_DATA_U8[iter & 15] ^= (uint8_t)(iter * 7 + 3);
    RW_DATA_U32 = (RW_DATA_U32 * 1664525U) + 1013904223U + (uint32_t)iter;
    RW_DATA_U64 = (RW_DATA_U64 ^ (iter * 0x9e3779b97f4a7c15ULL)) + 17ULL;
    RW_DATA_F64 = (iter & 1) ? (RW_DATA_F64 + 0.25) : (RW_DATA_F64 - 0.125);
    RW_BSS_U64[iter & 7] += iter ^ RW_DATA_U64;
}

__attribute__((noinline))
static uint64_t test_rodata_vs_data(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < iters; i++) {
        // Read .rodata tables + mutable .data/.bss before & after mutation
        h = fnv64(h, RO_U8[i & 63]);
        h = fnv64(h, RO_U32[i & 15]);
        h = fnv64(h, RO_U64[i & 15]);
        uint64_t fb = 0;
        memcpy(&fb, &RO_F64[i & 7], 8);
        h = fnv64(h, fb);

        h = fnv64(h, RW_DATA_U8[i & 15]);
        h = fnv64(h, RW_DATA_U32);
        h = fnv64(h, RW_DATA_U64);
        memcpy(&fb, &RW_DATA_F64, 8);
        h = fnv64(h, fb);
        h = fnv64(h, RW_BSS_U64[i & 7]);

        mutate_globals((uint64_t)i);

        // Re-read mutated .data immediately (catches LICM / .rodata folding bugs!)
        h = fnv64(h, RW_DATA_U8[i & 15]);
        h = fnv64(h, RW_DATA_U32);
        h = fnv64(h, RW_DATA_U64);
        h = fnv64(h, RW_BSS_U64[i & 7]);
    }
    // Verify -0.0 in .rodata retained exact sign bit
    uint64_t neg0 = 0;
    memcpy(&neg0, &RO_F64[1], 8);
    if (neg0 != 0x8000000000000000ULL) return 0;
    return h;
}

// ---- Part 2: 64-Byte Cache-Line IC IVAU & W->X SMC Precision ----

// Encode AArch64 instructions:
//   MOVZ X0, #imm16  -> 0xD2800000 | (imm16 << 5)
//   ADD  X0, X0, X1  -> 0x8B010000
//   ADD  X0, X0, #imm12 -> 0x91000000 | (imm12 << 10)
//   RET              -> 0xD65F03C0
static uint32_t enc_movz_x0(uint16_t imm) {
    return 0xD2800000U | ((uint32_t)imm << 5);
}
static uint32_t enc_add_x0_x0_x1(void) {
    return 0x8B010000U;
}
static uint32_t enc_add_x0_x0_imm(uint16_t imm12) {
    return 0x91000000U | ((uint32_t)(imm12 & 0xfffU) << 10);
}
static uint32_t enc_ret(void) {
    return 0xD65F03C0U;
}

static void sync_icache_line(void *addr) {
    __asm__ volatile(
        "dc cvau, %0\n\t"
        "dsb ish\n\t"
        "ic ivau, %0\n\t"
        "dsb ish\n\t"
        "isb\n\t"
        :
        : "r"(addr)
        : "memory");
}

typedef uint64_t (*stub_fn_t)(uint64_t x0, uint64_t x1);

static int test_ic_ivau_64b(uint64_t *out_hash) {
    // One 4 KiB RWX page with:
    //   Stub A at +0x000 (cache line 0)
    //   Stub D at +0x020 (same cache line 0)
    //   Stub B at +0x040 (cache line 1)
    //   Stub C at +0x080 (cache line 2)
    uint8_t *page = (uint8_t *)mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) return 10;

    volatile uint32_t *stub_a = (volatile uint32_t *)(page + 0x000);
    volatile uint32_t *stub_d = (volatile uint32_t *)(page + 0x020);
    volatile uint32_t *stub_b = (volatile uint32_t *)(page + 0x040);
    volatile uint32_t *stub_c = (volatile uint32_t *)(page + 0x080);

    // Stub B: x0 + 0x337 (never modified during A's rewrites)
    stub_b[0] = enc_add_x0_x0_imm(0x337);
    stub_b[1] = enc_ret();
    sync_icache_line((void *)stub_b);

    // Stub C: x0 + 0x777 (alternating rewrite target on its own cache line)
    stub_c[0] = enc_add_x0_x0_imm(0x777);
    stub_c[1] = enc_ret();
    sync_icache_line((void *)stub_c);

    // Stub D: x0 + 0x111 (shares 64B cache line 0 with Stub A!)
    stub_d[0] = enc_add_x0_x0_imm(0x111);
    stub_d[1] = enc_ret();

    stub_fn_t fn_a = (stub_fn_t)(uintptr_t)stub_a;
    stub_fn_t fn_b = (stub_fn_t)(uintptr_t)stub_b;
    stub_fn_t fn_c = (stub_fn_t)(uintptr_t)stub_c;
    stub_fn_t fn_d = (stub_fn_t)(uintptr_t)stub_d;

    uint64_t h = 0xcbf29ce484222325ULL;
    uint16_t cur_c_imm = 0x777;

    for (uint32_t iter = 0; iter < 100; iter++) {
        uint16_t imm_a = (uint16_t)((iter * 37U + 0x100U) & 0xffffU);
        stub_a[0] = enc_movz_x0(imm_a);
        stub_a[1] = enc_add_x0_x0_x1();
        stub_a[2] = enc_ret();
        sync_icache_line((void *)stub_a);

        // Call Stub A in a tight inner loop (so JIT compiles Stub A every rewrite!)
        uint64_t acc_a = 0;
        for (uint64_t k = 0; k < 64; k++) {
            uint64_t got = fn_a(0, k + iter);
            uint64_t want = (uint64_t)imm_a + k + iter;
            if (got != want) {
                printf("FAIL ic_ivau stub_a iter=%u k=%llu got=%llu want=%llu\n",
                       iter, (unsigned long long)k, (unsigned long long)got, (unsigned long long)want);
                return 11;
            }
            acc_a ^= got;
        }

        // Stub B on cache line 1 MUST keep returning exact results!
        for (uint64_t k = 0; k < 32; k++) {
            uint64_t got_b = fn_b(k + iter, 0);
            if (got_b != k + iter + 0x337ULL) {
                printf("FAIL ic_ivau stub_b iter=%u got=%llu want=%llu\n",
                       iter, (unsigned long long)got_b, (unsigned long long)(k + iter + 0x337ULL));
                return 12;
            }
        }

        // Stub D on same cache line 0 must remain intact!
        uint64_t got_d = fn_d(iter, 0);
        if (got_d != (uint64_t)iter + 0x111ULL) {
            printf("FAIL ic_ivau stub_d iter=%u got=%llu\n", iter, (unsigned long long)got_d);
            return 13;
        }

        // On every 10th iter, rewrite Stub C on cache line 2 too
        if ((iter % 10U) == 9U) {
            cur_c_imm = (uint16_t)((0x200U + iter * 5U) & 0xfffU);
            stub_c[0] = enc_add_x0_x0_imm(cur_c_imm);
            stub_c[1] = enc_ret();
            sync_icache_line((void *)stub_c);
        }
        uint64_t got_c = fn_c(iter * 3ULL, 0);
        if (got_c != iter * 3ULL + (uint64_t)cur_c_imm) {
            printf("FAIL ic_ivau stub_c iter=%u got=%llu want=%llu\n",
                   iter, (unsigned long long)got_c, (unsigned long long)(iter * 3ULL + (uint64_t)cur_c_imm));
            return 14;
        }

        h = fnv64(h, acc_a ^ got_d ^ got_c);
    }

    (void)munmap(page, 4096);

    // Also test W^X (RW -> RX -> RW -> RX + IC IVAU) transition (CAP_RO_ZERO_SMC safety)
    uint8_t *wx = (uint8_t *)mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (wx == MAP_FAILED) return 15;
    volatile uint32_t *wcode = (volatile uint32_t *)wx;
    stub_fn_t wfn = (stub_fn_t)(uintptr_t)wx;
    for (uint32_t r = 0; r < 16; r++) {
        uint16_t imm = (uint16_t)(0x400U + r * 19U);
        if (r > 0 && mprotect(wx, 4096, PROT_READ | PROT_WRITE) != 0) return 16;
        wcode[0] = enc_movz_x0(imm);
        wcode[1] = enc_add_x0_x0_x1();
        wcode[2] = enc_ret();
        if (mprotect(wx, 4096, PROT_READ | PROT_EXEC) != 0) return 17;
        sync_icache_line(wx);
        for (uint64_t k = 0; k < 64; k++) {
            uint64_t got = wfn(0, k);
            if (got != (uint64_t)imm + k) {
                printf("FAIL wx_transition r=%u got=%llu want=%llu\n",
                       r, (unsigned long long)got, (unsigned long long)((uint64_t)imm + k));
                return 18;
            }
            h = fnv64(h, got);
        }
    }
    (void)munmap(wx, 4096);
    *out_hash = h;
    return 0;
}

int main(int argc, char **argv) {
    uint64_t h_ro = test_rodata_vs_data(5000);
    if (h_ro == 0) {
        printf("FAIL rodata_neg0_corrupted\n");
        return 2;
    }
    if (argc > 1 && strcmp(argv[1], "rodata-only") == 0) {
        printf("PASS rodata=%016llx\n", (unsigned long long)h_ro);
        return 0;
    }
    uint64_t h_smc = 0;
    int rc = test_ic_ivau_64b(&h_smc);
    if (rc != 0) return rc;
    printf("PASS rodata=%016llx smc_icache=%016llx\n",
           (unsigned long long)h_ro, (unsigned long long)h_smc);
    return 0;
}
