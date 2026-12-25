// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Self-modifying code (SMC) & I-cache invalidation stress:
 * mmap(RWX), emit AArch64 loops at runtime, execute hot, patch in place with
 * DC CVAU + DSB ISH + IC IVAU + DSB ISH + ISB, and verify new behavior! */
#include "corpus_common.h"
#include <string.h>
#include <sys/mman.h>

static void flush_icache_explicit(void *start, size_t len) {
    uintptr_t p = (uintptr_t)start & ~(uintptr_t)63;
    uintptr_t end = (uintptr_t)start + len;
    for (uintptr_t a = p; a < end; a += 64) {
        __asm__ volatile ("dc cvau, %0" : : "r"(a) : "memory");
    }
    __asm__ volatile ("dsb ish" : : : "memory");
    for (uintptr_t a = p; a < end; a += 64) {
        __asm__ volatile ("ic ivau, %0" : : "r"(a) : "memory");
    }
    __asm__ volatile ("dsb ish\n\tisb" : : : "memory");
}

/* AArch64 instruction encoders */
static inline uint32_t a64_add_imm(int rd, int rn, uint32_t imm12) {
    return 0x91000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t a64_sub_imm(int rd, int rn, uint32_t imm12) {
    return 0xD1000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t a64_subs_imm(int rd, int rn, uint32_t imm12) {
    return 0xF1000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t a64_add_reg(int rd, int rn, int rm) {
    return 0x8B000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t a64_eor_reg(int rd, int rn, int rm, uint32_t lsr_amt) {
    return 0xCA400000U | ((uint32_t)rm << 16) | ((lsr_amt & 63U) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd;
}
static inline uint32_t a64_b_ne(int32_t insn_off) {
    return 0x54000001U | (((uint32_t)insn_off & 0x7FFFFU) << 5);
}
static inline uint32_t a64_ret(void) {
    return 0xD65F03C0U;
}

typedef uint64_t (*DynFn)(uint64_t acc, uint64_t iters);

/* Reference model matching the dynamically emitted/patched loop */
static uint64_t ref_model(uint64_t acc, uint64_t iters, int mode, uint32_t k1, uint32_t k2, uint32_t sh) {
    for (uint64_t i = 0; i < iters; i++) {
        if (mode == 0) acc += k1;
        else           acc -= k1;
        acc ^= (acc >> sh);
        acc += k2;
    }
    return acc;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    uint32_t *code = (uint32_t *)mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (code == MAP_FAILED) { fprintf(stderr, "FAIL mmap RWX\n"); return 1; }

    uint64_t rng = 0xcafed00d12345678ULL;
    uint64_t h = fnv_init();
    int generations = 64 * scale;

    for (int g = 0; g < generations; g++) {
        uint64_t r = splitmix64(&rng);
        int mode = (int)(r & 1);
        uint32_t k1 = 1U + (uint32_t)((r >> 4) & 0x7FFU);
        uint32_t k2 = 1U + (uint32_t)((r >> 16) & 0x7FFU);
        uint32_t sh = 1U + (uint32_t)((r >> 28) % 31U);

        /* Emit loop into same addresses (in-place SMC):
         *   loop:
         *     add/sub x0, x0, #k1
         *     eor     x0, x0, x0, lsr #sh
         *     add     x0, x0, #k2
         *     subs    x1, x1, #1
         *     b.ne    loop (-4)
         *     ret
         */
        code[0] = mode == 0 ? a64_add_imm(0, 0, k1) : a64_sub_imm(0, 0, k1);
        code[1] = a64_eor_reg(0, 0, 0, sh);
        code[2] = a64_add_imm(0, 0, k2);
        code[3] = a64_subs_imm(1, 1, 1);
        code[4] = a64_b_ne(-4);
        code[5] = a64_ret();
        flush_icache_explicit(code, 6 * sizeof(uint32_t));

        DynFn fn = (DynFn)code;
        uint64_t seed = splitmix64(&rng);
        /* Run enough iterations per generation so JIT compiles it, then next generation patches it! */
        uint64_t iters = 2500;
        uint64_t got = fn(seed, iters);
        uint64_t want = ref_model(seed, iters, mode, k1, k2, sh);
        if (got != want) {
            fprintf(stderr, "FAIL smc gen=%d got=%016llx want=%016llx\n",
                    g, (unsigned long long)got, (unsigned long long)want);
            return 1;
        }

        /* Patch just a single instruction in place (flip ADD<->SUB on code[0]) & re-run immediately! */
        int mode2 = mode ^ 1;
        code[0] = mode2 == 0 ? a64_add_imm(0, 0, k1) : a64_sub_imm(0, 0, k1);
        flush_icache_explicit(&code[0], sizeof(uint32_t));

        uint64_t got2 = fn(got, 1500);
        uint64_t want2 = ref_model(got, 1500, mode2, k1, k2, sh);
        if (got2 != want2) {
            fprintf(stderr, "FAIL smc hot-patch gen=%d got=%016llx want=%016llx\n",
                    g, (unsigned long long)got2, (unsigned long long)want2);
            return 1;
        }
        h = fnv_u64(h, got ^ got2);
    }

    /* Also test W^X workflow: PROT_READ|PROT_WRITE -> emit -> PROT_READ|PROT_EXEC -> execute */
    uint32_t *wx = (uint32_t *)mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (wx == MAP_FAILED) return 1;
    wx[0] = a64_add_reg(0, 0, 1);
    wx[1] = a64_add_imm(0, 0, 42);
    wx[2] = a64_ret();
    if (mprotect(wx, 4096, PROT_READ | PROT_EXEC) != 0) return 1;
    flush_icache_explicit(wx, 12);
    uint64_t wres = ((DynFn)wx)(1000, 234);
    if (wres != 1276) { fprintf(stderr, "FAIL W^X got=%llu\n", (unsigned long long)wres); return 1; }
    h = fnv_u64(h, wres);

    munmap(wx, 4096);
    munmap(code, 4096);
    print_ok("smc_icache", h);
    return 0;
}
