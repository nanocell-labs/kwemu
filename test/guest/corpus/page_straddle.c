// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Unaligned & 4 KiB page-boundary-straddling 1/2/4/8/16-byte loads/stores, LDP/STP, mmap/mprotect. */
#include "corpus_common.h"
#include <arm_neon.h>
#include <string.h>
#include <sys/mman.h>

static inline uint16_t ld_u16_unaligned(const uint8_t *p) {
    uint16_t v;
    __asm__ volatile ("ldrh %w0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}
static inline void st_u16_unaligned(uint8_t *p, uint16_t v) {
    __asm__ volatile ("strh %w0, [%1]" : : "r"(v), "r"(p) : "memory");
}
static inline uint32_t ld_u32_unaligned(const uint8_t *p) {
    uint32_t v;
    __asm__ volatile ("ldr %w0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}
static inline void st_u32_unaligned(uint8_t *p, uint32_t v) {
    __asm__ volatile ("str %w0, [%1]" : : "r"(v), "r"(p) : "memory");
}
static inline uint64_t ld_u64_unaligned(const uint8_t *p) {
    uint64_t v;
    __asm__ volatile ("ldr %x0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}
static inline void st_u64_unaligned(uint8_t *p, uint64_t v) {
    __asm__ volatile ("str %x0, [%1]" : : "r"(v), "r"(p) : "memory");
}
static inline void ldp_u64_unaligned(const uint8_t *p, uint64_t *a, uint64_t *b) {
    uint64_t x, y;
    __asm__ volatile ("ldp %x0, %x1, [%2]" : "=r"(x), "=r"(y) : "r"(p) : "memory");
    *a = x; *b = y;
}
static inline void stp_u64_unaligned(uint8_t *p, uint64_t a, uint64_t b) {
    __asm__ volatile ("stp %x0, %x1, [%2]" : : "r"(a), "r"(b), "r"(p) : "memory");
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t NPAGES = 8;
    const size_t SIZE = NPAGES * 4096;
    uint8_t *buf = (uint8_t *)mmap(NULL, SIZE, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { fprintf(stderr, "FAIL mmap\n"); return 1; }

    uint8_t *shadow = (uint8_t *)malloc(SIZE);
    uint64_t rng = 0xfeedfacecafebeefULL;
    for (size_t i = 0; i < SIZE; i++) {
        uint8_t b = (uint8_t)splitmix64(&rng);
        buf[i] = b;
        shadow[i] = b;
    }

    uint64_t h = fnv_init();
    int rounds = 800 * scale;

    for (int r = 0; r < rounds; r++) {
        /* Sweep across every 4 KiB page boundary (1..NPAGES-1) at all offsets [-16..+15] */
        for (size_t pg = 1; pg < NPAGES; pg++) {
            size_t edge = pg * 4096;
            for (int off = -16; off < 16; off++) {
                size_t idx = edge + (size_t)off;

                /* 2-byte straddle */
                uint16_t v16 = (uint16_t)splitmix64(&rng);
                st_u16_unaligned(buf + idx, v16);
                memcpy(shadow + idx, &v16, 2);
                uint16_t r16 = ld_u16_unaligned(buf + idx);
                if (r16 != v16) { fprintf(stderr, "FAIL u16 straddle off=%d\n", off); return 1; }

                /* 4-byte straddle */
                uint32_t v32 = (uint32_t)splitmix64(&rng);
                st_u32_unaligned(buf + idx, v32);
                memcpy(shadow + idx, &v32, 4);
                uint32_t r32 = ld_u32_unaligned(buf + idx);
                if (r32 != v32) { fprintf(stderr, "FAIL u32 straddle off=%d\n", off); return 1; }

                /* 8-byte straddle */
                uint64_t v64 = splitmix64(&rng);
                st_u64_unaligned(buf + idx, v64);
                memcpy(shadow + idx, &v64, 8);
                uint64_t r64 = ld_u64_unaligned(buf + idx);
                if (r64 != v64) { fprintf(stderr, "FAIL u64 straddle off=%d\n", off); return 1; }

                /* 16-byte LDP/STP straddle */
                uint64_t pa = splitmix64(&rng), pb = splitmix64(&rng);
                stp_u64_unaligned(buf + idx, pa, pb);
                memcpy(shadow + idx, &pa, 8);
                memcpy(shadow + idx + 8, &pb, 8);
                uint64_t ra = 0, rb = 0;
                ldp_u64_unaligned(buf + idx, &ra, &rb);
                if (ra != pa || rb != pb) { fprintf(stderr, "FAIL ldp/stp straddle off=%d\n", off); return 1; }

                /* 16-byte NEON Q-register straddle */
                uint8_t qin[16], qout[16];
                memcpy(qin, &pa, 8); memcpy(qin + 8, &pb, 8);
                uint8x16_t vq = vld1q_u8(qin);
                vst1q_u8(buf + idx, vq);
                memcpy(shadow + idx, qin, 16);
                uint8x16_t vq2 = vld1q_u8(buf + idx);
                vst1q_u8(qout, vq2);
                if (memcmp(qin, qout, 16) != 0) { fprintf(stderr, "FAIL neon16 straddle off=%d\n", off); return 1; }

                h = fnv_u64(h, ra ^ rb ^ r64 ^ r32 ^ r16);
            }
        }

        /* Periodically toggle mprotect RO -> read -> RW across middle pages */
        if ((r & 63) == 0) {
            if (mprotect(buf + 4096, 2 * 4096, PROT_READ) != 0) {
                fprintf(stderr, "FAIL mprotect RO\n");
                return 1;
            }
            /* Read straddling RO/RW boundary */
            uint64_t a1, b1;
            ldp_u64_unaligned(buf + 4096 - 5, &a1, &b1);
            uint64_t s1, s2;
            memcpy(&s1, shadow + 4096 - 5, 8);
            memcpy(&s2, shadow + 4096 - 5 + 8, 8);
            if (a1 != s1 || b1 != s2) { fprintf(stderr, "FAIL RO boundary read\n"); return 1; }
            h = fnv_u64(h, a1 ^ b1);
            if (mprotect(buf + 4096, 2 * 4096, PROT_READ | PROT_WRITE) != 0) {
                fprintf(stderr, "FAIL mprotect RW\n");
                return 1;
            }
        }
    }

    if (memcmp(buf, shadow, SIZE) != 0) {
        fprintf(stderr, "FAIL shadow memory mismatch\n");
        return 1;
    }
    h = fnv_bytes(h, buf, 4096);

    munmap(buf, SIZE);
    free(shadow);
    print_ok("page_straddle", h);
    return 0;
}
