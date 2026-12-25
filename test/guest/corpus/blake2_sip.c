// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* BLAKE2s-256 + SipHash-2-4 + xxHash64 + CRC32C software vs AArch64 HW instructions. */
#include "corpus_common.h"
#include <string.h>

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint64_t rotl64(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }

static inline uint32_t ld32(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}
static inline uint64_t ld64(const uint8_t *p) {
    uint64_t v; memcpy(&v, p, 8); return v;
}

/* ---- BLAKE2s-256 (RFC 7693) ---- */
static const uint32_t B2S_IV[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U
};
static const uint8_t B2S_SIGMA[10][16] = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
    {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
    {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
    {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
    {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
    {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
    {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
    {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
    {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0}
};

#define B2G(v, a, b, c, d, x, y) do { \
    v[a] = v[a] + v[b] + (x); v[d] = rotr32(v[d] ^ v[a], 16); \
    v[c] = v[c] + v[d];       v[b] = rotr32(v[b] ^ v[c], 12); \
    v[a] = v[a] + v[b] + (y); v[d] = rotr32(v[d] ^ v[a], 8);  \
    v[c] = v[c] + v[d];       v[b] = rotr32(v[b] ^ v[c], 7);  \
} while (0)

static void blake2s_compress(uint32_t h[8], const uint8_t block[64], uint64_t t, int last) {
    uint32_t v[16], m[16];
    for (int i = 0; i < 8; i++) { v[i] = h[i]; v[i + 8] = B2S_IV[i]; }
    v[12] ^= (uint32_t)t;
    v[13] ^= (uint32_t)(t >> 32);
    if (last) v[14] = ~v[14];
    for (int i = 0; i < 16; i++) m[i] = ld32(block + i * 4);
    for (int r = 0; r < 10; r++) {
        const uint8_t *s = B2S_SIGMA[r];
        B2G(v, 0, 4,  8, 12, m[s[0]],  m[s[1]]);
        B2G(v, 1, 5,  9, 13, m[s[2]],  m[s[3]]);
        B2G(v, 2, 6, 10, 14, m[s[4]],  m[s[5]]);
        B2G(v, 3, 7, 11, 15, m[s[6]],  m[s[7]]);
        B2G(v, 0, 5, 10, 15, m[s[8]],  m[s[9]]);
        B2G(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        B2G(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
        B2G(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

static void blake2s_256(const uint8_t *in, size_t len, uint8_t out[32]) {
    uint32_t h[8];
    memcpy(h, B2S_IV, sizeof(h));
    h[0] ^= 0x01010020U; /* fanout=1, depth=1, digest=32 */
    size_t off = 0;
    while (len - off > 64) {
        blake2s_compress(h, in + off, off + 64, 0);
        off += 64;
    }
    uint8_t last[64] = {0};
    memcpy(last, in + off, len - off);
    blake2s_compress(h, last, len, 1);
    memcpy(out, h, 32);
}

/* ---- SipHash-2-4 ---- */
#define SIPROUND do { \
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32); \
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2; \
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0; \
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32); \
} while (0)

static uint64_t siphash24(const uint8_t *in, size_t len, uint64_t k0, uint64_t k1) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    size_t off = 0;
    while (off + 8 <= len) {
        uint64_t m = ld64(in + off);
        v3 ^= m;
        SIPROUND; SIPROUND;
        v0 ^= m;
        off += 8;
    }
    uint64_t b = (uint64_t)len << 56;
    for (size_t i = 0; i < len - off; i++) b |= (uint64_t)in[off + i] << (8 * i);
    v3 ^= b; SIPROUND; SIPROUND; v0 ^= b;
    v2 ^= 0xff;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    return v0 ^ v1 ^ v2 ^ v3;
}

/* ---- xxHash64 ---- */
static uint64_t xxh64(const uint8_t *p, size_t len, uint64_t seed) {
    const uint64_t P1 = 11400714785074694791ULL;
    const uint64_t P2 = 14029467366897019727ULL;
    const uint64_t P3 = 1609587929392839161ULL;
    const uint64_t P4 = 9650029242287828579ULL;
    const uint64_t P5 = 2870177450012600261ULL;
    uint64_t h;
    size_t i = 0;
    if (len >= 32) {
        uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        while (i + 32 <= len) {
            v1 = rotl64(v1 + ld64(p + i) * P2, 31) * P1;
            v2 = rotl64(v2 + ld64(p + i + 8) * P2, 31) * P1;
            v3 = rotl64(v3 + ld64(p + i + 16) * P2, 31) * P1;
            v4 = rotl64(v4 + ld64(p + i + 24) * P2, 31) * P1;
            i += 32;
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        v1 = rotl64(v1 * P2, 31) * P1; h = (h ^ v1) * P1 + P4;
        v2 = rotl64(v2 * P2, 31) * P1; h = (h ^ v2) * P1 + P4;
        v3 = rotl64(v3 * P2, 31) * P1; h = (h ^ v3) * P1 + P4;
        v4 = rotl64(v4 * P2, 31) * P1; h = (h ^ v4) * P1 + P4;
    } else {
        h = seed + P5;
    }
    h += (uint64_t)len;
    while (i + 8 <= len) {
        uint64_t k1 = rotl64(ld64(p + i) * P2, 31) * P1;
        h = rotl64(h ^ k1, 27) * P1 + P4;
        i += 8;
    }
    while (i + 4 <= len) {
        h = rotl64(h ^ ((uint64_t)ld32(p + i) * P1), 23) * P2 + P3;
        i += 4;
    }
    while (i < len) {
        h = rotl64(h ^ ((uint64_t)p[i] * P5), 11) * P1;
        i++;
    }
    h ^= h >> 33; h *= P2;
    h ^= h >> 29; h *= P3;
    h ^= h >> 32;
    return h;
}

/* ---- CRC32C software table vs AArch64 HW crc32c{b,h,w,x} ---- */
static uint32_t crc32c_tbl[256];
static void crc32c_init_tbl(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) c = (c & 1) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
        crc32c_tbl[i] = c;
    }
}

static uint32_t crc32c_sw(uint32_t crc, const uint8_t *p, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; i++) crc = crc32c_tbl[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

static uint32_t crc32c_hw(uint32_t crc, const uint8_t *p, size_t len) {
    crc = ~crc;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = ld64(p + i);
        __asm__("crc32cx %w0, %w0, %x1" : "+r"(crc) : "r"(v));
        i += 8;
    }
    if (i + 4 <= len) {
        uint32_t v = ld32(p + i);
        __asm__("crc32cw %w0, %w0, %w1" : "+r"(crc) : "r"(v));
        i += 4;
    }
    if (i + 2 <= len) {
        uint16_t v; memcpy(&v, p + i, 2);
        __asm__("crc32ch %w0, %w0, %w1" : "+r"(crc) : "r"((uint32_t)v));
        i += 2;
    }
    if (i < len) {
        __asm__("crc32cb %w0, %w0, %w1" : "+r"(crc) : "r"((uint32_t)p[i]));
    }
    return ~crc;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    crc32c_init_tbl();

    /* Known test vectors: BLAKE2s("abc") and CRC32C("123456789") */
    uint8_t dig[32];
    blake2s_256((const uint8_t *)"abc", 3, dig);
    static const uint8_t expect_abc[4] = { 0x50, 0x8c, 0x5e, 0x8c };
    if (memcmp(dig, expect_abc, 4) != 0) {
        fprintf(stderr, "FAIL blake2s abc vector\n");
        return 1;
    }
    uint32_t c_sw = crc32c_sw(0, (const uint8_t *)"123456789", 9);
    uint32_t c_hw = crc32c_hw(0, (const uint8_t *)"123456789", 9);
    if (c_sw != 0xe3069283U || c_hw != 0xe3069283U) {
        fprintf(stderr, "FAIL crc32c vector sw=%08x hw=%08x\n", c_sw, c_hw);
        return 1;
    }

    const size_t N = 16384;
    uint8_t *buf = (uint8_t *)malloc(N);
    uint64_t rng = 0xdeadbeefcafebabeULL;
    uint64_t h = fnv_init();
    int rounds = 20 * scale;

    for (int r = 0; r < rounds; r++) {
        for (size_t i = 0; i < N; i += 8) {
            uint64_t v = splitmix64(&rng);
            memcpy(buf + i, &v, 8);
        }
        size_t len = N - (size_t)(r % 127);
        blake2s_256(buf, len, dig);
        uint64_t sip = siphash24(buf, len, 0x0706050403020100ULL ^ (uint64_t)r, 0x0f0e0d0c0b0a0908ULL);
        uint64_t xx = xxh64(buf, len, (uint64_t)r * 0x9e3779b97f4a7c15ULL);
        uint32_t sw = crc32c_sw((uint32_t)r, buf, len);
        uint32_t hw = crc32c_hw((uint32_t)r, buf, len);
        if (sw != hw) {
            fprintf(stderr, "FAIL crc32c mismatch r=%d sw=%08x hw=%08x\n", r, sw, hw);
            return 1;
        }
        h = fnv_bytes(h, dig, 32);
        h = fnv_u64(h, sip);
        h = fnv_u64(h, xx);
        h = fnv_u64(h, hw);
    }

    free(buf);
    print_ok("blake2_sip", h);
    return 0;
}
