// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* LZ77/LZSS hash-chain sliding-window compressor & decompressor with round-trip verification. */
#include "corpus_common.h"
#include <string.h>

#define WIN_SIZE 4096
#define WIN_MASK (WIN_SIZE - 1)
#define HASH_BITS 12
#define HASH_SIZE (1 << HASH_BITS)
#define MIN_MATCH 3
#define MAX_MATCH 18

static inline uint32_t hash3(const uint8_t *p) {
    uint32_t v = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2];
    return (v * 2654435761U) >> (32 - HASH_BITS);
}

static size_t lzss_compress(const uint8_t *in, size_t len, uint8_t *out) {
    int32_t head[HASH_SIZE];
    int32_t prev[WIN_SIZE];
    for (int i = 0; i < HASH_SIZE; i++) head[i] = -1;
    for (int i = 0; i < WIN_SIZE; i++) prev[i] = -1;

    size_t ip = 0, op = 0;
    while (ip < len) {
        size_t flag_pos = op++;
        uint8_t flags = 0;
        for (int bit = 0; bit < 8 && ip < len; bit++) {
            int best_len = 0;
            int best_dist = 0;
            if (ip + MIN_MATCH <= len) {
                uint32_t h = hash3(in + ip);
                int32_t cur = head[h];
                int chain = 32;
                while (cur >= 0 && chain-- > 0) {
                    size_t dist = ip - (size_t)cur;
                    if (dist == 0 || dist >= WIN_SIZE) break;
                    size_t maxl = len - ip;
                    if (maxl > MAX_MATCH) maxl = MAX_MATCH;
                    int ml = 0;
                    while ((size_t)ml < maxl && in[(size_t)cur + (size_t)ml] == in[ip + (size_t)ml]) ml++;
                    if (ml >= MIN_MATCH && ml > best_len) {
                        best_len = ml;
                        best_dist = (int)dist;
                        if (ml == MAX_MATCH) break;
                    }
                    cur = prev[cur & WIN_MASK];
                }
            }
            if (best_len >= MIN_MATCH) {
                flags |= (uint8_t)(1u << bit);
                uint16_t tok = (uint16_t)(((best_dist - 1) << 4) | (best_len - MIN_MATCH));
                out[op++] = (uint8_t)(tok & 0xFF);
                out[op++] = (uint8_t)(tok >> 8);
                for (int k = 0; k < best_len; k++) {
                    if (ip + MIN_MATCH <= len) {
                        uint32_t h = hash3(in + ip);
                        prev[ip & WIN_MASK] = head[h];
                        head[h] = (int32_t)ip;
                    }
                    ip++;
                }
            } else {
                if (ip + MIN_MATCH <= len) {
                    uint32_t h = hash3(in + ip);
                    prev[ip & WIN_MASK] = head[h];
                    head[h] = (int32_t)ip;
                }
                out[op++] = in[ip++];
            }
        }
        out[flag_pos] = flags;
    }
    return op;
}

static size_t lzss_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t expected_len) {
    size_t ip = 0, op = 0;
    while (ip < in_len && op < expected_len) {
        uint8_t flags = in[ip++];
        for (int bit = 0; bit < 8 && ip < in_len && op < expected_len; bit++) {
            if (flags & (1u << bit)) {
                if (ip + 2 > in_len) return 0;
                uint16_t tok = (uint16_t)in[ip] | ((uint16_t)in[ip + 1] << 8);
                ip += 2;
                size_t dist = (size_t)(tok >> 4) + 1;
                size_t mlen = (size_t)(tok & 0xF) + MIN_MATCH;
                if (dist > op || op + mlen > expected_len) return 0;
                for (size_t k = 0; k < mlen; k++) {
                    out[op] = out[op - dist];
                    op++;
                }
            } else {
                out[op++] = in[ip++];
            }
        }
    }
    return op;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t N = 16384;
    uint8_t *src = (uint8_t *)malloc(N);
    uint8_t *comp = (uint8_t *)malloc(N * 2 + 64);
    uint8_t *dec = (uint8_t *)malloc(N);

    uint64_t rng = 0xabcdef0123456789ULL;
    uint64_t h = fnv_init();
    int rounds = 6 * scale;

    static const char *phrases[] = {
        "the quick brown fox jumps over the lazy dog; ",
        "kwemu aarch64 wasm jit compiler benchmark payload ",
        "0123456789abcdef0123456789abcdef ",
        "compression sliding window hash chain match! "
    };

    for (int r = 0; r < rounds; r++) {
        size_t p = 0;
        while (p < N) {
            uint64_t x = splitmix64(&rng);
            if ((x & 3) != 0) {
                const char *s = phrases[x & 3];
                size_t sl = strlen(s);
                if (p + sl > N) sl = N - p;
                memcpy(src + p, s, sl);
                p += sl;
            } else {
                size_t run = 4 + (size_t)((x >> 4) & 31);
                if (p + run > N) run = N - p;
                for (size_t k = 0; k < run; k++) src[p + k] = (uint8_t)(splitmix64(&rng) & 0xFF);
                p += run;
            }
        }

        size_t clen = lzss_compress(src, N, comp);
        size_t dlen = lzss_decompress(comp, clen, dec, N);
        if (dlen != N || memcmp(src, dec, N) != 0) {
            fprintf(stderr, "FAIL lz77 roundtrip r=%d clen=%zu dlen=%zu\n", r, clen, dlen);
            return 1;
        }
        h = fnv_u64(h, clen);
        h = fnv_bytes(h, comp, clen);
    }

    free(src); free(comp); free(dec);
    print_ok("lz77_codec", h);
    return 0;
}
