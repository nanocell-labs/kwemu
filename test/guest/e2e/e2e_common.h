// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
#ifndef E2E_COMMON_H
#define E2E_COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline uint64_t fnv_init(void) {
    return 0xcbf29ce484222325ULL;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ULL;
    return h;
}

static inline uint64_t fnv_i64(uint64_t h, int64_t v) {
    return fnv_u64(h, (uint64_t)v);
}

static inline uint64_t fnv_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static inline uint64_t fnv_str(uint64_t h, const char *s) {
    if (!s) return fnv_u64(h, 0xff00ff00ULL);
    while (*s) {
        h ^= (uint64_t)(uint8_t)(*s++);
        h *= 0x100000001b3ULL;
    }
    return fnv_u64(h, 0x01ULL);
}

static inline int parse_scale(int argc, char **argv) {
    if (argc < 2) return 1;
    long v = strtol(argv[1], NULL, 10);
    if (v < 1) v = 1;
    if (v > 1000) v = 1000;
    return (int)v;
}

static inline void print_ok(const char *name, uint64_t checksum) {
    printf("OK %s %016llx\n", name, (unsigned long long)checksum);
}

#endif
