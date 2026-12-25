// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* RFC-8439 ChaCha20 + Poly1305 AEAD encrypt, decrypt, authenticate & tamper test. */
#include "corpus_common.h"
#include <string.h>

static inline uint32_t rotl32(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }

static inline uint32_t load32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void store32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v);
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static inline void store64_le(uint8_t *p, uint64_t v) {
    store32_le(p, (uint32_t)v);
    store32_le(p + 4, (uint32_t)(v >> 32));
}

#define QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);  \
} while (0)

static void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) {
    uint32_t st[16] = {
        0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U,
        load32_le(key + 0),  load32_le(key + 4),  load32_le(key + 8),  load32_le(key + 12),
        load32_le(key + 16), load32_le(key + 20), load32_le(key + 24), load32_le(key + 28),
        counter, load32_le(nonce + 0), load32_le(nonce + 4), load32_le(nonce + 8)
    };
    uint32_t x[16];
    memcpy(x, st, sizeof(x));
    for (int i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8],  x[12]);
        QR(x[1], x[5], x[9],  x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8],  x[13]);
        QR(x[3], x[4], x[9],  x[14]);
    }
    for (int i = 0; i < 16; i++) store32_le(out + i * 4, x[i] + st[i]);
}

static void chacha20_xor(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                         const uint8_t *in, uint8_t *out, size_t len) {
    uint8_t blk[64];
    size_t off = 0;
    while (off < len) {
        chacha20_block(key, counter++, nonce, blk);
        size_t chunk = len - off;
        if (chunk > 64) chunk = 64;
        for (size_t i = 0; i < chunk; i++) out[off + i] = in[off + i] ^ blk[i];
        off += chunk;
    }
}

/* Poly1305 in 5x26-bit limbs (Donna style) */
typedef struct {
    uint32_t r[5];
    uint32_t h[5];
    uint32_t pad[4];
} Poly1305;

static void poly_init(Poly1305 *st, const uint8_t key[32]) {
    uint32_t t0 = load32_le(key + 0);
    uint32_t t1 = load32_le(key + 4);
    uint32_t t2 = load32_le(key + 8);
    uint32_t t3 = load32_le(key + 12);
    st->r[0] = (t0) & 0x3ffffff;
    st->r[1] = ((t0 >> 26) | (t1 << 6)) & 0x3ffff03;
    st->r[2] = ((t1 >> 20) | (t2 << 12)) & 0x3ffc0ff;
    st->r[3] = ((t2 >> 14) | (t3 << 18)) & 0x3f03fff;
    st->r[4] = (t3 >> 8) & 0x00fffff;
    memset(st->h, 0, sizeof(st->h));
    st->pad[0] = load32_le(key + 16);
    st->pad[1] = load32_le(key + 20);
    st->pad[2] = load32_le(key + 24);
    st->pad[3] = load32_le(key + 28);
}

static void poly_block(Poly1305 *st, const uint8_t m[16], uint32_t hibit) {
    uint32_t r0 = st->r[0], r1 = st->r[1], r2 = st->r[2], r3 = st->r[3], r4 = st->r[4];
    uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0 = st->h[0], h1 = st->h[1], h2 = st->h[2], h3 = st->h[3], h4 = st->h[4];

    uint32_t t0 = load32_le(m + 0);
    uint32_t t1 = load32_le(m + 4);
    uint32_t t2 = load32_le(m + 8);
    uint32_t t3 = load32_le(m + 12);

    h0 += t0 & 0x3ffffff;
    h1 += ((t0 >> 26) | (t1 << 6)) & 0x3ffffff;
    h2 += ((t1 >> 20) | (t2 << 12)) & 0x3ffffff;
    h3 += ((t2 >> 14) | (t3 << 18)) & 0x3ffffff;
    h4 += (t3 >> 8) | hibit;

    uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
    uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
    uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
    uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
    uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;

    uint64_t c;
    c = d0 >> 26; h0 = (uint32_t)d0 & 0x3ffffff; d1 += c;
    c = d1 >> 26; h1 = (uint32_t)d1 & 0x3ffffff; d2 += c;
    c = d2 >> 26; h2 = (uint32_t)d2 & 0x3ffffff; d3 += c;
    c = d3 >> 26; h3 = (uint32_t)d3 & 0x3ffffff; d4 += c;
    c = d4 >> 26; h4 = (uint32_t)d4 & 0x3ffffff; h0 += (uint32_t)c * 5;
    c = h0 >> 26; h0 &= 0x3ffffff; h1 += (uint32_t)c;

    st->h[0] = h0; st->h[1] = h1; st->h[2] = h2; st->h[3] = h3; st->h[4] = h4;
}

static void poly_update_padded16(Poly1305 *st, const uint8_t *m, size_t len) {
    while (len >= 16) {
        poly_block(st, m, 1U << 24);
        m += 16;
        len -= 16;
    }
    if (len > 0) {
        uint8_t last[16] = {0};
        memcpy(last, m, len);
        poly_block(st, last, 1U << 24);
    }
}

static void poly_finish(Poly1305 *st, uint8_t tag[16]) {
    uint32_t h0 = st->h[0], h1 = st->h[1], h2 = st->h[2], h3 = st->h[3], h4 = st->h[4];
    uint32_t c;
    c = h1 >> 26; h1 &= 0x3ffffff; h2 += c;
    c = h2 >> 26; h2 &= 0x3ffffff; h3 += c;
    c = h3 >> 26; h3 &= 0x3ffffff; h4 += c;
    c = h4 >> 26; h4 &= 0x3ffffff; h0 += c * 5;
    c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;

    uint32_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3ffffff;
    uint32_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffff;
    uint32_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffff;
    uint32_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffff;
    uint32_t g4 = h4 + c - (1U << 26);

    uint32_t mask = (g4 >> 31) - 1;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0;
    h1 = (h1 & mask) | g1;
    h2 = (h2 & mask) | g2;
    h3 = (h3 & mask) | g3;
    h4 = (h4 & mask) | g4;

    h0 = (h0) | (h1 << 26);
    h1 = (h1 >> 6) | (h2 << 20);
    h2 = (h2 >> 12) | (h3 << 14);
    h3 = (h3 >> 18) | (h4 << 8);

    uint64_t f;
    f = (uint64_t)h0 + st->pad[0]; h0 = (uint32_t)f;
    f = (uint64_t)h1 + st->pad[1] + (f >> 32); h1 = (uint32_t)f;
    f = (uint64_t)h2 + st->pad[2] + (f >> 32); h2 = (uint32_t)f;
    f = (uint64_t)h3 + st->pad[3] + (f >> 32); h3 = (uint32_t)f;

    store32_le(tag + 0, h0);
    store32_le(tag + 4, h1);
    store32_le(tag + 8, h2);
    store32_le(tag + 12, h3);
}

static void aead_mac(const uint8_t otk[32], const uint8_t *aad, size_t aad_len,
                     const uint8_t *ct, size_t ct_len, uint8_t tag[16]) {
    Poly1305 p;
    poly_init(&p, otk);
    poly_update_padded16(&p, aad, aad_len);
    poly_update_padded16(&p, ct, ct_len);
    uint8_t lens[16];
    store64_le(lens, (uint64_t)aad_len);
    store64_le(lens + 8, (uint64_t)ct_len);
    poly_update_padded16(&p, lens, 16);
    poly_finish(&p, tag);
}

static void aead_seal(const uint8_t key[32], const uint8_t nonce[12],
                      const uint8_t *aad, size_t aad_len,
                      const uint8_t *pt, uint8_t *ct, size_t len, uint8_t tag[16]) {
    uint8_t otk[64];
    chacha20_block(key, 0, nonce, otk);
    chacha20_xor(key, 1, nonce, pt, ct, len);
    aead_mac(otk, aad, aad_len, ct, len, tag);
}

static int aead_open(const uint8_t key[32], const uint8_t nonce[12],
                     const uint8_t *aad, size_t aad_len,
                     const uint8_t *ct, uint8_t *pt, size_t len, const uint8_t tag[16]) {
    uint8_t otk[64], calc[16];
    chacha20_block(key, 0, nonce, otk);
    aead_mac(otk, aad, aad_len, ct, len, calc);
    uint8_t diff = 0;
    for (int i = 0; i < 16; i++) diff |= calc[i] ^ tag[i];
    if (diff != 0) return -1;
    chacha20_xor(key, 1, nonce, ct, pt, len);
    return 0;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);

    /* RFC 8439 Section 2.8.2 test vector check */
    static const uint8_t tv_key[32] = {
        0x80,0x81,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x8b,0x8c,0x8d,0x8e,0x8f,
        0x90,0x91,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0x9b,0x9c,0x9d,0x9e,0x9f
    };
    static const uint8_t tv_nonce[12] = { 0x07,0x00,0x00,0x00,0x40,0x41,0x42,0x43,0x44,0x45,0x46,0x47 };
    static const uint8_t tv_aad[12] = { 0x50,0x51,0x52,0x53,0xc0,0xc1,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7 };
    static const char tv_pt[] = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    static const uint8_t tv_tag[16] = {
        0x1a,0xe1,0x0b,0x59,0x4f,0x09,0xe2,0x6a,0x7e,0x90,0x2e,0xcb,0xd0,0x60,0x06,0x91
    };
    uint8_t tv_ct[128], tv_out[128], got_tag[16];
    size_t tv_len = strlen(tv_pt);
    aead_seal(tv_key, tv_nonce, tv_aad, sizeof(tv_aad), (const uint8_t *)tv_pt, tv_ct, tv_len, got_tag);
    if (memcmp(got_tag, tv_tag, 16) != 0) {
        fprintf(stderr, "FAIL RFC8439 tag mismatch\n");
        return 1;
    }
    if (aead_open(tv_key, tv_nonce, tv_aad, sizeof(tv_aad), tv_ct, tv_out, tv_len, got_tag) != 0 ||
        memcmp(tv_out, tv_pt, tv_len) != 0) {
        fprintf(stderr, "FAIL RFC8439 open\n");
        return 1;
    }

    const size_t N = 16384;
    uint8_t *pt = (uint8_t *)malloc(N);
    uint8_t *ct = (uint8_t *)malloc(N);
    uint8_t *dec = (uint8_t *)malloc(N);

    uint64_t rng = 0x243f6a8885a308d3ULL;
    uint64_t h = fnv_init();
    int rounds = 16 * scale;

    for (int r = 0; r < rounds; r++) {
        uint8_t key[32], nonce[12], aad[23], tag[16];
        for (int i = 0; i < 32; i++) key[i] = (uint8_t)splitmix64(&rng);
        for (int i = 0; i < 12; i++) nonce[i] = (uint8_t)splitmix64(&rng);
        for (int i = 0; i < 23; i++) aad[i] = (uint8_t)splitmix64(&rng);
        for (size_t i = 0; i < N; i += 8) {
            uint64_t v = splitmix64(&rng);
            memcpy(pt + i, &v, 8);
        }
        size_t len = N - (size_t)(r % 63);
        aead_seal(key, nonce, aad, sizeof(aad), pt, ct, len, tag);
        if (aead_open(key, nonce, aad, sizeof(aad), ct, dec, len, tag) != 0 || memcmp(pt, dec, len) != 0) {
            fprintf(stderr, "FAIL aead round %d\n", r);
            return 1;
        }
        /* Tamper detection check */
        ct[len / 2] ^= 1;
        if (aead_open(key, nonce, aad, sizeof(aad), ct, dec, len, tag) == 0) {
            fprintf(stderr, "FAIL tamper not detected\n");
            return 1;
        }
        h = fnv_bytes(h, tag, 16);
        h = fnv_bytes(h, ct, 64);
    }

    free(pt); free(ct); free(dec);
    print_ok("chacha_poly", h);
    return 0;
}
