// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: HTTP/1.1 + JSON + Base64 + LZ77 + ChaCha20-Poly1305 + SHA-256
 * server request/response pipeline.
 * Builds a batch of authenticated encrypted HTTP/1.1 POST requests, then runs the full
 * server ingress pipeline (HTTP parse -> header extraction -> JSON body parse ->
 * Base64 decode -> ChaCha20-Poly1305 AEAD decrypt & verify -> LZ77 decompress ->
 * SHA-256 integrity check -> UTF-8 validation -> aggregation -> re-compress ->
 * re-encrypt -> Base64 encode -> HTTP/1.1 200 OK response framing) and verifies
 * every round-trip.
 */
#include "e2e_common.h"

/* ---------------- SHA-256 ---------------- */

static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

static const uint32_t kSha256K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i*4] << 24) | ((uint32_t)blk[i*4+1] << 16) |
               ((uint32_t)blk[i*4+2] << 8) | (uint32_t)blk[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ror32(w[i-15], 7) ^ ror32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = ror32(w[i-2], 17) ^ ror32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=st[0], b=st[1], c=st[2], d=st[3], e=st[4], f=st[5], g=st[6], h=st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    size_t i = 0;
    while (i + 64 <= len) { sha256_block(st, data + i); i += 64; }
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    size_t rem = len - i;
    memcpy(pad, data + i, rem);
    pad[rem] = 0x80;
    size_t total_blk = (rem < 56) ? 64 : 128;
    uint64_t bits = (uint64_t)len * 8;
    for (int k = 0; k < 8; k++) pad[total_blk - 1 - k] = (uint8_t)(bits >> (k * 8));
    sha256_block(st, pad);
    if (total_blk == 128) sha256_block(st, pad + 64);
    for (int k = 0; k < 8; k++) {
        out[k*4] = (uint8_t)(st[k] >> 24);
        out[k*4+1] = (uint8_t)(st[k] >> 16);
        out[k*4+2] = (uint8_t)(st[k] >> 8);
        out[k*4+3] = (uint8_t)(st[k]);
    }
}

/* ---------------- ChaCha20 + Poly1305 AEAD ---------------- */

static inline uint32_t ld32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static inline void st32_le(uint8_t *p, uint32_t v) {
    p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24);
}
static inline void qr(uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    *a += *b; *d ^= *a; *d = rol32(*d, 16);
    *c += *d; *b ^= *c; *b = rol32(*b, 12);
    *a += *b; *d ^= *a; *d = rol32(*d, 8);
    *c += *d; *b ^= *c; *b = rol32(*b, 7);
}

static void chacha20_block(uint8_t out[64], const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12]) {
    uint32_t s[16] = {
        0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
        ld32_le(key+0), ld32_le(key+4), ld32_le(key+8), ld32_le(key+12),
        ld32_le(key+16), ld32_le(key+20), ld32_le(key+24), ld32_le(key+28),
        ctr, ld32_le(nonce+0), ld32_le(nonce+4), ld32_le(nonce+8)
    };
    uint32_t w[16];
    memcpy(w, s, sizeof(w));
    for (int i = 0; i < 10; i++) {
        qr(&w[0],&w[4],&w[8],&w[12]);  qr(&w[1],&w[5],&w[9],&w[13]);
        qr(&w[2],&w[6],&w[10],&w[14]); qr(&w[3],&w[7],&w[11],&w[15]);
        qr(&w[0],&w[5],&w[10],&w[15]); qr(&w[1],&w[6],&w[11],&w[12]);
        qr(&w[2],&w[7],&w[8],&w[13]);  qr(&w[3],&w[4],&w[9],&w[14]);
    }
    for (int i = 0; i < 16; i++) st32_le(out + i*4, w[i] + s[i]);
}

static void chacha20_xor(uint8_t *dst, const uint8_t *src, size_t len,
                         const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12]) {
    uint8_t blk[64];
    for (size_t i = 0; i < len; i += 64) {
        chacha20_block(blk, key, ctr++, nonce);
        size_t n = (len - i < 64) ? (len - i) : 64;
        for (size_t j = 0; j < n; j++) dst[i+j] = src[i+j] ^ blk[j];
    }
}

static void poly1305_mac(uint8_t tag[16], const uint8_t *msg, size_t len, const uint8_t key[32]) {
    uint32_t r0 = (ld32_le(key + 0)) & 0x3ffffff;
    uint32_t r1 = (ld32_le(key + 3) >> 2) & 0x3ffff03;
    uint32_t r2 = (ld32_le(key + 6) >> 4) & 0x3ffc0ff;
    uint32_t r3 = (ld32_le(key + 9) >> 6) & 0x3f03fff;
    uint32_t r4 = (ld32_le(key + 12) >> 8) & 0x00fffff;
    uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0=0, h1=0, h2=0, h3=0, h4=0;

    size_t off = 0;
    while (off < len) {
        uint8_t b[17] = {0};
        size_t take = (len - off >= 16) ? 16 : (len - off);
        memcpy(b, msg + off, take);
        b[take] = 1;
        off += take;

        h0 += (ld32_le(b + 0)) & 0x3ffffff;
        h1 += (ld32_le(b + 3) >> 2) & 0x3ffffff;
        h2 += (ld32_le(b + 6) >> 4) & 0x3ffffff;
        h3 += (ld32_le(b + 9) >> 6) & 0x3ffffff;
        h4 += (ld32_le(b + 12) >> 8) | ((uint32_t)b[16] << 24);

        uint64_t d0 = (uint64_t)h0*r0 + (uint64_t)h1*s4 + (uint64_t)h2*s3 + (uint64_t)h3*s2 + (uint64_t)h4*s1;
        uint64_t d1 = (uint64_t)h0*r1 + (uint64_t)h1*r0 + (uint64_t)h2*s4 + (uint64_t)h3*s3 + (uint64_t)h4*s2;
        uint64_t d2 = (uint64_t)h0*r2 + (uint64_t)h1*r1 + (uint64_t)h2*r0 + (uint64_t)h3*s4 + (uint64_t)h4*s3;
        uint64_t d3 = (uint64_t)h0*r3 + (uint64_t)h1*r2 + (uint64_t)h2*r1 + (uint64_t)h3*r0 + (uint64_t)h4*s4;
        uint64_t d4 = (uint64_t)h0*r4 + (uint64_t)h1*r3 + (uint64_t)h2*r2 + (uint64_t)h3*r1 + (uint64_t)h4*r0;

        uint32_t c;
        c = (uint32_t)(d0 >> 26); h0 = (uint32_t)d0 & 0x3ffffff; d1 += c;
        c = (uint32_t)(d1 >> 26); h1 = (uint32_t)d1 & 0x3ffffff; d2 += c;
        c = (uint32_t)(d2 >> 26); h2 = (uint32_t)d2 & 0x3ffffff; d3 += c;
        c = (uint32_t)(d3 >> 26); h3 = (uint32_t)d3 & 0x3ffffff; d4 += c;
        c = (uint32_t)(d4 >> 26); h4 = (uint32_t)d4 & 0x3ffffff; h0 += c * 5;
        c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    }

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
    uint32_t g4 = h4 + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1; h2 = (h2 & mask) | g2;
    h3 = (h3 & mask) | g3; h4 = (h4 & mask) | g4;

    uint64_t f;
    uint32_t w0 = (h0 | (h1 << 26));
    uint32_t w1 = ((h1 >> 6) | (h2 << 20));
    uint32_t w2 = ((h2 >> 12) | (h3 << 14));
    uint32_t w3 = ((h3 >> 18) | (h4 << 8));
    f = (uint64_t)w0 + ld32_le(key + 16); st32_le(tag + 0, (uint32_t)f);
    f = (uint64_t)w1 + ld32_le(key + 20) + (f >> 32); st32_le(tag + 4, (uint32_t)f);
    f = (uint64_t)w2 + ld32_le(key + 24) + (f >> 32); st32_le(tag + 8, (uint32_t)f);
    f = (uint64_t)w3 + ld32_le(key + 28) + (f >> 32); st32_le(tag + 12, (uint32_t)f);
}

static void aead_encrypt(uint8_t *ct, uint8_t tag[16], const uint8_t *pt, size_t len,
                         const uint8_t key[32], const uint8_t nonce[12]) {
    uint8_t otk[64];
    chacha20_block(otk, key, 0, nonce);
    chacha20_xor(ct, pt, len, key, 1, nonce);
    poly1305_mac(tag, ct, len, otk);
}

static int aead_decrypt(uint8_t *pt, const uint8_t *ct, size_t len, const uint8_t tag[16],
                        const uint8_t key[32], const uint8_t nonce[12]) {
    uint8_t otk[64], check[16];
    chacha20_block(otk, key, 0, nonce);
    poly1305_mac(check, ct, len, otk);
    uint8_t diff = 0;
    for (int i = 0; i < 16; i++) diff |= (uint8_t)(check[i] ^ tag[i]);
    if (diff != 0) return -1;
    chacha20_xor(pt, ct, len, key, 1, nonce);
    return 0;
}

/* ---------------- LZ77 Compress / Decompress ---------------- */

static size_t lz77_compress(const uint8_t *in, size_t len, uint8_t *out) {
    /* Simple framed LZ77: [u32 orig_len] then tokens: 0 + lit, or (len>=3) + u16 dist */
    st32_le(out, (uint32_t)len);
    size_t op = 4, ip = 0;
    int head[4096];
    memset(head, -1, sizeof(head));
    while (ip < len) {
        int best_len = 0, best_dist = 0;
        if (ip + 3 <= len) {
            uint32_t h = (((uint32_t)in[ip] << 16) ^ ((uint32_t)in[ip+1] << 8) ^ in[ip+2]);
            h = (h * 2654435761u) >> 20;
            int prev = head[h];
            head[h] = (int)ip;
            if (prev >= 0 && ip - (size_t)prev <= 4095) {
                size_t dist = ip - (size_t)prev;
                int ml = 0;
                int max_ml = (int)((len - ip < 250) ? (len - ip) : 250);
                while (ml < max_ml && in[prev + ml] == in[ip + (size_t)ml]) ml++;
                if (ml >= 3) { best_len = ml; best_dist = (int)dist; }
            }
        }
        if (best_len >= 3) {
            out[op++] = (uint8_t)best_len;
            out[op++] = (uint8_t)(best_dist & 0xff);
            out[op++] = (uint8_t)((best_dist >> 8) & 0xff);
            ip += (size_t)best_len;
        } else {
            out[op++] = 0;
            out[op++] = in[ip++];
        }
    }
    return op;
}

static size_t lz77_decompress(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    if (in_len < 4) return 0;
    size_t orig = ld32_le(in);
    if (orig > out_cap) return 0;
    size_t ip = 4, op = 0;
    while (ip < in_len && op < orig) {
        uint8_t tag = in[ip++];
        if (tag == 0) {
            if (ip >= in_len) return 0;
            out[op++] = in[ip++];
        } else {
            if (ip + 2 > in_len) return 0;
            size_t dist = (size_t)in[ip] | ((size_t)in[ip + 1] << 8);
            ip += 2;
            if (dist == 0 || dist > op) return 0;
            for (int k = 0; k < tag && op < orig; k++) {
                out[op] = out[op - dist];
                op++;
            }
        }
    }
    return op;
}

/* ---------------- Base64 + UTF-8 ---------------- */

static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static int8_t g_b64_dec[256];

static void b64_init(void) {
    memset(g_b64_dec, -1, sizeof(g_b64_dec));
    for (int i = 0; i < 64; i++) g_b64_dec[(uint8_t)kB64[i]] = (int8_t)i;
}

static size_t b64_encode(const uint8_t *in, size_t len, char *out) {
    size_t i = 0, o = 0;
    while (i + 3 <= len) {
        uint32_t v = ((uint32_t)in[i] << 16) | ((uint32_t)in[i+1] << 8) | in[i+2];
        out[o++] = kB64[(v >> 18) & 63];
        out[o++] = kB64[(v >> 12) & 63];
        out[o++] = kB64[(v >> 6) & 63];
        out[o++] = kB64[v & 63];
        i += 3;
    }
    if (i < len) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1 < len) v |= (uint32_t)in[i+1] << 8;
        out[o++] = kB64[(v >> 18) & 63];
        out[o++] = kB64[(v >> 12) & 63];
        out[o++] = (i + 1 < len) ? kB64[(v >> 6) & 63] : '=';
        out[o++] = '=';
    }
    out[o] = '\0';
    return o;
}

static size_t b64_decode(const char *in, size_t len, uint8_t *out) {
    size_t o = 0;
    for (size_t i = 0; i + 3 < len; i += 4) {
        int a = g_b64_dec[(uint8_t)in[i]];
        int b = g_b64_dec[(uint8_t)in[i+1]];
        int c = (in[i+2] == '=') ? 0 : g_b64_dec[(uint8_t)in[i+2]];
        int d = (in[i+3] == '=') ? 0 : g_b64_dec[(uint8_t)in[i+3]];
        if (a < 0 || b < 0 || c < 0 || d < 0) return 0;
        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
        out[o++] = (uint8_t)(v >> 16);
        if (in[i+2] != '=') out[o++] = (uint8_t)(v >> 8);
        if (in[i+3] != '=') out[o++] = (uint8_t)v;
    }
    return o;
}

static int validate_utf8(const uint8_t *s, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = s[i];
        if (c < 0x80) { i++; continue; }
        if ((c & 0xe0) == 0xc0 && i + 1 < len && (s[i+1] & 0xc0) == 0x80) { i += 2; continue; }
        if ((c & 0xf0) == 0xe0 && i + 2 < len && (s[i+1] & 0xc0) == 0x80 && (s[i+2] & 0xc0) == 0x80) { i += 3; continue; }
        return 0;
    }
    return 1;
}

/* ---------------- HTTP/1.1 + Tiny JSON Field Extractor ---------------- */

static int extract_json_str(const char *json, const char *key, char *out, size_t out_cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < out_cap) out[n++] = *p++;
    out[n] = '\0';
    return (*p == '"') ? (int)n : -1;
}

static int extract_json_int(const char *json, const char *key, int64_t *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    *out = strtoll(p, NULL, 10);
    return 0;
}

static void hex_encode(const uint8_t *in, size_t len, char *out) {
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i*2] = hx[in[i] >> 4];
        out[i*2+1] = hx[in[i] & 15];
    }
    out[len*2] = '\0';
}

static int hex_decode(const char *in, uint8_t *out, size_t out_len) {
    for (size_t i = 0; i < out_len; i++) {
        int hi = (in[i*2] >= 'a') ? (in[i*2] - 'a' + 10) : (in[i*2] - '0');
        int lo = (in[i*2+1] >= 'a') ? (in[i*2+1] - 'a' + 10) : (in[i*2+1] - '0');
        if (hi < 0 || hi > 15 || lo < 0 || lo > 15) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    b64_init();

    uint8_t key[32];
    uint64_t rng = 0xcafe001122334455ULL;
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)(splitmix64(&rng) & 0xff);

    const int n_reqs = 48 * scale;
    uint8_t *plain   = (uint8_t *)malloc(8192);
    uint8_t *lz_buf  = (uint8_t *)malloc(16384);
    uint8_t *ct_buf  = (uint8_t *)malloc(16384);
    uint8_t *dec_buf = (uint8_t *)malloc(16384);
    uint8_t *unz_buf = (uint8_t *)malloc(8192);
    char    *b64_buf = (char *)malloc(24576);
    char    *http_rx = (char *)malloc(32768);
    char    *http_tx = (char *)malloc(32768);
    if (!plain || !lz_buf || !ct_buf || !dec_buf || !unz_buf || !b64_buf || !http_rx || !http_tx) return 1;

    uint64_t h = fnv_init();
    int64_t tenant_totals[8] = {0};

    for (int req = 0; req < n_reqs; req++) {
        /* Build structured UTF-8 plaintext payload (repetitive records for LZ77) */
        size_t plen = 0;
        int tenant = req & 7;
        for (int j = 0; j < 28; j++) {
            uint64_t r = splitmix64(&rng);
            int n = snprintf((char *)plain + plen, 8192 - plen,
                "{\"ev\":%d,\"tenant\":%d,\"acct\":\"acct_%03d\",\"amount\":%d,\"note\":\"order_%02d_ok\"}\n",
                req * 32 + j, tenant, (int)(r & 127), (int)((r >> 8) % 5000) + 10, j % 6);
            plen += (size_t)n;
        }
        uint8_t digest[32];
        sha256(plain, plen, digest);
        char digest_hex[65];
        hex_encode(digest, 32, digest_hex);

        /* Client side: LZ77 -> AEAD encrypt -> Base64 -> HTTP/1.1 POST */
        size_t lz_len = lz77_compress(plain, plen, lz_buf);
        uint8_t nonce[12] = {0}, tag[16];
        st32_le(nonce, (uint32_t)req);
        st32_le(nonce + 4, 0x51525354u);
        st32_le(nonce + 8, (uint32_t)(req * 2654435761u));
        aead_encrypt(ct_buf, tag, lz_buf, lz_len, key, nonce);

        /* Pack [12-byte nonce | 16-byte tag | ciphertext] -> Base64 */
        uint8_t wire[16384 + 28];
        memcpy(wire, nonce, 12);
        memcpy(wire + 12, tag, 16);
        memcpy(wire + 28, ct_buf, lz_len);
        size_t b64_len = b64_encode(wire, 28 + lz_len, b64_buf);

        char body[26000];
        int body_len = snprintf(body, sizeof(body),
            "{\"req_id\":%d,\"tenant\":%d,\"sha256\":\"%s\",\"blob\":\"%s\"}",
            req, tenant, digest_hex, b64_buf);
        snprintf(http_rx, 32768,
            "POST /v1/ingest HTTP/1.1\r\n"
            "Host: api.kwemu.local\r\n"
            "Content-Type: application/json\r\n"
            "X-Request-Id: req-%06d\r\n"
            "Content-Length: %d\r\n\r\n%s",
            req, body_len, body);

        /* ---- SERVER PIPELINE ---- */
        /* 1. HTTP/1.1 parse */
        if (strncmp(http_rx, "POST /v1/ingest HTTP/1.1\r\n", 26) != 0) return 10;
        const char *hdr_end = strstr(http_rx, "\r\n\r\n");
        if (!hdr_end) return 11;
        const char *cl = strstr(http_rx, "Content-Length: ");
        if (!cl) return 12;
        int parsed_cl = atoi(cl + 16);
        const char *rx_body = hdr_end + 4;
        if ((int)strlen(rx_body) != parsed_cl) return 13;

        /* 2. JSON parse */
        int64_t rx_id = -1, rx_tenant = -1;
        char rx_sha_hex[68], rx_blob[24576];
        if (extract_json_int(rx_body, "req_id", &rx_id) != 0) return 14;
        if (extract_json_int(rx_body, "tenant", &rx_tenant) != 0) return 15;
        if (extract_json_str(rx_body, "sha256", rx_sha_hex, sizeof(rx_sha_hex)) != 64) return 16;
        int rx_blen = extract_json_str(rx_body, "blob", rx_blob, sizeof(rx_blob));
        if (rx_blen < 40) return 17;

        /* 3. Base64 decode */
        uint8_t rx_wire[16384 + 28];
        size_t wlen = b64_decode(rx_blob, (size_t)rx_blen, rx_wire);
        if (wlen <= 28) return 18;

        /* 4. ChaCha20-Poly1305 AEAD decrypt + verify */
        size_t ct_len = wlen - 28;
        if (aead_decrypt(dec_buf, rx_wire + 28, ct_len, rx_wire + 12, key, rx_wire) != 0) return 19;

        /* 5. LZ77 decompress */
        size_t unz_len = lz77_decompress(dec_buf, ct_len, unz_buf, 8192);
        if (unz_len != plen) return 20;

        /* 6. SHA-256 verify + UTF-8 validate */
        uint8_t rx_sha[32], calc_sha[32];
        if (hex_decode(rx_sha_hex, rx_sha, 32) != 0) return 21;
        sha256(unz_buf, unz_len, calc_sha);
        if (memcmp(rx_sha, calc_sha, 32) != 0) return 22;
        if (!validate_utf8(unz_buf, unz_len)) return 23;

        /* 7. Business logic aggregation over JSON lines */
        int64_t batch_sum = 0;
        const char *p = (const char *)unz_buf;
        const char *end = p + unz_len;
        while (p < end) {
            const char *am = strstr(p, "\"amount\":");
            if (!am || am >= end) break;
            batch_sum += strtoll(am + 9, NULL, 10);
            p = am + 9;
        }
        tenant_totals[rx_tenant & 7] += batch_sum;

        /* 8. Re-encrypt & frame HTTP/1.1 200 OK response */
        char resp_plain[256];
        int rplen = snprintf(resp_plain, sizeof(resp_plain),
            "{\"ok\":true,\"req_id\":%lld,\"tenant\":%lld,\"sum\":%lld,\"running\":%lld}",
            (long long)rx_id, (long long)rx_tenant, (long long)batch_sum,
            (long long)tenant_totals[rx_tenant & 7]);
        uint8_t rnonce[12], rtag[16], rct[256];
        memcpy(rnonce, rx_wire, 12);
        rnonce[11] ^= 0xff;
        aead_encrypt(rct, rtag, (const uint8_t *)resp_plain, (size_t)rplen, key, rnonce);
        uint8_t rwire[28 + 256];
        memcpy(rwire, rnonce, 12);
        memcpy(rwire + 12, rtag, 16);
        memcpy(rwire + 28, rct, (size_t)rplen);
        char rb64[512];
        b64_encode(rwire, 28 + (size_t)rplen, rb64);
        int tx_len = snprintf(http_tx, 32768,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n{\"res\":\"%s\"}",
            strlen(rb64) + 10, rb64);

        h = fnv_bytes(h, http_tx, (size_t)tx_len);
        h = fnv_u64(h, (uint64_t)b64_len);
    }

    for (int i = 0; i < 8; i++) h = fnv_i64(h, tenant_totals[i]);

    free(http_tx); free(http_rx); free(b64_buf);
    free(unz_buf); free(dec_buf); free(ct_buf); free(lz_buf); free(plain);

    print_ok("e2e_http_crypto_pipeline", h);
    return 0;
}
